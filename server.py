import asyncio
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any
from urllib import error, request

import numpy as np
from aiohttp import WSMsgType, web


ROOT_DIR = Path(__file__).parent
STATIC_DIR = ROOT_DIR / "static"
HOST = os.environ.get("APP_HOST", "127.0.0.1")
PORT = int(os.environ.get("APP_PORT", "8000"))

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_POLISH_LANGUAGE = os.environ.get("OLLAMA_POLISH_LANGUAGE", "zh")

REALTIME_MODEL_NAME = os.environ.get(
    "REALTIME_ASR_MODEL_NAME",
    "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30",
)
DEFAULT_REALTIME_MODEL_DIR = ROOT_DIR / "models" / REALTIME_MODEL_NAME
REALTIME_MODEL_DIR = Path(
    os.environ.get("REALTIME_ASR_MODEL_DIR", str(DEFAULT_REALTIME_MODEL_DIR))
)
REALTIME_MODEL_URL = os.environ.get(
    "REALTIME_ASR_MODEL_URL",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2",
)
REALTIME_SAMPLE_RATE = int(os.environ.get("REALTIME_SAMPLE_RATE", "16000"))
REALTIME_FEATURE_DIM = int(os.environ.get("REALTIME_FEATURE_DIM", "80"))
REALTIME_NUM_THREADS = int(os.environ.get("REALTIME_NUM_THREADS", "2"))
REALTIME_RULE1_SILENCE = float(os.environ.get("REALTIME_RULE1_SILENCE", "2.4"))
REALTIME_RULE2_SILENCE = float(os.environ.get("REALTIME_RULE2_SILENCE", "0.9"))
REALTIME_RULE3_MAX_UTTERANCE = float(os.environ.get("REALTIME_RULE3_MAX_UTTERANCE", "18.0"))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger("realtime-speech-to-text")


_OLLAMA_LOCK = Lock()


@dataclass(frozen=True)
class RealtimeModelPaths:
    model_dir: Path
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path

    @property
    def missing_files(self) -> list[Path]:
        return [
            file_path
            for file_path in [self.tokens, self.encoder, self.decoder, self.joiner]
            if not file_path.exists()
        ]


def resolve_realtime_model_paths() -> RealtimeModelPaths:
    return RealtimeModelPaths(
        model_dir=REALTIME_MODEL_DIR,
        tokens=REALTIME_MODEL_DIR / "tokens.txt",
        encoder=REALTIME_MODEL_DIR / "encoder.int8.onnx",
        decoder=REALTIME_MODEL_DIR / "decoder.onnx",
        joiner=REALTIME_MODEL_DIR / "joiner.int8.onnx",
    )


def polish_text_with_ollama(raw_text: str, language: str | None) -> tuple[str, str | None]:
    prompt = f"""你是一个实时语音转写后的文本整理助手。

请严格遵守下面规则：
1. 只做断句、补标点、清理明显口语赘词、修正明显错别字。
2. 不要补充用户没有说过的事实。
3. 如果原文有不确定内容，保留原意，不要脑补。
4. 保留原始表达的语气和含义。
5. 不要自行补省略号，不要把未说完的话扩写成更多内容。
6. 只返回整理后的正文，不要解释。

目标语言：{language or OLLAMA_POLISH_LANGUAGE}

原始转写：
{raw_text}
"""
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "stream": False,
            "options": {
                "temperature": 0.1,
            },
            "prompt": prompt,
        }
    ).encode("utf-8")
    req = request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with _OLLAMA_LOCK:
        try:
            with request.urlopen(req, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
                polished = (body.get("response") or "").strip()
                if not polished:
                    return raw_text, "Ollama returned an empty response, so the raw transcript was kept."
                return polished, None
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            LOGGER.warning("Ollama HTTP error: %s %s", exc.code, detail)
            return raw_text, f"Ollama request failed with HTTP {exc.code}. Raw transcript returned instead."
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Ollama polishing skipped: %s", exc)
            return raw_text, f"Ollama polishing skipped: {exc}"


def polish_full_text_with_ollama(raw_text: str, language: str | None) -> tuple[str, str | None]:
    prompt = f"""你是一个实时语音转写后的全文整理助手。

下面是一整段已经转写完成的文本，请你基于整体语义做最终理顺。

请严格遵守下面规则：
1. 可以基于整段上下文调整句子衔接、断句和标点，让整段更顺。
2. 可以删除明显重复、口头赘词和不影响语义的语气词。
3. 允许修正明显错别字和不自然的转写表达。
4. 不要补充原文没有说过的事实，不要扩写内容。
5. 不要改变原始意思，不要把口语改写得过于书面。
6. 只返回最终整理后的全文，不要解释。

目标语言：{language or OLLAMA_POLISH_LANGUAGE}

全文原始转写：
{raw_text}
"""
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "stream": False,
            "options": {
                "temperature": 0.1,
            },
            "prompt": prompt,
        }
    ).encode("utf-8")
    req = request.Request(
        f"{OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with _OLLAMA_LOCK:
        try:
            with request.urlopen(req, timeout=180) as response:
                body = json.loads(response.read().decode("utf-8"))
                polished = (body.get("response") or "").strip()
                if not polished:
                    return raw_text, "Ollama returned an empty full-text response, so the current text was kept."
                return polished, None
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            LOGGER.warning("Ollama HTTP error during final polish: %s %s", exc.code, detail)
            return raw_text, f"Ollama final polish failed with HTTP {exc.code}. Current text returned instead."
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Ollama final polish skipped: %s", exc)
            return raw_text, f"Ollama final polish skipped: {exc}"


class RealtimeAsrManager:
    def __init__(self) -> None:
        self.paths = resolve_realtime_model_paths()
        self._recognizer = None
        self._create_lock = asyncio.Lock()
        self._decode_lock = asyncio.Lock()

    def health_payload(self) -> dict[str, Any]:
        missing = [str(path.relative_to(ROOT_DIR)) for path in self.paths.missing_files]
        return {
            "backend": "sherpa-onnx",
            "modelName": REALTIME_MODEL_NAME,
            "modelDir": str(self.paths.model_dir.relative_to(ROOT_DIR))
            if self.paths.model_dir.exists()
            else str(self.paths.model_dir),
            "modelPresent": not missing,
            "modelDownloadUrl": REALTIME_MODEL_URL,
            "missingFiles": missing,
            "sampleRate": REALTIME_SAMPLE_RATE,
            "endpointRule2Silence": REALTIME_RULE2_SILENCE,
        }

    async def get_recognizer(self):
        if self._recognizer is not None:
            return self._recognizer

        async with self._create_lock:
            if self._recognizer is None:
                if self.paths.missing_files:
                    missing = ", ".join(str(path.relative_to(ROOT_DIR)) for path in self.paths.missing_files)
                    raise FileNotFoundError(
                        "Realtime ASR model files are missing. "
                        f"Expected: {missing}. Run `sh scripts/download_realtime_model.sh` first."
                    )
                self._recognizer = await asyncio.to_thread(self._create_recognizer)
        return self._recognizer

    def _create_recognizer(self):
        import sherpa_onnx

        LOGGER.info("Loading realtime ASR model from %s", self.paths.model_dir)
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(self.paths.tokens),
            encoder=str(self.paths.encoder),
            decoder=str(self.paths.decoder),
            joiner=str(self.paths.joiner),
            num_threads=REALTIME_NUM_THREADS,
            sample_rate=REALTIME_SAMPLE_RATE,
            feature_dim=REALTIME_FEATURE_DIM,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=REALTIME_RULE1_SILENCE,
            rule2_min_trailing_silence=REALTIME_RULE2_SILENCE,
            rule3_min_utterance_length=REALTIME_RULE3_MAX_UTTERANCE,
            decoding_method="greedy_search",
            provider="cpu",
            model_type="zipformer2",
        )

    async def create_stream(self):
        recognizer = await self.get_recognizer()
        return recognizer.create_stream()

    async def accept_and_decode(
        self,
        stream,
        sample_rate: float,
        samples: np.ndarray,
    ) -> tuple[str, bool]:
        recognizer = await self.get_recognizer()
        pcm = samples.astype(np.float32, copy=False).tolist()

        async with self._decode_lock:
            def work() -> tuple[str, bool]:
                stream.accept_waveform(sample_rate, pcm)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                return recognizer.get_result(stream).strip(), recognizer.is_endpoint(stream)

            return await asyncio.to_thread(work)

    async def finish_stream(self, stream) -> str:
        recognizer = await self.get_recognizer()

        async with self._decode_lock:
            def work() -> str:
                stream.input_finished()
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)
                return recognizer.get_result(stream).strip()

            return await asyncio.to_thread(work)

    async def reset_stream(self, stream) -> None:
        recognizer = await self.get_recognizer()
        async with self._decode_lock:
            await asyncio.to_thread(recognizer.reset, stream)


class RealtimeSession:
    def __init__(
        self,
        manager: RealtimeAsrManager,
        websocket: web.WebSocketResponse,
        stream,
        client_sample_rate: float,
    ) -> None:
        self.manager = manager
        self.websocket = websocket
        self.stream = stream
        self.client_sample_rate = client_sample_rate
        self.partial_text = ""
        self.raw_segments: list[str] = []
        self.polished_segments: dict[int, str] = {}
        self.segment_id = 0
        self.closed = False
        self.pending_polish_tasks: set[asyncio.Task] = set()

    async def handle_audio_bytes(self, audio_bytes: bytes) -> None:
        if not audio_bytes:
            return

        samples = np.frombuffer(audio_bytes, dtype=np.float32)
        text, endpoint = await self.manager.accept_and_decode(
            self.stream,
            self.client_sample_rate,
            samples,
        )
        text = text.strip()

        if text != self.partial_text:
            self.partial_text = text
            await self.send_json(
                {
                    "type": "partial",
                    "text": text,
                }
            )

        if endpoint:
            await self.finalize_partial(reset_stream=True)

    async def finalize_partial(self, reset_stream: bool) -> None:
        text = self.partial_text.strip()
        if not text:
            if reset_stream:
                await self.manager.reset_stream(self.stream)
            self.partial_text = ""
            await self.send_json({"type": "partial", "text": ""})
            return

        self.segment_id += 1
        current_segment_id = self.segment_id
        self.raw_segments.append(text)
        self.partial_text = ""

        await self.send_json(
            {
                "type": "final",
                "segmentId": current_segment_id,
                "rawText": text,
                "fullRawText": "\n".join(self.raw_segments),
            }
        )
        await self.send_json({"type": "partial", "text": ""})

        if reset_stream:
            await self.manager.reset_stream(self.stream)

        polish_task = asyncio.create_task(self.polish_segment(current_segment_id, text))
        self.pending_polish_tasks.add(polish_task)
        polish_task.add_done_callback(self.pending_polish_tasks.discard)

    async def finish(self) -> None:
        final_text = (await self.manager.finish_stream(self.stream)).strip()
        if final_text:
            self.partial_text = final_text
            await self.finalize_partial(reset_stream=False)
        else:
            await self.send_json({"type": "partial", "text": ""})

        await self.send_json(
            {
                "type": "input-complete",
                "fullRawText": "\n".join(self.raw_segments),
                "pendingPolishCount": len(self.pending_polish_tasks),
            }
        )

        warning = None
        if self.pending_polish_tasks:
            done, pending = await asyncio.wait(self.pending_polish_tasks, timeout=45)
            if pending:
                warning = (
                    "Gemma polishing is taking longer than expected. Returning the current results "
                    "so the UI does not stay blocked."
                )
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc:
                    LOGGER.warning("Polish task failed: %s", exc)

        current_polished_text = self.combined_polished_text() or "\n".join(self.raw_segments).strip()
        final_polished_text = current_polished_text
        final_warning = None
        if current_polished_text:
            await self.send_json(
                {
                    "type": "full-polish-started",
                    "text": current_polished_text,
                }
            )
            final_polished_text, final_warning = await asyncio.to_thread(
                polish_full_text_with_ollama,
                "\n".join(self.raw_segments).strip(),
                OLLAMA_POLISH_LANGUAGE,
            )
            await self.send_json(
                {
                    "type": "full-polish-complete",
                    "text": final_polished_text,
                    "warning": final_warning,
                }
            )

        await self.send_json(
            {
                "type": "session-complete",
                "fullRawText": "\n".join(self.raw_segments),
                "fullPolishedText": final_polished_text,
                "warning": final_warning or warning,
            }
        )

    async def polish_segment(self, segment_id: int, raw_text: str) -> None:
        polished_text, warning = await asyncio.to_thread(
            polish_text_with_ollama,
            raw_text,
            OLLAMA_POLISH_LANGUAGE,
        )
        self.polished_segments[segment_id] = polished_text

        await self.send_json(
            {
                "type": "polished",
                "segmentId": segment_id,
                "rawText": raw_text,
                "text": polished_text,
                "warning": warning,
                "fullPolishedText": self.combined_polished_text(),
            }
        )

    def combined_polished_text(self) -> str:
        ordered_segment_ids = sorted(self.polished_segments)
        return "\n".join(self.polished_segments[segment_id] for segment_id in ordered_segment_ids).strip()

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self.websocket.closed:
            return
        await self.websocket.send_json(payload)


async def index_handler(_: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


async def health_handler(request: web.Request) -> web.Response:
    manager: RealtimeAsrManager = request.app["realtime_manager"]
    payload = {
        "ok": True,
        "host": HOST,
        "port": PORT,
        "ollamaBaseUrl": OLLAMA_BASE_URL,
        "ollamaModel": OLLAMA_MODEL,
        "realtime": manager.health_payload(),
    }
    return web.json_response(payload)


async def websocket_handler(request: web.Request) -> web.StreamResponse:
    manager: RealtimeAsrManager = request.app["realtime_manager"]
    websocket = web.WebSocketResponse(heartbeat=20, max_msg_size=2 * 1024 * 1024)
    await websocket.prepare(request)

    session: RealtimeSession | None = None

    try:
        async for msg in websocket:
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON message."})
                    continue

                message_type = payload.get("type")
                if message_type == "config":
                    if session is not None:
                        continue
                    try:
                        stream = await manager.create_stream()
                    except FileNotFoundError as exc:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": str(exc),
                                "downloadScript": "sh scripts/download_realtime_model.sh",
                            }
                        )
                        await websocket.close()
                        break
                    client_sample_rate = float(payload.get("sampleRate") or REALTIME_SAMPLE_RATE)
                    session = RealtimeSession(
                        manager=manager,
                        websocket=websocket,
                        stream=stream,
                        client_sample_rate=client_sample_rate,
                    )
                    await websocket.send_json(
                        {
                            "type": "ready",
                            "backend": "sherpa-onnx",
                            "modelName": REALTIME_MODEL_NAME,
                            "sampleRate": REALTIME_SAMPLE_RATE,
                            "rule2Silence": REALTIME_RULE2_SILENCE,
                        }
                    )
                elif message_type == "end":
                    if session is not None:
                        await session.finish()
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": f"Unsupported message type: {message_type}",
                        }
                    )
            elif msg.type == WSMsgType.BINARY:
                if session is None:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": "Send a config message before streaming audio.",
                        }
                    )
                    continue
                await session.handle_audio_bytes(msg.data)
            elif msg.type == WSMsgType.ERROR:
                LOGGER.warning("WebSocket error: %s", websocket.exception())
    finally:
        if session is not None:
            session.closed = True

    return websocket


def create_app() -> web.Application:
    app = web.Application()
    app["realtime_manager"] = RealtimeAsrManager()
    app.router.add_get("/", index_handler)
    app.router.add_get("/api/health", health_handler)
    app.router.add_get("/ws/transcribe", websocket_handler)
    app.router.add_static("/static/", str(STATIC_DIR))
    return app


def run() -> None:
    LOGGER.info("Server running at http://%s:%s", HOST, PORT)
    web.run_app(create_app(), host=HOST, port=PORT)


if __name__ == "__main__":
    run()
