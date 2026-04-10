const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const clearButton = document.getElementById("clearButton");
const copyButton = document.getElementById("copyButton");
const connectionState = document.getElementById("connectionState");
const recorderState = document.getElementById("recorderState");
const message = document.getElementById("message");
const liveText = document.getElementById("liveText");
const finalRawText = document.getElementById("finalRawText");
const polishedText = document.getElementById("polishedText");
const healthLine = document.getElementById("healthLine");
const segmentsCount = document.getElementById("segmentsCount");
const polishedCount = document.getElementById("polishedCount");

let socket = null;
let mediaStream = null;
let audioContext = null;
let sourceNode = null;
let processorNode = null;
let sinkNode = null;
let pendingReadyResolve = null;
let finalizedSegments = [];
let polishedSegments = new Map();
let healthReady = false;
let fullPolishInProgress = false;

function setMessage(text, isError = false) {
  message.textContent = text;
  message.style.color = isError ? "#922b21" : "";
}

function setConnectionState(text, tone = "idle") {
  connectionState.textContent = text;
  connectionState.dataset.tone = tone;
  document.body.dataset.state = tone;
}

function updateTranscriptViews() {
  const finalText = finalizedSegments.join("\n").trim();
  const polished = Array.from(polishedSegments.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([, text]) => text)
    .join("\n")
    .trim();

  finalRawText.textContent = finalText || "等待第一句完成";
  if (!fullPolishInProgress) {
    polishedText.textContent = polished || "句子结束后会由 Gemma 自动整理";
  }
  copyButton.disabled = !(polishedText.textContent || "").trim() || polishedText.textContent === "句子结束后会由 Gemma 自动整理";
  segmentsCount.textContent = String(finalizedSegments.length);
  polishedCount.textContent = String(polishedSegments.size);
}

function resetSessionView() {
  finalizedSegments = [];
  polishedSegments = new Map();
  liveText.textContent = "开始说话后，这里会实时刷新临时字幕";
  finalRawText.textContent = "等待第一句完成";
  polishedText.textContent = "句子结束后会由 Gemma 自动整理";
  copyButton.disabled = true;
  segmentsCount.textContent = "0";
  polishedCount.textContent = "0";
  fullPolishInProgress = false;
}

function setControls(isRecording) {
  startButton.disabled = isRecording || !healthReady;
  stopButton.disabled = !isRecording;
}

function getWebSocketUrl() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}/ws/transcribe`;
}

async function refreshHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    const realtime = data.realtime || {};
    if (realtime.modelPresent) {
      healthReady = true;
      healthLine.textContent = `流式识别模型已就绪：${realtime.modelName}，采样率 ${realtime.sampleRate}Hz`;
      setControls(false);
      setMessage("系统已准备好，点击“开始实时转写”后直接说话即可。");
      return;
    }

    healthReady = false;
    healthLine.textContent = `缺少流式模型文件，请先运行 sh scripts/download_realtime_model.sh`;
    setMessage("检测到流式识别模型缺失，先下载模型后再启动。", true);
    setControls(false);
  } catch (error) {
    healthReady = false;
    healthLine.textContent = "无法读取服务健康状态";
    setMessage(error.message || "健康检查失败", true);
    setControls(false);
  }
}

function waitForSocketReady() {
  return new Promise((resolve, reject) => {
    pendingReadyResolve = resolve;
    const timeoutId = window.setTimeout(() => {
      pendingReadyResolve = null;
      reject(new Error("实时识别服务连接超时"));
    }, 12000);

    socket.addEventListener(
      "close",
      () => {
        if (pendingReadyResolve) {
          pendingReadyResolve = null;
          window.clearTimeout(timeoutId);
          reject(new Error("实时识别连接在准备完成前关闭了"));
        }
      },
      { once: true }
    );
  });
}

function handleSocketMessage(event) {
  const payload = JSON.parse(event.data);
  switch (payload.type) {
    case "ready":
      setConnectionState("实时连接已建立", "live");
      recorderState.textContent = `已接入 ${payload.modelName}，说话时会实时显示临时字幕。`;
      setMessage("开始说话吧，停顿约 0.9 秒会自动切句。");
      if (pendingReadyResolve) {
        pendingReadyResolve();
        pendingReadyResolve = null;
      }
      break;
    case "partial":
      liveText.textContent = payload.text || "正在等待新的语音片段";
      break;
    case "final":
      finalizedSegments.push(payload.rawText);
      updateTranscriptViews();
      setMessage("一句话已经确认，Gemma 正在做补标点和整理。");
      break;
    case "polished":
      polishedSegments.set(payload.segmentId, payload.text);
      updateTranscriptViews();
      if (payload.warning) {
        setMessage(payload.warning);
      } else {
        setMessage("Gemma 已更新当前句子的整理结果。");
      }
      break;
    case "input-complete":
      setConnectionState("录音已停止", "pending");
      recorderState.textContent = "音频采集已结束，正在等待 Gemma 完成最后整理...";
      setMessage("录音已经停止，Gemma 正在整理最后结果。");
      break;
    case "full-polish-started":
      fullPolishInProgress = true;
      polishedText.textContent = payload.text || polishedText.textContent;
      copyButton.disabled = true;
      recorderState.textContent = "逐句整理已完成，Gemma 正在根据整体语义做最后理顺...";
      setMessage("Gemma 正在结合全文上下文做最后理顺。");
      break;
    case "full-polish-complete":
      fullPolishInProgress = false;
      polishedText.textContent = payload.text || polishedText.textContent;
      copyButton.disabled = !polishedText.textContent.trim();
      if (payload.warning) {
        setMessage(payload.warning);
      } else {
        setMessage("全文理顺已经完成。");
      }
      break;
    case "session-complete":
      setConnectionState("本轮转写已结束", "idle");
      recorderState.textContent = "你可以再次开始实时转写。";
      if (payload.fullPolishedText) {
        polishedText.textContent = payload.fullPolishedText;
      }
      copyButton.disabled = !polishedText.textContent.trim();
      if (payload.warning) {
        setMessage(payload.warning);
      } else if (!finalizedSegments.length) {
        setMessage("本轮没有识别到有效语音。");
      } else {
        setMessage("实时转写已完成。");
      }
      if (socket) {
        socket.close();
        socket = null;
      }
      setControls(false);
      break;
    case "error":
      setMessage(payload.message || "实时识别发生错误", true);
      setConnectionState("连接异常", "error");
      if (socket) {
        socket.close();
        socket = null;
      }
      setControls(false);
      break;
    default:
      break;
  }
}

async function createRealtimePipeline() {
  if (!window.AudioWorkletNode) {
    throw new Error("当前浏览器不支持 AudioWorklet，建议使用最新版 Chrome 或 Safari。");
  }

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });

  audioContext = new AudioContext({ latencyHint: "interactive" });
  await audioContext.audioWorklet.addModule("/static/audio-processor.js");

  socket = new WebSocket(getWebSocketUrl());
  socket.binaryType = "arraybuffer";
  socket.addEventListener("message", handleSocketMessage);
  socket.addEventListener("close", () => {
    if (startButton.disabled) {
      setControls(false);
    }
  });

  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", () => reject(new Error("无法连接到实时转写服务")), {
      once: true,
    });
  });

  const readyPromise = waitForSocketReady();
  socket.send(
    JSON.stringify({
      type: "config",
      sampleRate: audioContext.sampleRate,
    })
  );
  await readyPromise;

  sourceNode = audioContext.createMediaStreamSource(mediaStream);
  processorNode = new AudioWorkletNode(audioContext, "pcm-capture-processor");
  sinkNode = audioContext.createGain();
  sinkNode.gain.value = 0;

  processorNode.port.onmessage = (processorEvent) => {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(processorEvent.data);
    }
  };

  sourceNode.connect(processorNode);
  processorNode.connect(sinkNode);
  sinkNode.connect(audioContext.destination);
}

async function destroyRealtimePipeline() {
  if (processorNode) {
    processorNode.port.onmessage = null;
    processorNode.disconnect();
    processorNode = null;
  }
  if (sourceNode) {
    sourceNode.disconnect();
    sourceNode = null;
  }
  if (sinkNode) {
    sinkNode.disconnect();
    sinkNode = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  if (audioContext) {
    await audioContext.close();
    audioContext = null;
  }
}

async function startRealtimeTranscription() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setMessage("当前浏览器不支持麦克风采集。", true);
    return;
  }

  resetSessionView();
  setControls(true);
  setConnectionState("正在连接", "pending");
  recorderState.textContent = "正在申请麦克风并建立实时转写连接...";

  try {
    await createRealtimePipeline();
  } catch (error) {
    await destroyRealtimePipeline();
    if (socket) {
      socket.close();
      socket = null;
    }
    setControls(false);
    setConnectionState("启动失败", "error");
    recorderState.textContent = "实时转写没有成功启动。";
    setMessage(error.message || "无法启动实时转写", true);
    return;
  }
}

async function stopRealtimeTranscription() {
  if (!socket) {
    return;
  }

  setControls(false);
  setConnectionState("正在结束录音", "pending");
  recorderState.textContent = "正在发送最后一段音频...";

  socket.send(JSON.stringify({ type: "end" }));
  await destroyRealtimePipeline();
  setConnectionState("录音已停止", "pending");
  recorderState.textContent = "音频采集已结束，正在等待 Gemma 完成最后整理...";
  setMessage("录音已经停止，正在后台整理最后结果。");
}

function clearTranscript() {
  resetSessionView();
  setMessage("已清空当前转写结果。");
}

async function copyPolishedText() {
  const content = polishedText.textContent.trim();
  if (!content || content === "句子结束后会由 Gemma 自动整理") {
    return;
  }
  await navigator.clipboard.writeText(content);
  setMessage("整理后的全文已复制到剪贴板。");
}

startButton.addEventListener("click", startRealtimeTranscription);
stopButton.addEventListener("click", stopRealtimeTranscription);
clearButton.addEventListener("click", clearTranscript);
copyButton.addEventListener("click", copyPolishedText);

resetSessionView();
setControls(false);
refreshHealth();
