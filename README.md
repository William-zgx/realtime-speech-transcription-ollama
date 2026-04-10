# 正式实时语音转写 Demo

这个版本不是“录完再传”的准实时，而是正式实时方案：

1. 浏览器用 `AudioWorklet` 持续采集麦克风 PCM 音频
2. 通过 `WebSocket` 把音频块持续发给服务端
3. 服务端用 `sherpa-onnx` 的流式 Zipformer 模型实时识别
4. 句子结束后，再把该句交给本地 `Ollama` 的 `gemma4:e4b` 做补标点和口语整理

## 当前默认模型

- 实时识别：`sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30`
- 句末整理：`gemma4:e4b`

默认接的是中文实时模型，适合普通话实时字幕场景。

## 启动步骤

### 1. 创建虚拟环境并安装依赖

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 下载实时识别模型

```bash
sh scripts/download_realtime_model.sh
```

默认会下载官方发布的：

`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2`

模型会被解压到：

`models/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30`

### 3. 确保 Ollama 服务和 Gemma 模型可用

```bash
ollama serve
ollama pull gemma4:e4b
```

### 4. 启动服务

```bash
./.venv/bin/python server.py
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000) 即可使用。

## 运行行为

- 点击“开始实时转写”后，页面会建立 WebSocket 连接并持续上传麦克风音频
- 你说话时，“临时字幕”会持续刷新
- 停顿约 0.9 秒后，当前句子会被确认到“已确认原始句子”
- 随后 `gemma4:e4b` 会把这一句整理后显示到“Gemma 整理后”

## 可配置项

### 服务地址

```bash
APP_HOST=127.0.0.1
APP_PORT=8000
```

### Ollama

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=gemma4:e4b
OLLAMA_POLISH_LANGUAGE=zh
```

### 实时 ASR

```bash
REALTIME_ASR_MODEL_NAME=sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30
REALTIME_ASR_MODEL_DIR=/absolute/path/to/model-dir
REALTIME_ASR_MODEL_URL=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2
REALTIME_SAMPLE_RATE=16000
REALTIME_FEATURE_DIM=80
REALTIME_NUM_THREADS=2
REALTIME_RULE1_SILENCE=2.4
REALTIME_RULE2_SILENCE=0.9
REALTIME_RULE3_MAX_UTTERANCE=18
```

## 健康检查

```bash
curl http://127.0.0.1:8000/api/health
```

返回里会包含：

- `ollamaModel`
- `realtime.modelName`
- `realtime.modelPresent`
- `realtime.missingFiles`

## 说明

这版的核心目标是“网页端正式实时转写”。如果你后面要继续升级，可以考虑：

- 增加说话人分离
- 换成中英双语流式模型
- 为最终文本增加时间戳
- 把整理模式扩展成会议纪要、待办提取或摘要
