#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
MODELS_DIR="$ROOT_DIR/models"
ARCHIVE_URL="${REALTIME_ASR_MODEL_URL:-https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2}"
ARCHIVE_NAME=$(basename "$ARCHIVE_URL")
MODEL_DIR_NAME="${REALTIME_ASR_MODEL_DIR_NAME:-sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30}"
MODEL_DIR_PATH="$MODELS_DIR/$MODEL_DIR_NAME"

mkdir -p "$MODELS_DIR"

if [ -d "$MODEL_DIR_PATH" ]; then
  echo "Realtime ASR model already exists at $MODEL_DIR_PATH"
  exit 0
fi

cd "$MODELS_DIR"
curl -L --fail -o "$ARCHIVE_NAME" "$ARCHIVE_URL"
tar -xvf "$ARCHIVE_NAME"
rm -f "$ARCHIVE_NAME"

echo "Realtime ASR model downloaded to $MODEL_DIR_PATH"
