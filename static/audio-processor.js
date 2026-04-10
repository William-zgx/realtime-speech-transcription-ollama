const FRAME_SIZE = 2048;

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(FRAME_SIZE);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) {
      return true;
    }

    const channelData = input[0];
    let readOffset = 0;

    while (readOffset < channelData.length) {
      const remaining = FRAME_SIZE - this.offset;
      const chunkLength = Math.min(remaining, channelData.length - readOffset);
      this.buffer.set(channelData.subarray(readOffset, readOffset + chunkLength), this.offset);
      this.offset += chunkLength;
      readOffset += chunkLength;

      if (this.offset === FRAME_SIZE) {
        const frame = new Float32Array(FRAME_SIZE);
        frame.set(this.buffer);
        this.port.postMessage(frame.buffer, [frame.buffer]);
        this.offset = 0;
      }
    }

    return true;
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
