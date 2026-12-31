// The output remains silent. Forward only complete 20 ms frames from a listening window.
class MicFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Float32Array(Math.round(sampleRate / 50));
    this.windowId = this.offset = 0;
    this.port.onmessage = ({data}) => {
      this.windowId = data;
      this.offset = 0;
    };
  }
  process(inputs) {
    const samples = inputs[0][0];
    if (this.windowId && samples) {
      for (const x of samples) {
        this.frame[this.offset++] = x;
        if (this.offset === this.frame.length) {
          this.port.postMessage({id:this.windowId, samples:this.frame});
          this.offset = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor('mic-frames', MicFrames);
