/* One caller per call. Keep only scores, never the audio, between turns. */
const CallVoice = (() => {
  'use strict';

  // Preview and commit the same immutable result, so replays cannot add votes.
  function combine(previous, clip) {
    if (!clip?.age) return previous;
    const {probs, warnings} = clip.age;
    // Use provisional clips only until the first clean recording arrives.
    if (previous && Boolean(warnings.length) !== Boolean(previous.age.warnings.length)) {
      if (warnings.length) return previous;
      previous = null;
    }
    const weight = Math.min(5, clip.duration_s);
    const total = (previous?.weight || 0) + weight;
    const mean = {};
    for (const [group, score] of Object.entries(probs)) {
      const sum = previous ? previous.age.probs[group] * previous.weight : 0;
      mean[group] = (sum + score * weight) / total;
    }
    return {age:{probs:mean, warnings}, weight:total, count:(previous?.count || 0) + 1};
  }

  // Energy gate with hysteresis. Keep the onset, wait through pauses, discard clicks.
  class TurnDetector {
    constructor(rate) {
      this.rate = rate;
      this.noise = .0015;
      this.reset();
    }
    reset() {
      this.frames = [];
      this.duration = this.voiced = this.quiet = this.onset = 0;
      this.speaking = false;
      this.level = 0;
    }
    push(frame) {
      const dt = frame.length / this.rate;
      let sum = 0, squares = 0;
      for (const x of frame) { sum += x; squares += x * x; }
      this.level = Math.sqrt(Math.max(0, squares / frame.length - (sum / frame.length) ** 2));
      const loud = this.level > (this.speaking ? Math.max(.004, 1.7 * this.noise) : Math.max(.008, 3 * this.noise));
      this.frames.push(frame);
      this.duration += dt;
      if (!this.speaking) {
        while (this.duration > .35) this.duration -= this.frames.shift().length / this.rate;
        this.onset = loud ? this.onset + dt : 0;
        if (!loud) this.noise += .04 * (Math.min(.02, this.level) - this.noise);
        if (this.onset < .075) return;
        this.speaking = true;
        this.voiced = this.onset;
        return;
      }
      if (loud) this.voiced += dt;
      this.quiet = loud ? 0 : this.quiet + dt;
      if (this.quiet < .8 && this.duration < 19) return;
      let pcm;
      if (this.voiced >= .14) {
        // Retain 240 ms of trailing silence and enough context for short replies.
        const length = Math.round(this.rate * (this.duration - Math.max(0, this.quiet - .24)));
        pcm = new Float32Array(Math.max(length, Math.ceil(.9 * this.rate)));
        let offset = 0;
        for (const part of this.frames) {
          if (offset >= length) break;
          pcm.set(part.subarray(0, length - offset), offset);
          offset += part.length;
        }
      }
      this.reset();
      return pcm;
    }
  }

  class Microphone {
    constructor(onTurn, onLevel, onLost) {
      this.onTurn = onTurn;
      this.onLevel = onLevel;
      this.onLost = onLost;
      this.listening = false;
      this.sequence = 0;
    }
    async open() {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context || !navigator.mediaDevices?.getUserMedia)
        throw new Error('Micro cần HTTPS hoặc localhost. Bạn vẫn có thể chat hoặc tải tệp.');
      const ctx = this.context = new Context();
      const resumed = ctx.resume().catch(() => false);
      const stream = await navigator.mediaDevices.getUserMedia({audio:{
        channelCount:1, echoCancellation:true, noiseSuppression:true, autoGainControl:true,
      }});
      if (this.closed) { stream.getTracks().forEach(track => track.stop()); return; }
      this.stream = stream;
      stream.getAudioTracks()[0].onended = this.onLost;
      const running = await resumed;
      if (this.closed) return;
      if (running === false) throw new Error('Không mở được âm thanh. Bấm Bật mic để thử lại.');
      this.detector = new TurnDetector(ctx.sampleRate);
      const source = ctx.createMediaStreamSource(stream);
      if (ctx.audioWorklet) {
        await ctx.audioWorklet.addModule('/static/mic-worklet.js?v=2');
        if (this.closed) return;
        this.node = new AudioWorkletNode(ctx, 'mic-frames', {channelCount:1, channelCountMode:'explicit'});
        this.node.port.onmessage = ({data}) => {
          if (data.id === this.sequence) this.process(data.samples);
        };
        this.node.onprocessorerror = this.onLost;
      } else {
        // Older embedded browsers without AudioWorklet.
        this.node = ctx.createScriptProcessor(1024, 1, 1);
        this.node.onaudioprocess = event => {
          if (this.listening) this.process(event.inputBuffer.getChannelData(0).slice());
        };
      }
      source.connect(this.node).connect(ctx.destination);
    }
    listen(enabled) {
      if (!this.node || this.closed || this.listening === enabled) return;
      this.listening = enabled;
      this.detector.reset();
      this.sequence++;
      this.node.port?.postMessage(enabled ? this.sequence : 0);
    }
    process(samples) {
      if (!this.listening || this.closed) return;
      const pcm = this.detector.push(samples);
      this.onLevel(this.detector.level, this.detector.speaking);
      if (pcm) {
        this.listen(false);
        this.onTurn(AudioUtils.encodeWav(pcm, this.context.sampleRate));
      }
    }
    close() {
      this.closed = true;
      this.listening = false;
      this.detector?.reset();
      this.node?.disconnect();
      this.node?.port?.close();
      this.stream?.getTracks().forEach(track => track.stop());
      this.context?.close().catch(() => {});
    }
  }

  return {combine, TurnDetector, Microphone};
})();
if (typeof module !== 'undefined') module.exports = CallVoice;
