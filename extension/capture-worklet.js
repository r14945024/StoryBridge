// Runs in the audio thread: hands each 128-sample block of the video's sound to the page, with the frame number
// of its first sample (the page turns that into the film time it is heard at: see content.js, filmTimeOf).
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0];
    if (ch && ch.length) {
      const n = ch[0].length, mono = new Float32Array(n);
      for (let c = 0; c < ch.length; c++) for (let i = 0; i < n; i++) mono[i] += ch[c][i] / ch.length;
      this.port.postMessage({ d: mono, f: currentFrame }, [mono.buffer]);
    }
    return true;
  }
}
registerProcessor("sb-capture", Capture);
