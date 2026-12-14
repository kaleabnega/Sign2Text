// Sign2Text browser core: the same features, model and decision rules as
// sign2text/landmarks.py, training/candidate.py and sign2text/recognition.py.
// No DOM access, so Node can test it (docs/check-model.mjs).

export const FRAMES = 32;
export const HAND_POINTS = 21;
export const FEATURES = 2 * HAND_POINTS * 3;

function decode({ shape, data }) {
  const bytes = typeof atob === "function"
    ? Uint8Array.from(atob(data), (c) => c.charCodeAt(0))
    : new Uint8Array(Buffer.from(data, "base64"));
  return { shape, values: new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4) };
}

// landmarks.py features(): centre each hand, scale by its Frobenius norm,
// slot by MediaPipe's handedness label (left = 0, right = 1).
export function features(hands) {
  const out = new Float32Array(FEATURES);
  for (const { points, label } of hands) {
    const mean = [0, 0, 0];
    for (const p of points) { mean[0] += p.x; mean[1] += p.y; mean[2] += p.z; }
    for (let k = 0; k < 3; k++) mean[k] /= points.length;
    const c = points.map((p) => [p.x - mean[0], p.y - mean[1], p.z - mean[2]]);
    let norm = 0;
    for (const v of c) norm += v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    norm = Math.sqrt(norm) + 1e-6;
    const base = (label.toLowerCase() === "left" ? 0 : 1) * HAND_POINTS * 3;
    c.forEach((v, i) => { for (let k = 0; k < 3; k++) out[base + i * 3 + k] = v[k] / norm; });
  }
  return out;
}

export class Model {
  constructor(json) {
    if (json.schema !== "sign2text-web-v1" || json.frames !== FRAMES || json.features !== FEATURES) {
      throw new Error("Unsupported model file");
    }
    this.labels = json.labels;
    const L = json.layers;
    this.c1 = { w: decode(L.conv1.weight), b: decode(L.conv1.bias).values, pad: L.conv1.padding, dil: L.conv1.dilation };
    this.c2 = { w: decode(L.conv2.weight), b: decode(L.conv2.bias).values, pad: L.conv2.padding, dil: L.conv2.dilation };
    this.fc = { w: decode(L.linear.weight), b: decode(L.linear.bias).values };
  }

  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Model download failed (${response.status})`);
    return new Model(await response.json());
  }

  // Conv1d (kernel 3) + folded BatchNorm + ReLU. x is [channels][time].
  static conv(x, { w, b, pad, dil }) {
    const [outC, inC, K] = w.shape;
    const T = x[0].length;
    const y = [];
    for (let o = 0; o < outC; o++) {
      const row = new Float32Array(T).fill(b[o]);
      for (let i = 0; i < inC; i++) {
        const xi = x[i];
        for (let k = 0; k < K; k++) {
          const wk = w.values[(o * inC + i) * K + k];
          if (wk === 0) continue;
          const shift = k * dil - pad;
          for (let t = Math.max(0, -shift); t < Math.min(T, T - shift); t++) row[t] += wk * xi[t + shift];
        }
      }
      for (let t = 0; t < T; t++) if (row[t] < 0) row[t] = 0;
      y.push(row);
    }
    return y;
  }

  // frames: Float32Array of FRAMES * FEATURES. Returns softmax scores.
  scores(frames) {
    const x = [];
    for (let c = 0; c < FEATURES; c++) {
      const row = new Float32Array(FRAMES);
      for (let t = 0; t < FRAMES; t++) row[t] = frames[t * FEATURES + c];
      x.push(row);
    }
    // Append frame-to-frame differences (first difference is zero).
    for (let c = 0; c < FEATURES; c++) {
      const row = new Float32Array(FRAMES);
      for (let t = 1; t < FRAMES; t++) row[t] = x[c][t] - x[c][t - 1];
      x.push(row);
    }
    const y = Model.conv(Model.conv(x, this.c1), this.c2);
    const half = FRAMES / 2;
    const pooled = new Float32Array(y.length * 3);
    y.forEach((row, c) => {
      let a = 0, b = 0, m = -Infinity;
      for (let t = 0; t < FRAMES; t++) {
        if (t < half) a += row[t]; else b += row[t];
        if (row[t] > m) m = row[t];
      }
      pooled[c] = a / half; pooled[y.length + c] = b / half; pooled[2 * y.length + c] = m;
    });
    const [n, d] = this.fc.w.shape;
    const logits = new Float64Array(n);
    for (let o = 0; o < n; o++) {
      let s = this.fc.b[o];
      for (let i = 0; i < d; i++) s += this.fc.w.values[o * d + i] * pooled[i];
      logits[o] = s;
    }
    const max = Math.max(...logits);
    const exp = logits.map((v) => Math.exp(v - max));
    const sum = exp.reduce((p, v) => p + v, 0);
    return Array.from(exp, (v) => v / sum);
  }

  predict(frames) {
    const probs = this.scores(frames);
    let i = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[i]) i = k;
    return { prediction: this.labels[i], confidence: probs[i], scores: probs };
  }
}

const isEmpty = (frame) => !frame.some((v) => v !== 0);

// recognition.py Recognizer, live mode with capture timestamps.
export class Recognizer {
  static STRIDE = 4;
  static END_SECONDS = 0.5;
  static REPEAT_SECONDS = 1.0;
  static MIN_SECONDS = 0.8;

  constructor(model, threshold = 0.9) {
    this.model = model;
    this.threshold = threshold;
    this.reset();
  }

  reset() {
    this.status = "Waiting for hands";
    this.spoken = null;
    this.previous = null;
    this.quietSince = null;
    this.last = null;
    this.clearSegment();
  }

  clearSegment() {
    this.frames = [];
    this.start = null;
    this.lastHand = null;
    this.missing = 0;
    this.sincePrediction = 0;
    this.candidate = null;
    this.matches = 0;
  }

  append(frame) {
    this.frames.push(frame);
    const max = FRAMES + Recognizer.STRIDE;
    if (this.frames.length > max) this.frames.splice(0, this.frames.length - max);
  }

  classify(frames) {
    if (!frames.length) return null;
    const seq = new Float32Array(FRAMES * FEATURES);
    let coverage = 0;
    for (let j = 0; j < FRAMES; j++) {
      // np.linspace(0, n - 1, FRAMES).astype(int)
      const index = Math.trunc(FRAMES === 1 ? 0 : (j * (frames.length - 1)) / (FRAMES - 1));
      seq.set(frames[index], j * FEATURES);
      if (!isEmpty(frames[index])) coverage++;
    }
    if (coverage < FRAMES * 0.65) {
      this.status = `Tracking gaps: ${coverage}/${FRAMES} samples`;
      return null;
    }
    const result = this.model.predict(seq);
    this.last = result;
    if (!result.prediction || result.prediction === "UNKNOWN") {
      this.status = "Unrecognized motion";
      return null;
    }
    if (result.confidence < this.threshold) {
      this.status = `Low score: ${(100 * result.confidence).toFixed(1)}% < ${Math.round(100 * this.threshold)}%`;
      return null;
    }
    this.status = "Checking consistency";
    return result;
  }

  finishShortSign() {
    if (this.frames.length >= FRAMES + Recognizer.STRIDE) return null;
    if (this.frames.length < 8) { this.status = "Too few hand samples"; return null; }
    if (this.lastHand - this.start < Recognizer.MIN_SECONDS) { this.status = "Sign too short"; return null; }
    const segment = this.frames.slice();
    const result = this.classify(segment);
    if (!result) return null;
    if (result.prediction === this.spoken) { this.status = "Repeat blocked: rest 1 second"; return null; }
    const earlier = this.classify(segment.slice(0, -2));
    if (earlier && earlier.prediction === result.prediction) { this.status = "Sign accepted"; return result; }
    if (earlier) this.status = "Conflicting predictions";
    return null;
  }

  pause(now) {
    if (this.quietSince === null) this.quietSince = this.previous !== null ? this.previous : now;
    this.missing += 1;
    let result = null;
    if (this.frames.length && now - this.lastHand >= Recognizer.END_SECONDS) {
      result = this.finishShortSign();
      if (result) this.spoken = result.prediction;
      this.clearSegment();
    }
    if (now - this.quietSince >= Recognizer.REPEAT_SECONDS) this.spoken = null;
    return result;
  }

  // frame: Float32Array(FEATURES); now: capture time in seconds.
  push(frame, now) {
    if (!Number.isFinite(now)) throw new Error("Capture timestamp must be finite");
    if (this.previous !== null) {
      const delta = now - this.previous;
      if (delta === 0) return null;
      if (delta < 0 || delta > Recognizer.END_SECONDS) {
        this.status = "Video gap: tracking reset";
        this.clearSegment();
        this.quietSince = null;
        this.previous = null;
      }
    }
    if (isEmpty(frame)) {
      const result = this.pause(now);
      this.previous = now;
      return result;
    }
    this.previous = now;
    if (!this.frames.length) this.start = now;
    else if (!this.missing) this.quietSince = null;
    if (this.missing) {
      if (this.frames.length) {
        for (let k = 0; k < Math.min(this.missing, FRAMES); k++) this.append(new Float32Array(FEATURES));
      }
      this.missing = 0;
    }
    this.append(frame);
    this.lastHand = now;
    this.sincePrediction += 1;
    if (this.frames.length < FRAMES) this.status = `Collecting motion: ${this.frames.length}/${FRAMES}`;
    if (this.frames.length < FRAMES || this.sincePrediction < Recognizer.STRIDE
        || now - this.start < Recognizer.MIN_SECONDS) return null;
    this.sincePrediction = 0;
    const result = this.classify(this.frames.slice(-FRAMES));
    const label = result ? result.prediction : null;
    this.matches = label === this.candidate ? this.matches + 1 : 1;
    this.candidate = label;
    const required = this.spoken ? 3 : 2;
    if (result && label === this.spoken) this.status = "Repeat blocked: rest 1 second";
    else if (result) this.status = `Confirming sign: ${this.matches}/${required}`;
    if (result && label !== this.spoken && this.matches >= required) {
      this.status = "Sign accepted";
      this.spoken = label;
      return result;
    }
    return null;
  }
}

// graphics.py project(): centre, yaw about Y, pitch about X, perspective from four radii.
export function project(points, yawDeg, pitchDeg, radius) {
  const a = (yawDeg * Math.PI) / 180, b = (pitchDeg * Math.PI) / 180;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const n = points.length;
  const m = [0, 0, 0];
  for (const p of points) { m[0] += p[0]; m[1] += p[1]; m[2] += p[2]; }
  for (let k = 0; k < 3; k++) m[k] /= n;
  const out = points.map(([x0, y0, z0]) => {
    const x = x0 - m[0], y = y0 - m[1], z = z0 - m[2];
    // R = Rx(pitch) @ Ry(yaw)
    const x1 = ca * x + sa * z, z1 = -sa * x + ca * z;
    return [x1, cb * y - sb * z1, sb * y + cb * z1];
  });
  let r = 1e-6;
  for (const p of out) r = Math.max(r, Math.hypot(p[0], p[1], p[2]));
  for (const p of out) {
    p[0] /= r; p[1] /= r; p[2] /= r;
    const s = (radius * 4) / (4 + p[2]);
    p[0] *= s; p[1] *= s;
  }
  return out;
}

// MediaPipe hand connections (21 points).
export const EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
