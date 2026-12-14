// Sign2Text browser demo: camera or example clip -> MediaPipe -> features -> model -> decision.
// Mirrors sign2text/landmarks.py (_LiveDetector), __main__.py sampling and graphics.py drawing.
import { Model, Recognizer, features, project, EDGES, FRAMES, FEATURES } from "./core.js";

// MediaPipe Tasks 0.10.21, the same release as the Python mediapipe package.
const TASKS = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";
const MODELS = {
  hands: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
  face: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
};
const SAMPLE_RATE = 16;          // __main__.py samples up to 16 times per second
const SEARCH_INTERVAL = 6;       // landmarks.py face search every six samples
const TRAIL_SECONDS = 0.55;      // graphics.py fingertip history
const COLORS = ["#5ee3bd", "#ffad5c"];
const TIPS = [4, 8, 12, 16, 20];

const $ = (id) => document.getElementById(id);
const view = $("view"), ctx = view.getContext("2d");
const panel = $("hand3d"), pctx = panel.getContext("2d");
const work = document.createElement("canvas"), wctx = work.getContext("2d", { willReadFrequently: false });
const crop = document.createElement("canvas"), cctx = crop.getContext("2d");

const state = {
  model: null, recognizer: null, hands: null, faces: null, signs: [],
  source: null,            // { kind: "camera" | "clip", video, stream?, mirror, done? }
  busy: false, nextSample: 0, frames: 0, rateStart: 0,
  box: null, misses: 0, untilSearch: 0, shape: null,
  geometry: [], trails: [[], []], previousWrists: {}, lastTrackTime: -1,
  yaw: 0, pitch: 0, drag: null,
};

// ---------- MediaPipe Tasks ----------
const HAND_OPTIONS = {
  runningMode: "VIDEO", numHands: 2,
  minHandDetectionConfidence: 0.55, minHandPresenceConfidence: 0.55, minTrackingConfidence: 0.55,
};

async function loadTrackers() {
  const { FilesetResolver, HandLandmarker, FaceDetector } = await import(`${TASKS}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${TASKS}/wasm`);
  const make = async (delegate) => Promise.all([
    HandLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: MODELS.hands, delegate }, ...HAND_OPTIONS }),
    FaceDetector.createFromOptions(files, { baseOptions: { modelAssetPath: MODELS.face, delegate }, runningMode: "IMAGE", minDetectionConfidence: 0.5 }),
  ]);
  let hands, faces;
  try { [hands, faces] = await make("GPU"); } catch { [hands, faces] = await make("CPU"); }
  state.handLandmarker = hands;
  state.faceDetector = faces;
  state.lastStamp = 0;
}

// landmarks.py _rgb(): bound the detector input to 640 px on the long side.
function bounded(source, sx, sy, sw, sh, canvas, c2d) {
  const scale = Math.min(1, 640 / Math.max(sw, sh));
  canvas.width = Math.max(1, Math.round(sw * scale));
  canvas.height = Math.max(1, Math.round(sh * scale));
  c2d.drawImage(source, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
  return canvas;
}

// landmarks.py _signer_box(): square over head and upper body, clipped to the frame.
// face is { xCenter, yCenter, width } relative to the frame.
function signerBox(width, height, face) {
  const cx = face.xCenter * width, cy = face.yCenter * height;
  const side = Math.min(height, width, Math.max(192, Math.round(5.5 * face.width * width)));
  const left = Math.min(width - side, Math.max(0, Math.round(cx - 0.5 * side)));
  const top = Math.min(height - side, Math.max(0, Math.round(cy - 0.36 * side)));
  return [left, top, side];
}

function resetTracking() {
  state.box = null; state.misses = 0; state.untilSearch = 0; state.shape = null;
  state.geometry = []; state.trails = [[], []]; state.previousWrists = {};
  // Restart the hand tracker so it does not carry hands across sources.
  if (state.handLandmarker) state.handLandmarker.setOptions(HAND_OPTIONS);
}

// landmarks.py _LiveDetector.__call__
async function detect(video) {
  const width = video.videoWidth, height = video.videoHeight;
  const shape = `${width}x${height}`;
  if (state.shape !== shape) { resetTracking(); state.shape = shape; }
  if (state.untilSearch === 0 && Math.min(width, height) > 300) {
    const image = bounded(video, 0, 0, width, height, work, wctx);
    const found = state.faceDetector.detect(image).detections || [];
    if (found.length) {
      const b = found.reduce((a, c) => (c.boundingBox.width > a.boundingBox.width ? c : a)).boundingBox;
      state.box = signerBox(width, height, {
        xCenter: (b.originX + b.width / 2) / image.width,
        yCenter: (b.originY + b.height / 2) / image.height,
        width: b.width / image.width,
      });
      state.misses = 0;
    } else if (++state.misses >= 2) {
      state.box = null;
    }
    state.untilSearch = SEARCH_INTERVAL;
  }
  if (state.untilSearch) state.untilSearch -= 1;
  const [left, top, w, h] = state.box ? [state.box[0], state.box[1], state.box[2], state.box[2]] : [0, 0, width, height];
  state.lastStamp = Math.max(state.lastStamp + 1, performance.now());
  const result = state.handLandmarker.detectForVideo(bounded(video, left, top, w, h, crop, cctx), state.lastStamp);
  const marks = result.landmarks || [];
  const sides = result.handedness || result.handednesses || [];
  // MediaPipe Tasks labels handedness opposite to the legacy Python solution the
  // model was trained with (checked on the KArSL reference clips), so swap it.
  const swap = { Left: "Right", Right: "Left" };
  const hands = marks.map((points, i) => ({ points, label: swap[sides[i] && sides[i][0] && sides[i][0].categoryName] || "Left" }));
  // Source-pixel geometry for drawing (landmarks.py self.geometry).
  state.geometry = marks.map((points) => points.map((p) => [left + p.x * w, top + p.y * h, p.z * w]));
  return features(hands);
}

// ---------- Sampling loop ----------
async function tick() {
  requestAnimationFrame(tick);
  const src = state.source;
  draw();
  if (!src || state.busy) return;
  const video = src.video;
  const now = performance.now() / 1000;
  if (src.kind === "clip" && video.ended) {
    // Let the recognizer see the signer's hands drop out, as after a real sign.
    if (!src.endedAt) src.endedAt = now;
    if (now >= state.nextSample) {
      state.nextSample = Math.max(state.nextSample + 1 / SAMPLE_RATE, now);
      state.geometry = [];
      handle(state.recognizer.push(new Float32Array(FEATURES), now));
    }
    if (now - src.endedAt > 1.6) finishClip();
    return;
  }
  if (video.readyState < 2 || video.paused || now < state.nextSample) return;
  state.nextSample = Math.max(state.nextSample + 1 / SAMPLE_RATE, now);
  state.busy = true;
  try {
    const frame = await detect(video);
    if (state.source !== src) return;
    track(now);
    handle(state.recognizer.push(frame, now));
    countRate(now);
  } catch (err) {
    console.error(err);
    setStatus("Tracking error. Reload the page if this repeats.");
  } finally {
    state.busy = false;
  }
}

function countRate(now) {
  state.frames += 1;
  if (now - state.rateStart >= 1) {
    $("rate").textContent = `${(state.frames / (now - state.rateStart)).toFixed(1)} samples/s`;
    state.frames = 0; state.rateStart = now;
  }
}

function handle(result) {
  const r = state.recognizer;
  setStatus(r.status);
  const n = Math.min(r.frames.length, FRAMES);
  $("collect").style.width = `${(100 * n) / FRAMES}%`;
  if (r.last) showScores(r.last);
  if (!result) return;
  const word = title(result.prediction);
  $("word").textContent = word;
  $("confidence").textContent = `${(100 * result.confidence).toFixed(1)}% confidence`;
  const card = $("word").parentElement;
  card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
  if ($("speak").checked && "speechSynthesis" in window) {
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(word));
  }
  if (state.source && state.source.kind === "clip") state.source.result = result.prediction;
}

const title = (s) => s.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
const setStatus = (text) => { $("status").textContent = text; };

function showScores(result) {
  const top = result.scores.map((p, i) => [p, state.model.labels[i]]).sort((a, b) => b[0] - a[0]).slice(0, 4);
  $("scores").replaceChildren(...top.map(([p, label]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span>${title(label)}</span><span class="bar"><div style="width:${(100 * p).toFixed(1)}%"></div></span><span class="pct">${(100 * p).toFixed(1)}%</span>`;
    return li;
  }));
}

// ---------- graphics.py: wrist matching and fingertip trails ----------
function track(t) {
  const points = state.geometry;
  if (!(t - state.lastTrackTime > 0 && t - state.lastTrackTime <= 0.25)) state.previousWrists = {};
  state.lastTrackTime = t;
  const active = {};
  const remaining = new Set(points.map((_, i) => i));
  const pairs = [];
  for (const [slot, old] of Object.entries(state.previousWrists)) {
    points.forEach((hand, i) => pairs.push([Math.hypot(old[0] - hand[0][0], old[1] - hand[0][1]), Number(slot), i]));
  }
  pairs.sort((a, b) => a[0] - b[0]);
  for (const [distance, slot, i] of pairs) {
    if (distance < 140 * scaleToView() && !(slot in active) && remaining.has(i)) { active[slot] = points[i]; remaining.delete(i); }
  }
  state.trails.forEach((path, slot) => {
    if (!(slot in active)) {
      path.length = 0;
      if (remaining.size) { const i = remaining.values().next().value; remaining.delete(i); active[slot] = points[i]; }
    }
    if (slot in active) {
      path.push([t, TIPS.map((k) => active[slot][k])]);
      while (t - path[0][0] > TRAIL_SECONDS) path.shift();
      if (path.length > 24) path.shift();
    }
  });
  state.previousWrists = Object.fromEntries(Object.entries(active).map(([s, h]) => [s, h[0]]));
  state.active = active;
}

// graphics.py matches wrists in a 768-pixel viewport; convert to source pixels.
function scaleToView() {
  const v = state.source && state.source.video;
  if (!v || !v.videoWidth) return 1;
  return 1 / Math.min(768 / v.videoWidth, 576 / v.videoHeight);
}

// ---------- Drawing ----------
function fit(video) {
  const s = Math.min(view.width / video.videoWidth, view.height / video.videoHeight);
  const w = video.videoWidth * s, h = video.videoHeight * s;
  return { s, x: (view.width - w) / 2, y: (view.height - h) / 2, w, h };
}

function draw() {
  ctx.fillStyle = "#070d14";
  ctx.fillRect(0, 0, view.width, view.height);
  const src = state.source;
  if (src && src.video.videoWidth) {
    const v = src.video, f = fit(v);
    ctx.save();
    if (src.mirror) { ctx.translate(view.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(v, f.x, f.y, f.w, f.h);
    const map = ([x, y]) => [f.x + x * f.s, f.y + y * f.s];
    if (state.box) {
      ctx.strokeStyle = "rgba(161,182,201,.45)"; ctx.setLineDash([8, 8]); ctx.lineWidth = 2;
      ctx.strokeRect(f.x + state.box[0] * f.s, f.y + state.box[1] * f.s, state.box[2] * f.s, state.box[2] * f.s);
      ctx.setLineDash([]);
    }
    // Fading fingertip trails.
    const now = performance.now() / 1000;
    state.trails.forEach((path, slot) => {
      for (let k = 1; k < path.length; k++) {
        const age = now - path[k - 1][0];
        ctx.globalAlpha = Math.max(0, 1 - age * 1.4);
        ctx.strokeStyle = COLORS[slot]; ctx.lineWidth = 3;
        path[k][1].forEach((b, j) => {
          const a = path[k - 1][1][j];
          const [x1, y1] = map(a), [x2, y2] = map(b);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        });
      }
      ctx.globalAlpha = 1;
    });
    // Skeletons, coloured by tracked slot.
    const active = state.active || {};
    for (const [slot, hand] of Object.entries(active)) {
      const pts = hand.map(map);
      ctx.strokeStyle = COLORS[slot]; ctx.lineWidth = 3;
      for (const [i, j] of EDGES) { ctx.beginPath(); ctx.moveTo(...pts[i]); ctx.lineTo(...pts[j]); ctx.stroke(); }
      pts.forEach((p, i) => {
        ctx.fillStyle = i % 4 ? "#ffffff" : COLORS[slot];
        ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, Math.PI * 2); ctx.fill();
      });
    }
    ctx.restore();
  }
  drawPanel();
}

// graphics.py 3D panel: each hand centred, rotated and projected in its own half.
function drawPanel() {
  pctx.fillStyle = "#0d1823";
  pctx.fillRect(0, 0, panel.width, panel.height);
  pctx.strokeStyle = "#1c2d3c"; pctx.lineWidth = 1;
  for (let x = 20; x < panel.width; x += 24) for (let y = 14; y < panel.height; y += 24) pctx.strokeRect(x, y, 1, 1);
  const active = Object.entries(state.active || {}).filter(() => state.source);
  if (!active.length) {
    pctx.fillStyle = "#a1b6c9"; pctx.font = "15px system-ui"; pctx.textAlign = "center";
    pctx.fillText("Hands appear here once tracked", panel.width / 2, panel.height / 2);
    return;
  }
  const mirror = state.source && state.source.mirror;
  active.sort((a, b) => (mirror ? -1 : 1) * (a[1][0][0] - b[1][0][0]));
  const slotW = panel.width / active.length;
  active.forEach(([slot, hand], k) => {
    const pts = hand.map(([x, y, z]) => [mirror ? -x : x, y, z]);
    const xyz = project(pts, state.yaw, state.pitch, Math.min(slotW, panel.height) * 0.36);
    const cx = slotW * (k + 0.5), cy = panel.height / 2;
    const order = EDGES.map((e) => [e, xyz[e[0]][2] + xyz[e[1]][2]]).sort((a, b) => b[1] - a[1]);
    for (const [[i, j]] of order) {
      pctx.strokeStyle = "#0b131d"; pctx.lineWidth = 7;
      pctx.beginPath(); pctx.moveTo(cx + xyz[i][0], cy + xyz[i][1]); pctx.lineTo(cx + xyz[j][0], cy + xyz[j][1]); pctx.stroke();
      pctx.strokeStyle = COLORS[slot]; pctx.lineWidth = 5;
      pctx.beginPath(); pctx.moveTo(cx + xyz[i][0], cy + xyz[i][1]); pctx.lineTo(cx + xyz[j][0], cy + xyz[j][1]); pctx.stroke();
    }
    xyz.map((p, i) => [p, i]).sort((a, b) => b[0][2] - a[0][2]).forEach(([p, i]) => {
      const r = Math.max(2, 6 - 2 * p[2]);
      pctx.fillStyle = "#0b131d"; pctx.beginPath(); pctx.arc(cx + p[0], cy + p[1], r + 1, 0, Math.PI * 2); pctx.fill();
      pctx.fillStyle = i % 4 ? "#ffffff" : COLORS[slot]; pctx.beginPath(); pctx.arc(cx + p[0], cy + p[1], r, 0, Math.PI * 2); pctx.fill();
    });
  });
  pctx.fillStyle = "#a1b6c9"; pctx.font = "13px system-ui"; pctx.textAlign = "left";
  pctx.fillText(`Yaw ${state.yaw.toFixed(0)}°  Pitch ${state.pitch.toFixed(0)}°`, 10, panel.height - 10);
}

panel.addEventListener("pointerdown", (e) => { state.drag = [e.clientX, e.clientY, state.yaw, state.pitch]; panel.setPointerCapture(e.pointerId); });
panel.addEventListener("pointermove", (e) => {
  if (!state.drag) return;
  const [x0, y0, yaw, pitch] = state.drag;
  state.yaw = Math.max(-80, Math.min(80, yaw + (e.clientX - x0) * 0.5));
  state.pitch = Math.max(-60, Math.min(60, pitch - (e.clientY - y0) * 0.5));
});
panel.addEventListener("pointerup", () => { state.drag = null; });
panel.addEventListener("dblclick", () => { state.yaw = 0; state.pitch = 0; });

// ---------- Sources ----------
function stopSource() {
  const src = state.source;
  if (!src) return;
  if (src.stream) src.stream.getTracks().forEach((t) => t.stop());
  src.video.pause();
  state.source = null;
  state.active = {};
  resetTracking();
  $("stop").hidden = true;
  $("source").textContent = "No input";
  $("rate").textContent = "";
  $("placeholder").hidden = false;
}

function begin(src, label) {
  state.source = src;
  state.recognizer.reset();
  resetTracking();
  state.nextSample = 0; state.frames = 0; state.rateStart = performance.now() / 1000;
  $("placeholder").hidden = true;
  $("source").textContent = label;
  $("collect").style.width = "0";
  $("word").textContent = "—";
  $("confidence").textContent = "Waiting for a sign";
  $("scores").replaceChildren();
}

async function startCamera() {
  stopSource();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("This browser cannot open a camera. Try Chrome, Edge, Firefox or Safari over HTTPS.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    const video = document.createElement("video");
    video.playsInline = true; video.muted = true; video.srcObject = stream;
    await video.play();
    begin({ kind: "camera", video, stream, mirror: true }, `Camera ${video.videoWidth}×${video.videoHeight}`);
    $("stop").hidden = false;
  } catch (err) {
    setStatus(err.name === "NotAllowedError"
      ? "Camera access was blocked. Allow it in the browser's address bar, then press Start camera again."
      : `Could not open the camera (${err.name}).`);
  }
}

async function playClip(sign, button) {
  stopSource();
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.src = sign.clip;
  video.playbackRate = 0.5;  // benchmark.py plays reference clips at half speed
  await new Promise((ok, fail) => { video.onloadeddata = ok; video.onerror = () => fail(new Error("clip")); });
  begin({ kind: "clip", video, mirror: false, sign, button }, `Example: ${sign.name} (KArSL, half speed)`);
  video.playbackRate = 0.5;
  await video.play();
}

function finishClip() {
  const src = state.source;
  const got = src.result ? title(src.result) : null;
  setStatus(got ? `Example finished. Recognized: ${got}.` : "Example finished. No sign was accepted.");
  if (got === src.sign.name) src.button.classList.add("done");
  window.__lastClip = { expected: src.sign.label, got: src.result || null };
  stopSource();
}

async function main() {
  const start = $("start");
  try {
    const [model, signs] = await Promise.all([
      Model.load("model.json"),
      fetch("signs.json").then((r) => r.json()),
      loadTrackers(),
    ]);
    state.model = model;
    state.recognizer = new Recognizer(model);
    state.signs = signs;
    $("sign-list").replaceChildren(...signs.map((sign) => {
      const b = document.createElement("button");
      b.className = "sign";
      b.innerHTML = `<span class="en">${sign.name}</span><span class="ar" lang="ar">${sign.ar}</span><span class="play">▶ Play example</span>`;
      b.addEventListener("click", () => playClip(sign, b).catch(() => setStatus("Could not play the example clip.")));
      return b;
    }));
    start.disabled = false;
    start.textContent = "Start camera";
    window.__sign2text = { state, playClip, ready: true };
  } catch (err) {
    console.error(err);
    start.textContent = "Could not load";
    setStatus("The model or hand tracker failed to load. Check the internet connection and reload.");
  }
  start.addEventListener("click", startCamera);
  $("stop").addEventListener("click", stopSource);
  requestAnimationFrame(tick);
}

main();
