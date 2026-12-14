// Check the JavaScript model against PyTorch reference scores.
// node docs/check-model.mjs [sequences.json]
import { readFileSync } from "node:fs";
import { Model, Recognizer, FEATURES } from "./core.js";

const here = new URL(".", import.meta.url);
const model = new Model(JSON.parse(readFileSync(new URL("model.json", here))));
const decode = (s) => new Float32Array(new Uint8Array(Buffer.from(s, "base64")).buffer);

let worst = 0;
for (const c of JSON.parse(readFileSync(new URL("model-check.json", here))).cases) {
  const probs = model.scores(decode(c.input.data));
  probs.forEach((p, i) => { worst = Math.max(worst, Math.abs(p - c.probs[i])); });
}
console.log(`model: max score difference vs PyTorch ${worst.toExponential(2)}`);
let failed = worst > 1e-4;

if (process.argv[2]) {
  for (const clip of JSON.parse(readFileSync(process.argv[2]))) {
    const rec = new Recognizer(model);
    let mismatches = 0;
    const words = [];
    clip.samples.forEach((s, i) => {
      const [t, word, conf, status] = clip.events[i];
      const frame = decode(s);
      if (frame.length !== FEATURES) throw new Error("bad sample");
      const r = rec.push(frame, t);
      if (r) words.push(r.prediction);
      if ((r ? r.prediction : null) !== word || rec.status !== status
          || (r && Math.abs(r.confidence - conf) > 1e-4)) mismatches++;
    });
    console.log(`${clip.clip.padEnd(24)} ${words.join(",") || "(none)"}  mismatched samples: ${mismatches}/${clip.samples.length}`);
    failed ||= mismatches > 0;
  }
}
process.exit(failed ? 1 : 0);
