// The 3 models run here, on the visitor's computer. The photo is never sent anywhere.
importScripts("ort/ort.wasm.min.js");
ort.env.wasm.wasmPaths = new URL("ort/", self.location.href).href;
ort.env.wasm.numThreads = 1;

const sessions = {};
let heads;

// Read one file. After the first visit it comes from the browser's cache.
async function readFile(url, onBytes) {
  let cache = null;
  try { cache = await caches.open("met-lens-v1"); } catch (e) { /* private window: no cache */ }
  let answer = cache && await cache.match(url);
  if (!answer) {
    answer = await fetch(url);
    if (!answer.ok) throw new Error(url + " " + answer.status);
    if (cache) { try { await cache.put(url, answer.clone()); } catch (e) { /* no space: continue */ } }
  }
  const data = new Uint8Array(await answer.arrayBuffer());
  onBytes(data.length);
  return data;
}

async function loadModel(name, info) {
  const all = new Uint8Array(info.size);
  let place = 0, done = 0;
  for (const part of info.parts) {
    const data = await readFile(part, n => { done += n; postMessage({ type: "progress", name, value: done / info.size }); });
    all.set(data, place);
    place += data.length;
  }
  sessions[name] = await ort.InferenceSession.create(all, { executionProviders: ["wasm"] });
  postMessage({ type: "ready", name });
}

const softmax = v => { const m = Math.max(...v), e = v.map(x => Math.exp(x - m)), s = e.reduce((a, b) => a + b); return e.map(x => x / s); };

// SigLIP 2: the file already has the Keras layer and the Grad-CAM steps inside
async function runSiglip(pixels) {
  const x = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) for (let c = 0; c < 3; c++) x[c * 224 * 224 + i] = pixels[i * 3 + c] / 127.5 - 1;
  const out = await sessions["SigLIP 2"].run({ x: new ort.Tensor("float32", x, [1, 3, 224, 224]) });
  return { features: Array.from(out.features.data), probs: Array.from(out.probs.data), heat: Array.from(out.heat.data), size: 14 };
}

// ConvNeXtTiny and EfficientNetV2B0: last maps -> average -> 5 percentages -> Grad-CAM
async function runCnn(name, pixels) {
  const out = await sessions[name].run({ x: new ort.Tensor("float32", Float32Array.from(pixels), [1, 224, 224, 3]) });
  const maps = out.maps.data, { W, b } = heads[name], n = W.length;
  const mean = new Float64Array(n);
  for (let p = 0; p < 49; p++) for (let c = 0; c < n; c++) mean[c] += maps[p * n + c] / 49;
  const probs = softmax(b.map((v, k) => v + mean.reduce((s, m, c) => s + m * W[c][k], 0)));
  const best = probs.indexOf(Math.max(...probs));
  // How much each map helps the best department
  const weight = W.map(w => probs[best] * (w[best] - probs.reduce((s, p, k) => s + p * w[k], 0)) / 49);
  const heat = [];
  for (let p = 0; p < 49; p++) { let s = 0; for (let c = 0; c < n; c++) s += maps[p * n + c] * weight[c]; heat.push(Math.max(0, s)); }
  return { probs, heat, size: 7 };
}

let line = Promise.resolve();   // one job at a time
onmessage = ({ data }) => {
  line = line.then(async () => {
    try {
      if (data.type === "load") { heads = data.heads || heads; if (!sessions[data.name]) await loadModel(data.name, data.info); }
      if (data.type === "run") {
        const result = data.name === "SigLIP 2" ? await runSiglip(data.pixels) : await runCnn(data.name, data.pixels);
        postMessage({ type: "result", name: data.name, job: data.job, result });
      }
    } catch (e) { postMessage({ type: "error", name: data.name, job: data.job, message: String(e && e.message || e) }); }
  });
};
