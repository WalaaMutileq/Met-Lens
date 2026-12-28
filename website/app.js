// Met Lens - the GitHub version. Everything runs in the visitor's browser.
const $ = id => document.getElementById(id);
const SIZE = 768;                       // SigLIP 2 gives 768 numbers for each photo
const MODELS = ["SigLIP 2", "ConvNeXtTiny", "EfficientNetV2B0"];
const ACCURACY = { "SigLIP 2": 0.922, "ConvNeXtTiny": 0.884, "EfficientNetV2B0": 0.868 };

let D, lang = "en", t, features, words, clueFeatures, art, modelInfo, about = {};
let photo = null, answer = null, job = 0, looks = {}, room = "All", order = [], game = null, stream = null;

// ---------- Small helpers ----------
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fill = (text, values) => text.replace(/\{(\w+)(:,)?\}/g, (_, k) => values[k]);
const pct = p => Math.round(p * 100) + "%";
const dir = () => (lang === "ar" ? "rtl" : "ltr");
const dept = k => (lang === "ar" ? D.arabic[D.classes[k]] : D.classes[k]);
const icon = k => D.icons[D.classes[k]];
const metLink = id => "https://www.metmuseum.org/art/collection/search/" + id;
const note = text => `<div class="note" dir="${dir()}">${text}</div>`;
const pick = list => list[Math.floor(Math.random() * list.length)];
const shuffle = list => { const a = [...list]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

function unit(v) {                      // make the length 1
  let s = 0;
  for (const x of v) s += x * x;
  s = Math.sqrt(s) || 1;
  return Float32Array.from(v, x => x / s);
}
function readVectors(buffer) {          // small whole numbers -> vectors with length 1
  const raw = new Int8Array(buffer), out = [];
  for (let i = 0; i < raw.length; i += SIZE) out.push(unit(raw.subarray(i, i + SIZE)));
  return out;
}
function dot(a, b) { let s = 0; for (let i = 0; i < SIZE; i++) s += a[i] * b[i]; return s; }

// ---------- The models (they run in worker.js) ----------
const worker = new Worker("worker.js");
const ready = {}, progress = {}, waiting = {};

worker.onmessage = ({ data }) => {
  if (data.type === "progress") progress[data.name] = data.value;
  if (data.type === "ready") ready[data.name] = true;
  if (data.type === "result" && waiting[data.name + data.job]) waiting[data.name + data.job].resolve(data.result);
  if (data.type === "error") {
    console.error(data.name, data.message);
    progress.error = true;
    if (waiting[data.name + data.job]) waiting[data.name + data.job].reject(new Error(data.message));
  }
  showProgress();
};
const run = (name, pixels, id) => new Promise((resolve, reject) => {
  waiting[name + id] = { resolve, reject };
  worker.postMessage({ type: "run", name, pixels, job: id });
});

function showProgress() {
  const total = MODELS.reduce((s, m) => s + modelInfo[m].size, 0);
  const done = MODELS.reduce((s, m) => s + modelInfo[m].size * (progress[m] || 0), 0) / total;
  const all = MODELS.every(m => ready[m]);
  $("progress").hidden = all;
  $("progress").querySelector("span").textContent = progress.error
    ? (lang === "ar" ? "تعذّر تحميل أحد النماذج. حدّث الصفحة من فضلك." : "One model could not load. Please refresh the page.")
    : (lang === "ar" ? `تجهيز النماذج (أول مرة فقط): ${pct(done)}` : `Getting the models ready (first visit only): ${pct(done)}`);
  $("progress").querySelector("i").style.width = pct(done);
}

// ---------- Photo -> 224 x 224 (black border, no stretching) ----------
function toPixels(image) {
  let w = image.naturalWidth || image.width, h = image.naturalHeight || image.height;
  const small = Math.min(1, 1600 / Math.max(w, h));
  w = Math.round(w * small); h = Math.round(h * small);
  const side = Math.max(w, h), canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  const c = canvas.getContext("2d", { willReadFrequently: true });
  c.fillStyle = "#000"; c.fillRect(0, 0, side, side);
  c.drawImage(image, Math.floor((side - w) / 2), Math.floor((side - h) / 2), w, h);
  const data = c.getImageData(0, 0, side, side).data;

  // Average of the pixels in each small area (the same as Image.BOX in Python)
  const scale = side / 224, from = [], to = [];
  for (let x = 0; x < 224; x++) {
    const centre = (x + 0.5) * scale, half = Math.max(scale, 1) / 2;
    from.push(Math.max(0, Math.floor(centre - half + 0.5))); to.push(Math.min(side, Math.floor(centre + half + 0.5)));
  }
  const rows = new Float32Array(side * 224 * 3), out = new Uint8Array(224 * 224 * 3);
  for (let y = 0; y < side; y++) for (let x = 0; x < 224; x++) for (let k = 0; k < 3; k++) {
    let s = 0;
    for (let i = from[x]; i < to[x]; i++) s += data[(y * side + i) * 4 + k];
    rows[(y * 224 + x) * 3 + k] = Math.round(s / (to[x] - from[x]));
  }
  for (let y = 0; y < 224; y++) for (let x = 0; x < 224; x++) for (let k = 0; k < 3; k++) {
    let s = 0;
    for (let i = from[y]; i < to[y]; i++) s += rows[(i * 224 + x) * 3 + k];
    out[(y * 224 + x) * 3 + k] = Math.round(s / (to[y] - from[y]));
  }
  return { pixels: out, width: w, height: h };
}

// Stretch the small Grad-CAM map (7 x 7 or 14 x 14) over the photo, without the black border
function fitHeat(heat, n, width, height) {
  const side = Math.max(width, height), N = 160, out = new Float32Array(N * N);
  const curve = x => { x = Math.abs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0; };
  const at = (y, x) => heat[Math.min(n - 1, Math.max(0, y)) * n + Math.min(n - 1, Math.max(0, x))];
  let max = 0;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const gx = ((side - width) / 2 + (x + 0.5) / N * width) / side * n - 0.5, gy = ((side - height) / 2 + (y + 0.5) / N * height) / side * n - 0.5;
    const x0 = Math.floor(gx), y0 = Math.floor(gy);
    let s = 0;
    for (let j = -1; j < 3; j++) for (let i = -1; i < 3; i++) s += at(y0 + j, x0 + i) * curve(gx - x0 - i) * curve(gy - y0 - j);
    out[y * N + x] = Math.max(0, s); max = Math.max(max, s);
  }
  return max > 0 ? out.map(v => v / max) : out;
}

// ---------- Pieces of the page ----------
function card(i, extra = "") {
  const r = art[i], info = [r.culture, r.date].filter(Boolean).map(esc).join(" · ");
  const badge = r.gallery ? `<span class="badge">${t.gallery} ${esc(r.gallery)}</span>` : "";
  return `<a class="art" href="${metLink(r.id)}" target="_blank" rel="noopener"><img src="${r.thumb}" loading="lazy" alt="${esc(r.title)}">
    <div class="overlay" dir="ltr"><div class="dept">${icon(r.dept)} ${dept(r.dept)}</div><div class="title">${esc(r.title)}</div><div class="info">${info}</div>${badge}${extra}</div></a>`;
}
const wall = (list, extras) => `<div class="wall">${list.map((i, k) => card(i, extras ? extras[k] : "")).join("")}</div>`;

function showHero() {
  $("hero").innerHTML = `<div class="hero" dir="${dir()}"><div class="mosaic">${D.hero.map(i => `<img src="${art[i].thumb}" alt="">`).join("")}</div>
    <div class="hero-text"><div class="eyebrow">THE MET · MET LENS</div><h1>Met Lens</h1><p class="tagline">${t.tagline}</p><p class="sub">${t.sub}</p>
    <div class="stats"><div><b>5,000</b><span>${t.s1}</span></div><div><b>5</b><span>${t.s2}</span></div><div><b>92.2%</b><span>${t.s3}</span></div><div><b>SigLIP 2</b><span>${t.s4}</span></div></div></div></div>`;
}

// ---------- Tab 1: identify ----------
function choosePhoto(source, isFile) {
  if (isFile) $("url").value = "";
  return new Promise((resolve, reject) => {
    const image = new Image();
    if (!isFile) image.crossOrigin = "anonymous";
    image.onload = () => { photo = image; $("preview").src = image.src; $("preview").hidden = false; $("drop-text").hidden = true; resolve(); };
    image.onerror = reject;
    image.src = isFile ? URL.createObjectURL(source) : source;
  });
}

async function identify() {
  const link = $("url").value.trim();
  if (link) {
    // The museum photos open from the "images2" address
    try { await choosePhoto(link.replace("//images.metmuseum.org/", "//images2.metmuseum.org/"), false); }
    catch (e) { $("guide").innerHTML = note(t.bad_link); return; }
  }
  if (!photo) { $("guide").innerHTML = note(t.need_photo); return; }
  const id = ++job;
  looks = {}; answer = null;
  $("cam").innerHTML = $("similar").innerHTML = $("thanks").textContent = "";
  $("feedback").hidden = true; $("go").disabled = true;
  $("guide").innerHTML = note(ready["SigLIP 2"] ? (lang === "ar" ? "🔎 أنظر إلى الصورة..." : "🔎 Looking at your photo...")
    : (lang === "ar" ? "⏳ أول زيارة: ننتظر تحميل النموذج، ثم تظهر الإجابة هنا." : "⏳ First visit: the model is still loading. The answer will appear here."));
  const { pixels, width, height } = toPixels(photo);
  const look = async name => { const r = await run(name, pixels, id); if (id === job) { looks[name] = { probs: r.probs, heat: fitHeat(r.heat, r.size, width, height) }; showCam(); } return r; };
  try {
    const first = await look("SigLIP 2");
    if (id !== job) return;
    answer = explainPhoto(first);
    showAnswer();
    $("go").disabled = false;
    if (window.innerWidth < 800) $("guide").scrollIntoView({ behavior: "smooth" });
    for (const name of MODELS.slice(1)) await look(name).catch(e => console.error(e));
  } catch (e) {
    if (id === job) $("guide").innerHTML = note(lang === "ar" ? "حدث خطأ. حدّث الصفحة وجرّب مرة ثانية." : "Something went wrong. Please refresh the page and try again.");
  }
  $("go").disabled = false;
}

function explainPhoto(result) {
  const v = unit(result.features), probs = result.probs;
  const rank = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a]), best = rank[0];
  // What SigLIP 2 noticed
  const start = D.clues.slice(0, best).reduce((s, c) => s + c.length, 0);
  const clues = D.clues[best].map((c, i) => [c, dot(clueFeatures[start + i], v)]).sort((a, b) => b[1] - a[1]).slice(0, 4).map(c => c[0]);
  // The 8 nearest artworks
  const near = features.map((f, i) => [i, dot(f, v)]).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const vote = key => { const s = {}; for (const [i, w] of near) if (art[i][key]) s[art[i][key]] = (s[art[i][key]] || 0) + w; return Object.keys(s).sort((a, b) => s[b] - s[a])[0] || null; };
  return { probs, best, second: rank[1], clues, near, culture: vote("culture"), period: vote("period"), material: vote("material"), gallery: near.map(n => art[n[0]].gallery).find(Boolean) };
}

function showAnswer() {
  const a = answer, top = a.probs[a.best], name = dept(a.best), ar = lang === "ar" ? 1 : 0;
  let verdict;
  if (top < 0.5) verdict = `<div class="alert warn">🤔 ${fill(t.unsure, { d: name, p: pct(top) })}</div>`;
  else if (top - a.probs[a.second] < 0.25) {
    const pair = [D.classes[a.best], D.classes[a.second]].sort().join(), tip = D.tips.find(x => x[0].join() === pair);
    verdict = `<div class="alert warn">⚖️ ${fill(t.torn, { a: name, b: dept(a.second) })}<div class="tip"><b>${t.expert}</b> ${esc(tip ? tip[1 + ar] : D.default_tip[ar])}</div></div>`;
  } else verdict = `<div class="alert ok">✅ ${fill(t.sure, { d: name, p: pct(top) })}</div>`;
  if (a.near[0][1] > 0.93) verdict += `<div class="alert ok">🎯 ${t.found} <a href="${metLink(art[a.near[0][0]].id)}" target="_blank" rel="noopener">${esc(art[a.near[0][0]].title)}</a></div>`;

  // The guide's story: only facts that are recorded for the similar artworks
  const clues = a.clues.map(c => c[ar]);
  const known = [["story_c", a.culture], ["story_p", a.period], ["story_m", a.material]].filter(k => k[1]).map(k => fill(t[k[0]], { x: k[1] }));
  const joined = known.slice(0, -1).join(ar ? "، " : ", ") + (known.length > 1 ? t.story_and : "") + (known[known.length - 1] || "");
  const story = fill(t.story_text, { d: name, s: known.length ? `${t.story_similar} ${joined}.` : "", k1: clues[0], k2: clues[1], w: a.gallery ? fill(t.story_where, { g: a.gallery }) : t.story_storage });
  const fact = (label, value) => `<div><span>${label}</span><b dir="auto">${esc(value || t.unknown)}</b></div>`;
  $("guide").innerHTML = `<div class="guide" dir="${dir()}"><div class="eyebrow">${icon(a.best)} MET LENS</div><h2>${name}</h2>${verdict}
    <div class="story"><div class="story-head"><span>${t.story}</span><button class="listen" id="listen">${t.listen}</button></div><p>${esc(story)}</p></div>
    <div class="label">${t.noticed}</div><div>${clues.map(c => `<span class="chip">${esc(c)}</span>`).join("")}</div>
    <div class="label">${t.facts}</div><div class="facts">${fact(t.culture, a.culture)}${fact(t.period, a.period)}${fact(t.material, a.material)}${fact(t.where, a.gallery ? `${t.gallery} ${a.gallery}` : t.storage)}</div></div>`;
  $("listen").onclick = () => { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(story); u.lang = ar ? "ar-SA" : "en-US"; u.rate = 0.95; speechSynthesis.speak(u); };
  $("similar").innerHTML = `<div class="label" dir="${dir()}">${t.similar}</div>` + wall(a.near.map(n => n[0]), a.near.map(n => `<span class="badge">${fill(t.similar_pct, { p: pct(n[1]) })}</span>`));
  $("feedback").hidden = false;
}

// The Grad-CAM map in 5 layers, the strongest areas come first
function camLayers(heat) {
  const limits = [1.01, 0.8, 0.6, 0.4, 0.2, 0], N = 160;
  let html = "", top = 0;
  for (let k = 0; k < 5; k++) {
    const canvas = document.createElement("canvas"); canvas.width = canvas.height = N;
    const c = canvas.getContext("2d"), image = c.createImageData(N, N);
    heat.forEach((h, i) => {
      if (h > heat[top]) top = i;
      if (h < limits[k] && h >= limits[k + 1]) [3, 2, 1, 0].forEach((v, j) => { image.data[i * 4 + j] = j < 3 ? 255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * h - v))) : 60 + 150 * h; });
    });
    c.putImageData(image, 0, 0);
    html += `<img class="cam-layer" alt="" style="animation-delay:${(2 + k * 0.45).toFixed(2)}s" src="${canvas.toDataURL()}">`;
  }
  return html + (heat[top] > 0 ? `<span class="cam-ring" style="left:${(top % N) / 1.6}%;top:${Math.floor(top / N) / 1.6}%"></span>` : "");
}

function modelCard(name) {
  const main = name === "SigLIP 2", l = looks[name];
  const head = `<div class="mhead"><b dir="ltr">${name}</b><span>${t.cam_test} ${(ACCURACY[name] * 100).toFixed(1)}%</span></div><div class="mrole">${main ? t.cam_main : t.cam_other}</div>`;
  if (!l) return `<div class="mcard" data-model="${name}">${head}<div class="mwait">⏳</div></div>`;
  const rank = l.probs.map((p, i) => i).sort((a, b) => l.probs[b] - l.probs[a]);
  const bars = rank.map(i => `<div class="xrow"><span>${icon(i)} ${dept(i)}</span><b>${pct(l.probs[i])}</b><div class="bar"><i style="width:${pct(l.probs[i])}"></i></div></div>`).join("");
  return `<div class="mcard${main ? " chosen" : ""}" data-model="${name}">${head}<div class="cam-play wait"><div class="cam-photo" dir="ltr"><img class="cam-base" alt="" src="${photo.src}">
    <div class="cam-map">${camLayers(l.heat)}</div><div class="cam-scan"></div></div><div class="cam-answer">${icon(rank[0])} ${dept(rank[0])} · ${pct(l.probs[rank[0]])}</div></div><div class="mbars">${bars}</div></div>`;
}

const seen = new IntersectionObserver(items => items.forEach(i => { if (i.isIntersecting) { i.target.classList.remove("wait"); seen.unobserve(i.target); } }), { threshold: 0.3 });
function showCam(all = false) {
  const names = MODELS.filter(m => looks[m]);
  if (!names.length) { $("cam").innerHTML = ""; return; }
  if (all || !document.querySelector("#cam .mgrid")) {
    $("cam").innerHTML = `<div class="cam" dir="${dir()}"><div class="cam-head"><h3>${t.cam_title}</h3><button class="listen" id="again">${t.cam_again}</button></div>
      <div class="mgrid">${MODELS.map(modelCard).join("")}</div>
      <div class="cam-slider"><span>${t.cam_photo}</span><input type="range" min="0" max="100" value="100" aria-label="${t.cam_title}" id="slider"><span>${t.cam_map}</span></div><p class="xnote">${t.cam_note}</p></div>`;
    $("again").onclick = () => showCam(true);
    $("slider").oninput = e => e.target.closest(".cam").style.setProperty("--map", e.target.value / 100);
  } else {                               // a new model finished: change only its card
    const name = names[names.length - 1];
    document.querySelector(`#cam [data-model="${name}"]`).outerHTML = modelCard(name);
  }
  document.querySelectorAll(".cam-play.wait").forEach(c => seen.observe(c));
}

async function camera() {
  if (!stream) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      $("video").srcObject = stream; $("video").hidden = false; $("preview").hidden = $("drop-text").hidden = true; $("video").play();
    } catch (e) { stream = null; $("guide").innerHTML = note(lang === "ar" ? "لا يمكن فتح الكاميرا. ارفع صورة بدلًا منها." : "The camera could not open. Please upload a photo."); }
    showCameraButton(); return;
  }
  const c = document.createElement("canvas"), v = $("video");
  c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
  stopCamera();
  c.toBlob(async blob => { await choosePhoto(blob, true); identify(); }, "image/jpeg", 0.95);
}
function stopCamera() { if (stream) stream.getTracks().forEach(x => x.stop()); stream = null; $("video").hidden = true; showCameraButton(); }
function showCameraButton() { $("camera").textContent = stream ? (lang === "ar" ? "📸 التقط الصورة" : "📸 Take the photo") : (lang === "ar" ? "🎥 افتح الكاميرا" : "🎥 Open the camera"); }

// ---------- Tab 2: search ----------
const cleanArabic = s => s.replace(/[أإآ]/g, "ا").replace(/ة/g, "ه").replace(/ى/g, "ي").replace(/[\u064B-\u0652]/g, "");
function toEnglish(word) {               // Arabic word -> English word from our list
  const w = cleanArabic(word);
  for (const form of [w, w.replace(/^(وال|بال|ال|لل)/, ""), w.replace(/^(ال)?/, "").replace(/ه$/, ""), w.replace(/^ال/, "").replace(/(ات|ين|ون)$/, "")]) if (D.ar_words[form]) return D.ar_words[form];
  return w;
}
function search() {
  const text = $("query").value.trim().toLowerCase(), place = $("search-dept").value;
  if (!text) { $("search-result").innerHTML = note(t.search_hint); return; }
  const list = text.split(/[\s,.·،]+/).filter(Boolean).map(toEnglish), phrase = list.join(" ");
  const find = w => { for (const f of [w, w.replace(/es$/, ""), w.replace(/s$/, ""), w + "s"]) { const i = D.vocab.indexOf(f); if (i >= 0) return i; } return -1; };
  let known = [phrase].map(find).filter(i => i >= 0);
  if (!known.length) known = list.map(find).filter(i => i >= 0);
  const v = new Float32Array(SIZE);
  known.forEach(i => words[i].forEach((x, k) => { v[k] += x; }));
  const target = unit(v), long = list.filter(w => w.length > 2);
  const scores = art.map((r, i) => {
    const hits = long.filter(w => r.words.includes(w.replace(/s$/, ""))).length / (long.length || 1);   // the word is written in the museum data
    return [i, (known.length ? dot(features[i], target) : 0) + 0.05 * hits, hits];
  }).filter(s => (place === "All" || art[s[0]].dept === +place) && (known.length || s[2] > 0));
  scores.sort((a, b) => b[1] - a[1]);
  $("search-result").innerHTML = scores.length ? wall(scores.slice(0, 16).map(s => s[0]))
    : note(lang === "ar" ? "لا أعرف هذه الكلمة. جرّب كلمة أبسط مثل: سيف، فستان أحمر، تمثال رخامي." : "I do not know this word. Try a simple one, such as: sword, red dress, marble statue.");
}

// ---------- Tab 3: explore ----------
function showSpotlight() {
  const best = art.map((r, i) => i).filter(i => art[i].highlight), now = new Date();
  const day = Math.floor((now - now.getTimezoneOffset() * 60000) / 86400000), r = art[best[(day * 37) % best.length]];
  $("spotlight").innerHTML = `<div class="spotlight" dir="${dir()}"><img src="${r.thumb}" alt="${esc(r.title)}"><div class="spot-text"><div class="eyebrow">★ ${t.today} · ${now.toLocaleDateString("en-GB")}</div>
    <h2 dir="ltr">${esc(r.title)}</h2><div class="spot-dept">${icon(r.dept)} ${dept(r.dept)}</div><p dir="ltr">${[r.culture, r.date, r.material].filter(Boolean).map(esc).join(" · ")}</p>
    ${r.gallery ? `<span class="badge dark">${t.gallery} ${esc(r.gallery)}</span>` : ""} <a class="met-btn" href="${metLink(r.id)}" target="_blank" rel="noopener">${t.open_met}</a></div></div>`;
}
function showRooms() {
  $("rooms").innerHTML = `<button class="room" id="room-all" data-room="All">${t.all_room}</button>` + D.classes.map((d, i) => `<button class="room" data-room="${i}" style="background-image:url('${art[D.covers[i]].thumb}') !important">${icon(i)} ${dept(i)}</button>`).join("");
  document.querySelectorAll("#rooms button").forEach(b => {
    if (b.dataset.room !== "All") b.style.setProperty("background-image", `url("${art[D.covers[+b.dataset.room]].thumb}")`, "important");
    b.onclick = () => { room = b.dataset.room; explore(); };
  });
}
function explore() {
  const culture = $("culture").value, view = $("on-view").checked;
  const list = order.filter(i => (room === "All" || art[i].dept === +room) && (culture === "All" || art[i].culture === culture) && (!view || art[i].gallery));
  $("explore-result").innerHTML = list.length ? `<div class="label" dir="${dir()}">${fill(t.showing, { n: list.length.toLocaleString("en") }).replace("40", Math.min(40, list.length))}</div>` + wall(list.slice(0, 40)) : note(t.none);
}

// ---------- Tab 4: the game ----------
function makeRound() {
  const test = art.map((r, i) => i).filter(i => art[i].test), d = Math.floor(Math.random() * 5);
  const three = shuffle(test.filter(i => art[i].dept === d)).slice(0, 3), centre = new Float32Array(SIZE);
  three.forEach(i => features[i].forEach((x, k) => { centre[k] += x / 3; }));
  const near = test.filter(i => art[i].dept !== d).map(i => [i, dot(features[i], centre)]).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const intruder = pick(near)[0], items = shuffle([...three, intruder]);
  return { items, intruder: items.indexOf(intruder) };
}
function aiPick(items) {                 // the AI picks the piece with a different department
  const guess = items.map(i => art[i].ai), count = g => guess.filter(x => x === g).length;
  const major = [...guess].sort((a, b) => count(b) - count(a))[0], different = [0, 1, 2, 3].filter(k => guess[k] !== major);
  if (different.length === 1) return different[0];
  const sums = items.map(i => items.reduce((s, j) => s + dot(features[i], features[j]), 0));
  return sums.indexOf(Math.min(...sums));
}
function newGame() { game = { round: 1, you: 0, ai: 0, streak: 0, chosen: null, ...makeRound() }; showGame(); }
function choose(k) {
  if (game.chosen !== null) return;
  game.chosen = k; game.aiRight = aiPick(game.items) === game.intruder;
  const right = k === game.intruder;
  game.you += right; game.ai += game.aiRight; game.streak = right ? game.streak + 1 : 0;
  showGame();
}
function showGame() {
  const g = game, over = g.round > 10, done = g.chosen !== null;
  const stat = (v, l) => `<div><b>${v}</b><span>${l}</span></div>`;
  let text = "";
  if (over) {
    const result = g.you > g.ai ? t.g_win : g.you < g.ai ? t.g_lose : t.g_tie;
    text = `<div class="gend"><h2>${t.g_end} ${result}</h2><p>${fill(t.g_vs, { u: g.you, a: g.ai })}</p></div>`;
  } else {
    let message = `👆 ${t.find}`;
    if (done) message = fill(g.chosen === g.intruder ? t.g_right : t.g_wrong, { d: dept(art[g.items[g.intruder]].dept), o: dept(art[g.items[(g.intruder + 1) % 4]].dept) }) + "<br>" + fill(t.g_ai, { m: g.aiRight ? t.g_ai_ok : t.g_ai_bad });
    text = `<div class="eyebrow">${fill(t.round_n, { k: g.round })}</div><div class="gmsg">${message}</div>`;
  }
  $("game").innerHTML = `<div class="game" dir="${dir()}"><div class="ghead"><div><h2 class="gtitle">${t.game_title}</h2><p>${t.game_rules}</p></div><div class="gstats">${stat(g.you, t.you)}${stat(g.ai, t.ai_name)}${stat("🔥 " + g.streak, t.streak)}</div></div>${text}</div>`;
  $("odd-gallery").innerHTML = over || done ? "" : `<div class="grid-container">${g.items.map((i, k) => `<button class="thumbnail-item" data-k="${k}" aria-label="${k + 1}"><img src="${art[i].thumb}" alt=""></button>`).join("")}</div>`;
  document.querySelectorAll("#odd-gallery button").forEach(b => { b.onclick = () => choose(+b.dataset.k); });
  $("reveal").innerHTML = !over && done ? `<div class="reveal" dir="${dir()}">${g.items.map((i, k) => {
    const r = art[i], cls = k === g.intruder ? " intruder" : k === g.chosen ? " wrong" : "";
    return `<a class="rcard${cls}" href="${metLink(r.id)}" target="_blank" rel="noopener"><img src="${r.thumb}" alt="">${k === g.intruder ? `<span class="rbadge">${t.intruder}</span>` : ""}<div><b>${icon(r.dept)} ${dept(r.dept)}</b><span dir="ltr">${esc(r.title)}</span></div></a>`;
  }).join("")}</div>` : "";
  $("next").hidden = over || !done;
}

// ---------- Tabs and language ----------
function openTab(name) {
  document.querySelectorAll("#tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === name));
  document.querySelectorAll("section").forEach(s => { s.hidden = s.id !== "tab-" + name; });
  if (name !== "identify" && stream) stopCamera();
}
function options(select, list) { const old = select.value; select.innerHTML = list.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join(""); if (old) select.value = old; }

function setLanguage(l) {
  lang = l; t = D.T[l];
  document.documentElement.lang = l; $("page").dir = dir();
  document.querySelectorAll("#langs button").forEach(b => b.classList.toggle("on", b.dataset.lang === l));
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = t[e.dataset.t]; });
  $("query").placeholder = t.query_ph;
  options($("search-dept"), [["All", t.all_depts], ...D.classes.map((d, i) => [i, `${icon(i)} ${dept(i)}`])]);
  options($("culture"), [["All", t.all_cultures], ...D.cultures.map(c => [c, c])]);
  $("thanks").textContent = "";
  showHero(); showSpotlight(); showRooms(); explore(); showGame(); showCameraButton(); showProgress();
  $("tab-about").innerHTML = about[l];
  if (answer) { showAnswer(); showCam(true); } else $("guide").innerHTML = note(t.start);
  if ($("query").value.trim()) search(); else $("search-result").innerHTML = note(t.search_hint);
}

// ---------- Start ----------
async function start() {
  const get = async (f, kind) => { const r = await fetch(f); if (!r.ok) throw new Error(f); return r[kind](); };
  let f, w, c;
  [D, modelInfo, f, w, c, about.en, about.ar] = await Promise.all([get("data/data.json", "json"), get("models/models.json", "json"), get("data/features.bin", "arrayBuffer"),
    get("data/words.bin", "arrayBuffer"), get("data/clues.bin", "arrayBuffer"), get("data/about_en.html", "text"), get("data/about_ar.html", "text")]);
  features = readVectors(f); words = readVectors(w); clueFeatures = readVectors(c);
  art = D.rows.map(r => ({ id: r[0], dept: r[1], title: r[2], culture: r[3], period: r[4], material: r[5], date: r[6], gallery: r[7], highlight: r[8], thumb: D.base + r[9], test: r[10], ai: r[11], words: [r[2], r[12], r[13], r[3]].join(" ").toLowerCase() }));
  order = shuffle(art.map((r, i) => i));
  game = { round: 1, you: 0, ai: 0, streak: 0, chosen: null, ...makeRound() };

  $("go").onclick = identify;
  $("url").onkeydown = e => { if (e.key === "Enter") identify(); };
  $("file").onchange = async e => { if (e.target.files[0]) { try { stopCamera(); await choosePhoto(e.target.files[0], true); identify(); } catch (x) { $("guide").innerHTML = note(t.need_photo); } e.target.value = ""; } };
  ["dragover", "dragleave", "drop"].forEach(n => $("drop").addEventListener(n, e => { e.preventDefault(); $("drop").classList.toggle("over", n === "dragover"); if (n === "drop" && e.dataTransfer.files[0]) choosePhoto(e.dataTransfer.files[0], true).then(identify); }));
  document.addEventListener("paste", e => { const file = [...(e.clipboardData?.files || [])].find(x => x.type.startsWith("image/")); if (file) choosePhoto(file, true).then(identify); });
  $("camera").onclick = camera;
  $("yes").onclick = $("no").onclick = () => { $("thanks").textContent = t.thanks; };
  $("search-form").onsubmit = e => { e.preventDefault(); search(); };
  $("culture").onchange = $("on-view").onchange = explore;
  $("shuffle").onclick = () => { order = shuffle(order); explore(); };
  $("new-game").onclick = newGame;
  $("next").onclick = () => { game.round++; game.chosen = null; if (game.round <= 10) Object.assign(game, makeRound()); showGame(); };
  document.querySelectorAll("#tabs button").forEach(b => { b.onclick = () => openTab(b.dataset.tab); });
  document.querySelectorAll("#langs button").forEach(b => { b.onclick = () => setLanguage(b.dataset.lang); });
  openTab("identify"); setLanguage("en");
  MODELS.forEach(name => worker.postMessage({ type: "load", name, info: modelInfo[name], heads: D.heads }));
}
start().catch(e => { console.error(e); document.getElementById("hero").textContent = "The page could not load. Please refresh."; });
