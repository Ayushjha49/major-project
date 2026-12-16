// Pipeline viewer (demo only). Reads /outputs/index.json and /outputs/<clip>/stages.json, nothing else.
// All text from the JSON is inserted with textContent (file names come from the samples folder).
"use strict";

const state = { index: null, clip: null, doc: null, stage: 0, timer: null, anim: null };
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const SERIES_COLOURS = ["#1f6feb", "#d1495b", "#2a9d8f", "#9a6dd7"];

function el(tag, attrs = {}, kids = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v;
    else if (k === "cls") e.className = v;
    else e.setAttribute(k, v);
  }
  for (const k of [].concat(kids)) if (k) e.appendChild(typeof k === "string" ? document.createTextNode(k) : k);
  return e;
}
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

// ------------------------------------------------------------------------------------------ blocks
function blockImages(b) {
  const box = el("div", { cls: "block" });
  if (b.title) box.appendChild(el("h3", { text: b.title }));
  const grid = el("div", { cls: `grid ${b.size || "s"}` });
  for (const it of b.items) {
    const src = `/outputs/${encodeURIComponent(state.clip)}/${it.src}`;
    grid.appendChild(el("figure", { cls: it.highlight ? "hl" : "" },
      [el("img", { src, alt: it.caption || "", loading: "lazy" }), el("figcaption", { text: it.caption || "" })]));
  }
  box.appendChild(grid);
  return box;
}

function blockFacts(b) {
  const t = el("table", { cls: "facts" });
  for (const [k, v] of b.rows) t.appendChild(el("tr", {}, [el("td", { text: k }), el("td", { text: String(v) })]));
  return el("div", { cls: "block" }, [t]);
}

function blockText(b) {
  return el("div", { cls: `block text ${b.tone || "info"}`, text: b.text });
}

function blockTable(b) {
  const t = el("table");
  t.appendChild(el("tr", {}, b.columns.map((c) => el("th", { text: c }))));
  for (const r of b.rows) t.appendChild(el("tr", {}, r.map((c) => el("td", { text: String(c) }))));
  return el("div", { cls: "block" }, [t]);
}

function lineChart(b) {
  const W = 520, H = 220, L = 52, R = 12, T = 28, B = 38;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": b.title });
  s.appendChild(svg("text", { x: L, y: 16, "font-size": 13, "font-weight": 600 }, b.title));
  const xs = b.series.flatMap((se) => se.x);
  const ys = b.series.flatMap((se) => se.y).concat((b.hlines || []).map((h) => h.y)).filter((v) => v !== null);
  if (!xs.length || !ys.length) {
    s.appendChild(svg("text", { x: L, y: H / 2, "font-size": 13, fill: "#6b6b78" }, "not computable for this clip"));
    return s;
  }
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x1 === x0) x1 = x0 + 1;
  if (y1 === y0) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.08; y0 -= pad; y1 += pad;
  const sx = (x) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
  const sy = (y) => H - B - ((y - y0) / (y1 - y0)) * (H - T - B);
  s.appendChild(svg("line", { x1: L, y1: H - B, x2: W - R, y2: H - B, stroke: "#bbb" }));
  s.appendChild(svg("line", { x1: L, y1: T, x2: L, y2: H - B, stroke: "#bbb" }));
  for (const v of [y0 + pad, (y0 + y1) / 2, y1 - pad]) {
    s.appendChild(svg("text", { x: L - 6, y: sy(v) + 4, "font-size": 11, "text-anchor": "end", fill: "#6b6b78" },
      Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(2)));
  }
  for (const v of [x0, (x0 + x1) / 2, x1]) {
    s.appendChild(svg("text", { x: sx(v), y: H - B + 15, "font-size": 11, "text-anchor": "middle", fill: "#6b6b78" },
      v.toFixed(1)));
  }
  s.appendChild(svg("text", { x: (L + W - R) / 2, y: H - 6, "font-size": 11, "text-anchor": "middle", fill: "#6b6b78" }, b.xlabel || ""));
  s.appendChild(svg("text", { x: 12, y: (T + H - B) / 2, "font-size": 11, "text-anchor": "middle", fill: "#6b6b78",
    transform: `rotate(-90 12 ${(T + H - B) / 2})` }, b.ylabel || ""));
  for (const h of b.hlines || []) {
    s.appendChild(svg("line", { x1: L, x2: W - R, y1: sy(h.y), y2: sy(h.y), stroke: "#d29922", "stroke-dasharray": "5 4" }));
    s.appendChild(svg("text", { x: W - R, y: sy(h.y) - 4, "font-size": 11, "text-anchor": "end", fill: "#9a6b00" }, h.label));
  }
  b.series.forEach((se, k) => {
    let d = "", pen = false;
    se.x.forEach((x, i) => {
      const y = se.y[i];
      if (y === null || y === undefined) { pen = false; return; }
      d += `${pen ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
      pen = true;
    });
    s.appendChild(svg("path", { d, fill: "none", stroke: SERIES_COLOURS[k % 4], "stroke-width": 2 }));
    if (b.series.length > 1) {
      s.appendChild(svg("text", { x: L + 8 + k * 140, y: T + 4, "font-size": 11, fill: SERIES_COLOURS[k % 4] }, se.name));
    }
  });
  return s;
}

function blockTimeline(b) {
  const W = 1000, H = 92, L = 10, R = 10, Y = 34, BH = 22;
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": b.title });
  const sx = (t) => L + (t / Math.max(b.duration_s, 1e-6)) * (W - L - R);
  s.appendChild(svg("rect", { x: L, y: Y, width: W - L - R, height: BH, fill: "#ececf2", rx: 4 }));
  const fills = { pre: "var(--pre)", clip: "var(--clip)", open: "var(--open)" };
  for (const band of b.bands) {
    s.appendChild(svg("rect", { x: sx(band.start), y: Y, width: Math.max(1, sx(band.end) - sx(band.start)), height: BH,
      fill: fills[band.kind] || "#888", rx: 3, opacity: 0.9 }, undefined)).appendChild(svg("title", {}, band.label));
  }
  const seen = new Set();
  for (const band of b.bands) {
    if (seen.has(band.label)) continue;
    seen.add(band.label);
    const w = sx(band.end) - sx(band.start);
    if (w > 90) s.appendChild(svg("text", { x: sx(band.start) + 6, y: Y + 15, "font-size": 12, fill: "#fff" }, band.label));
  }
  b.markers.forEach((m, k) => {
    const x = sx(m.t);
    s.appendChild(svg("line", { x1: x, x2: x, y1: Y - 8, y2: Y + BH + 6, stroke: m.kind === "entry" ? "#ff00ff" : "#1d1d24", "stroke-width": 2 }));
    s.appendChild(svg("text", { x, y: m.kind === "sample" ? Y + BH + 20 : Y - 12, "font-size": 12, "text-anchor": "middle",
      fill: m.kind === "entry" ? "#a000a0" : "#1d1d24" }, m.label));
  });
  s.appendChild(svg("text", { x: L, y: H - 2, "font-size": 11, fill: "#6b6b78" }, "0 s"));
  s.appendChild(svg("text", { x: W - R, y: H - 2, "font-size": 11, fill: "#6b6b78", "text-anchor": "end" }, `${b.duration_s.toFixed(1)} s`));
  const box = el("div", { cls: "block" }, [el("h3", { text: b.title })]);
  box.appendChild(s);
  return box;
}

function blockSkeleton(b) {
  const W = 300, H = 360;
  const c = el("canvas", { width: W, height: H, style: "background:#111;border-radius:8px" });
  const ctx = c.getContext("2d");
  let k = 0;
  const draw = () => {
    const fr = b.frames[k % b.frames.length];
    ctx.fillStyle = "#111"; ctx.fillRect(0, 0, W, H);
    const S = 70, cx = W / 2, cy = H * 0.55;  // 1 torso length = 70 px; hips at the centre cross
    ctx.strokeStyle = "#444"; ctx.beginPath(); ctx.moveTo(cx - 12, cy); ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12); ctx.lineTo(cx, cy + 12); ctx.stroke();
    ctx.strokeStyle = "#00e676"; ctx.lineWidth = 3;
    for (const [a, z] of b.edges) {
      if (!fr[a][2] || !fr[z][2]) continue;
      ctx.beginPath(); ctx.moveTo(cx + fr[a][0] * S, cy + fr[a][1] * S); ctx.lineTo(cx + fr[z][0] * S, cy + fr[z][1] * S); ctx.stroke();
    }
    ctx.fillStyle = "#fff";
    for (const p of fr) if (p[2]) { ctx.beginPath(); ctx.arc(cx + p[0] * S, cy + p[1] * S, 3, 0, 7); ctx.fill(); }
    ctx.fillStyle = "#aaa"; ctx.font = "12px sans-serif";
    ctx.fillText(`frame ${(k % b.frames.length) + 1}/${b.frames.length}`, 8, 18);
    ctx.fillText("+ = hip centre, 70 px = 1 torso length", 8, H - 10);
    k += 1;
  };
  draw();
  state.anim = setInterval(draw, 1000 / Math.max(1, b.fps || 15));
  return el("div", { cls: "block skelwrap" }, [c, el("div", {}, [el("h3", { text: "Normalised skeleton (animated)" }),
    el("p", { cls: "muted", text: b.note })])]);
}

function blockTiles(b) {
  const g = el("div", { cls: "tiles" });
  for (const t of b.items) {
    g.appendChild(el("div", { cls: "tile" }, [el("div", { cls: "muted", text: t.label }), el("div", { cls: "v", text: t.value }),
      el("div", { cls: "u", text: t.unit || "" }), el("div", { cls: "h", text: t.help || "" })]));
  }
  return el("div", { cls: "block" }, [g]);
}

function blockTensors(b) {
  const box = el("div", { cls: "block" }, [el("h3", { text: "Final model inputs" })]);
  for (const t of b.items) {
    box.appendChild(el("div", { cls: "tensor" }, [el("div", { text: t.name }),
      el("div", { cls: "shape", text: `(${t.shape.join(", ")})  ${t.dtype}` }),
      el("div", { cls: "meta", text: t.layout }), el("div", { cls: "meta", text: t.detail })]));
  }
  return box;
}

function blockProbs(b) {
  const colours = { GREEN: "var(--green)", YELLOW: "var(--yellow)", RED: "var(--red)" };
  const box = el("div", { cls: "block probs" }, [el("h3", { text: "Demo model output for this clip (calibrated probabilities)" })]);
  b.classes.forEach((c, i) => {
    const bar = el("div", { cls: "bar" }, [el("div", { cls: "fill", style: `width:${(100 * b.values[i]).toFixed(1)}%;background:${colours[c]}` })]);
    if (c === "RED") bar.appendChild(el("div", { cls: "tau", style: `left:${(100 * b.tau).toFixed(1)}%`, title: `τ = ${b.tau.toFixed(2)}` }));
    box.appendChild(el("div", { cls: "row" }, [el("div", { text: c }), bar, el("div", { text: b.values[i].toFixed(2) })]));
  });
  box.appendChild(el("div", { cls: "muted", text: `dashed line = RED threshold τ = ${b.tau.toFixed(2)}` }));
  box.appendChild(el("div", {}, [el("span", { text: "Suggestion: " }), el("span", { cls: `suggest ${b.suggested}`, text: b.suggested }),
    el("span", { cls: "muted", text: "  (needs nurse confirmation)" })]));
  return box;
}

const RENDER = { images: blockImages, facts: blockFacts, text: blockText, table: blockTable, timeline: blockTimeline,
  skeleton: blockSkeleton, tiles: blockTiles, tensors: blockTensors, probs: blockProbs };

// ------------------------------------------------------------------------------------------ page
function renderStage() {
  if (state.anim) { clearInterval(state.anim); state.anim = null; }
  const main = $("stage");
  main.replaceChildren();
  const doc = state.doc;
  if (!doc) return;
  const st = doc.stages[state.stage];
  main.appendChild(el("h1", {}, [el("span", { cls: "num", text: `${st.id}.` }), st.title]));
  main.appendChild(el("p", { cls: "caption", text: st.caption }));
  let charts = null;
  for (const b of st.blocks) {
    if (b.type === "line") {
      if (!charts) { charts = el("div", { cls: "block charts" }); main.appendChild(charts); }
      charts.appendChild(el("div", {}, [lineChart(b)]));
      continue;
    }
    charts = null;
    const fn = RENDER[b.type];
    if (fn) main.appendChild(fn(b));
  }
  $("counter").textContent = `${state.stage + 1} / ${doc.stages.length}`;
  [...$("steps").children].forEach((btn, i) => btn.classList.toggle("cur", i === state.stage));
}

function renderSteps() {
  const nav = $("steps");
  nav.replaceChildren();
  state.doc.stages.forEach((st, i) => {
    const b = el("button", { text: `${st.id}. ${st.title}` });
    b.onclick = () => { state.stage = i; renderStage(); };
    nav.appendChild(b);
  });
}

function renderBadges() {
  const doc = state.doc, b = $("badges");
  b.replaceChildren();
  b.appendChild(el("span", { cls: `badge ${doc.faces_blurred ? "ok" : "off"}`, text: doc.faces_blurred ? "faces blurred" : "face blur OFF" }));
  b.appendChild(el("span", { cls: "badge", text: `source: ${doc.clip.source}` }));
  b.appendChild(el("span", { cls: "badge", text: `zone: ${doc.zone.kind}` }));
  b.appendChild(el("span", { cls: "muted", text: doc.blur_note }));
}

async function loadClip(id) {
  state.clip = id;
  const entry = state.index.clips.find((c) => c.id === id);
  if (entry && !entry.ok) {
    state.doc = null;
    $("stage").replaceChildren(el("div", { cls: "block text warn", text: `This clip could not be processed: ${entry.error}` }));
    return;
  }
  state.doc = await getJSON(`/outputs/${encodeURIComponent(id)}/stages.json`);
  $("banner").textContent = state.doc.watermark;
  state.stage = Math.min(state.stage, state.doc.stages.length - 1);
  renderSteps(); renderBadges(); renderStage();
}

function go(delta) {
  if (!state.doc) return;
  const n = state.doc.stages.length;
  state.stage = (state.stage + delta + n) % n;
  renderStage();
}

function togglePlay() {
  const btn = $("play");
  if (state.timer) {
    clearInterval(state.timer); state.timer = null;
    btn.textContent = "▶ Play"; btn.classList.remove("on");
  } else {
    const secs = (state.index && state.index.auto_play_seconds) || 8;
    state.timer = setInterval(() => go(1), secs * 1000);
    btn.textContent = "❚❚ Pause"; btn.classList.add("on");
  }
}

function toggleFull() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
  else document.exitFullscreen();
}
document.addEventListener("fullscreenchange", () => document.body.classList.toggle("fs", !!document.fullscreenElement));

async function init() {
  $("prev").onclick = () => go(-1);
  $("next").onclick = () => go(1);
  $("play").onclick = togglePlay;
  $("fs").onclick = toggleFull;
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    if (e.key === "ArrowRight") go(1);
    else if (e.key === "ArrowLeft") go(-1);
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "f" || e.key === "F") toggleFull();
  });
  try {
    state.index = await getJSON("/outputs/index.json");
  } catch (err) {
    $("stage").replaceChildren(el("div", { cls: "block text warn",
      text: "No precomputed outputs yet. Run: uv run python -m pipeline_viewer.precompute" }));
    return;
  }
  $("banner").textContent = state.index.watermark;
  const sel = $("clip");
  for (const c of state.index.clips) sel.appendChild(el("option", { value: c.id, text: c.title + (c.ok ? "" : " (failed)") }));
  sel.onchange = () => { state.stage = 0; loadClip(sel.value); };
  const q = new URLSearchParams(location.search);  // deep links: ?clip=<id>&stage=<1-10>
  const want = state.index.clips.find((c) => c.id === q.get("clip")) || state.index.clips[0];
  state.stage = Math.max(0, (parseInt(q.get("stage") || "1", 10) || 1) - 1);
  if (want) { sel.value = want.id; await loadClip(want.id); }
}
init();
