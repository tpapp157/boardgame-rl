// board.js -- static + dynamic SVG layers from the server, plus a client
// overlay (legal next anchors, click prefix, selection, hover) drawn from
// anchor geometry; hit testing on anchors, not on the DOM.

import { nextAnchors } from "/web/paths.js";

const NS = "http://www.w3.org/2000/svg";
let tip = null;
const tipCache = new Map();

export async function refreshLayers(api, s, set) {
  if (!s.meta || !s.meta.render || !s.snapshot) return;
  const o = s.settings.orientation || undefined;
  const key = [s.sid, s.token, o].join("|");
  const layers = { ...s.layers };
  if (layers.key !== key) {
    layers.static = await api.render({ layer: "static", orientation: o, overlays: "" });
    layers.key = key;
  }
  const heat = !!s.settings.heat;
  const sal = !!s.settings.sal;                   // saliency wins over mass
  const dk = [s.snapshot.version, s.cursor, o, heat, sal].join("|");
  if (!layers.dynamic || layers.dkey !== dk) {
    layers.dynamic = await api.render({
      layer: "dynamic", orientation: o, at_ply: s.cursor === null ? undefined : s.cursor,
      overlays: ["last_move", "recent", heat && "mass", sal && "saliency"].filter(Boolean).join(","),
    });
    layers.dkey = dk;
  }
  set({ layers });
}

function media(out) {
  if (!out) return "";
  if (out.format === "png") return `<img alt="" src="data:image/png;base64,${out.data}">`;
  return out.data;
}

function shape(svg, a, attrs) {
  let el;
  if (a.hit_path || a.path) {
    el = document.createElementNS(NS, "path");
    el.setAttribute("d", a.hit_path || a.path);
  } else {
    el = document.createElementNS(NS, "rect");
    const [x, y, w, h] = a.bbox;
    el.setAttribute("x", x - 2); el.setAttribute("y", y - 2);
    el.setAttribute("width", w + 4); el.setAttribute("height", h + 4);
    el.setAttribute("rx", 4);
  }
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  svg.appendChild(el);
}

function selected(s) {
  const out = new Set(s.prefix);
  if (s.selection) {
    for (const v of (s.snapshot.legal || [])) {
      const sel = v.hints && v.hints.select;
      if (sel && sel.group === s.selection.group && s.selection.members.includes(sel.key)) {
        for (const p of v.anchor_paths || []) out.add(p[0]);
      }
    }
  }
  return out;
}

function selectable(s) {
  const out = new Set();
  for (const v of (s.snapshot.legal || [])) {
    if (v.hints && v.hints.select && !v.hints.select.done) {
      for (const p of v.anchor_paths || []) out.add(p[0]);
    }
  }
  return out;
}

export function renderBoard(el, s, handlers) {
  if (!s.meta || !s.snapshot) { el.innerHTML = ""; return; }
  if (!s.meta.render) {
    el.innerHTML = `<pre class="empty">${(s.text || "").replace(/[&<]/g, (c) => c === "&" ? "&amp;" : "&lt;")}</pre>`;
    return;
  }
  const st = s.layers.static;
  const dy = s.layers.dynamic;
  if (!st || !dy) { el.innerHTML = '<div class="empty">loading board...</div>'; return; }
  if (el._st !== st) {
    el.innerHTML = `<div class="base"></div><div class="layer dyn"></div><div class="layer ov"></div>`;
    el.querySelector(".base").innerHTML = media(st);
    el._st = st;
    el._dy = null;
  }
  if (el._dy !== dy) {
    el.querySelector(".dyn").innerHTML = media(dy);
    el._dy = dy;
  }
  const anchors = dy.anchors || {};
  const live = s.cursor === null && !s.snapshot.curtain;
  const next = live ? nextAnchors(s.snapshot.legal, s.prefix) : new Set();
  const pick = live ? selectable(s) : new Set();
  const sel = selected(s);
  const ov = document.createElementNS(NS, "svg");
  ov.setAttribute("viewBox", `0 0 ${dy.width} ${dy.height}`);
  for (const id of new Set([...next, ...pick])) {
    if (anchors[id]) shape(ov, anchors[id], { fill: "#56b4e9", "fill-opacity": "0.12",
      stroke: "#56b4e9", "stroke-width": "2", "stroke-dasharray": "5 3" });
  }
  for (const id of sel) {
    if (anchors[id]) shape(ov, anchors[id], { fill: "#0072b2", "fill-opacity": "0.22",
      stroke: "#0072b2", "stroke-width": "3" });
  }
  drawQuery(ov, anchors, s.query);
  if (s.hover && anchors[s.hover]) {
    shape(ov, anchors[s.hover], { fill: "none", stroke: "#1a1a1a", "stroke-width": "1.5" });
  }
  const layer = el.querySelector(".ov");
  layer.replaceChildren(ov);
  const qt = el.querySelector(".qtext") || el.appendChild(Object.assign(document.createElement("div"), { className: "qtext" }));
  qt.textContent = s.query && s.query.text ? s.query.text + (s.query.pinned ? "  (pinned; Esc clears)" : "") : "";
  qt.hidden = !qt.textContent;
  el.classList.toggle("clickable", next.size > 0 || pick.size > 0);
  el._anchors = anchors;
  el._prefer = new Set([...next, ...pick]);
  el._size = [dy.width, dy.height];
  if (!el._wired) wire(el, handlers);
}

function at(el, ev) {
  const r = el.getBoundingClientRect();
  const [w, h] = el._size || [1, 1];
  return [(ev.clientX - r.left) * w / r.width, (ev.clientY - r.top) * h / r.height];
}

let ctx2d = null;
function inPath(d, x, y) {
  ctx2d = ctx2d || document.createElement("canvas").getContext("2d");
  try { return ctx2d.isPointInPath(new Path2D(d), x, y); } catch { return false; }
}

export function anchorAt(anchors, prefer, x, y) {
  let best = null;
  let bestKey = null;
  for (const [id, a] of Object.entries(anchors || {})) {
    const [ax, ay, aw, ah] = a.bbox;
    if (x < ax || y < ay || x > ax + aw || y > ay + ah) continue;
    if (a.hit_path && !inPath(a.hit_path, x, y)) continue;
    const key = [prefer.has(id) ? 1 : 0, a.z || 0, -aw * ah];
    if (!bestKey || key[0] > bestKey[0] || (key[0] === bestKey[0] && (key[1] > bestKey[1]
        || (key[1] === bestKey[1] && key[2] > bestKey[2])))) { best = id; bestKey = key; }
  }
  return best;
}

// ---- queries: hover queries after 150 ms on the
// anchor, modifier-click queries on Shift/Alt-click (pinned until Esc).
const QCOL = { good: "#009e73", bad: "#d55e00", neutral: "#999999", accent: "#e69f00",
  legal: "#56b4e9", selected: "#0072b2", hatch: "#555555" };
const SEATC = ["#0072b2", "#d55e00", "#000000", "#f0e442", "#56b4e9", "#009e73", "#cc79a7", "#e69f00"];
const qcolor = (st) => (st.startsWith("seat:") ? SEATC[Number(st.slice(5)) % SEATC.length] : QCOL[st] || "#999999");

function drawQuery(svg, anchors, q) {
  if (!q || !q.overlay) return;
  const o = q.overlay;
  for (const [id, v] of Object.entries(o.heat || {})) {
    if (anchors[id]) shape(svg, anchors[id], { fill: o.scale === "diverging" ? (v >= 0.5 ? "#0072b2" : "#d55e00") : "#08306b",
      "fill-opacity": String(0.35 * (o.scale === "diverging" ? Math.abs(v - 0.5) * 2 : v)) });
  }
  for (const [id, st] of Object.entries(o.highlight || {})) {
    if (anchors[id]) shape(svg, anchors[id], { fill: qcolor(st), "fill-opacity": st === "hatch" ? "0.08" : "0.22",
      stroke: qcolor(st), "stroke-width": "2", "stroke-dasharray": st === "hatch" ? "3 3" : "none" });
  }
  for (const [id, text] of Object.entries(o.badges || {})) {
    const a = anchors[id];
    if (!a) continue;
    const t = document.createElementNS(NS, "text");
    const [cx, cy] = a.center || [a.bbox[0] + a.bbox[2] / 2, a.bbox[1] + a.bbox[3] / 2];
    Object.entries({ x: cx, y: cy + 5, "text-anchor": "middle", "font-size": "14", "font-weight": "bold",
      fill: "#1a1a1a", stroke: "#ffffff", "stroke-width": "3", "paint-order": "stroke" })
      .forEach(([k, v]) => t.setAttribute(k, v));
    t.textContent = text;
    svg.appendChild(t);
  }
}

export function queryFor(meta, anchor, on) {
  return ((meta && meta.queries) || []).find((q) => q.on === on && anchor && anchor.startsWith(q.anchor_prefix));
}

export async function runQuery(api, get, set, anchor, on, mods = {}) {
  const s = get();
  const q = queryFor(s.meta, anchor, on);
  if (!q) { if (on === "hover" && s.query && !s.query.pinned) set({ query: null }); return; }
  const ctx = { selection: s.selection, piece: s.prefix[0] || null, modifiers: mods };
  try {
    const r = await api.query({ name: q.name, anchor, ctx: JSON.stringify(ctx),
      at_ply: s.cursor === null ? undefined : s.cursor });
    const cur = get();
    if (on === "hover" && (cur.hover !== anchor || (cur.query && cur.query.pinned))) return;
    set({ query: { ...r, pinned: on !== "hover" } });
  } catch { /* a failed preview is not an error for the player */ }
}

function wire(el, handlers) {
  el._wired = true;
  let timer = null;
  el.addEventListener("click", (ev) => {
    const [x, y] = at(el, ev);
    const id = anchorAt(el._anchors, el._prefer, x, y);
    const mods = { shift: ev.shiftKey, alt: ev.altKey, ctrl: ev.ctrlKey };
    if (id && (ev.shiftKey || ev.altKey) && handlers.onQuery) { handlers.onQuery(id, "modifier-click", mods); return; }
    if (id) handlers.onAnchor(id);
  });
  el.addEventListener("mousemove", (ev) => {
    const [x, y] = at(el, ev);
    const id = anchorAt(el._anchors, el._prefer, x, y);
    if (id !== el._hoverId) {
      el._hoverId = id;
      clearTimeout(timer);
      if (handlers.onQuery) timer = setTimeout(() => handlers.onQuery(id, "hover", { shift: ev.shiftKey }), 150);
    }
    handlers.onHover(id);
    showTip(id, ev, handlers.describe);
  });
  el.addEventListener("mouseleave", () => { el._hoverId = null; clearTimeout(timer); handlers.onHover(null); showTip(null); });
}

async function showTip(id, ev, describe) {
  tip = tip || Object.assign(document.body.appendChild(document.createElement("div")),
    { id: "tooltip", hidden: true });
  if (!id) { tip.hidden = true; return; }
  tip.style.left = ev.clientX + 12 + "px";
  tip.style.top = ev.clientY + 12 + "px";
  const key = id + "|" + describe.version();
  if (!tipCache.has(key)) {
    tipCache.set(key, "");
    try { tipCache.set(key, (await describe.text(id)) || ""); } catch { /* no tooltip */ }
  }
  tip.textContent = tipCache.get(key);
  tip.hidden = !tip.textContent;
}
