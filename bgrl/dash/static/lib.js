// Shared helpers for bgrl-dash views. Keep JS thin: every rule that matters
// (scales, smoothing bans, formatting, colours) is decided in Python; this
// file fetches, routes and draws what the server sends.

// ---- hash state: #v=health&r=a,b&x=step ------------------------------------
export function readState() {
  const p = new URLSearchParams(location.hash.replace(/^#/, ""));
  const s = Object.fromEntries(p.entries());
  s.v = s.v || "runs";
  s.r = s.r ? s.r.split(",").filter(Boolean) : [];
  s.x = s.x || "step";
  return s;
}

// replace: rewrite the current history entry (no Back step per checkbox).
// notify: also run the router (replaceState fires no hashchange). In-view
// controls use setInView(), which is both.
export function writeState(patch, { replace = false, notify = false } = {}) {
  const s = { ...readState(), ...patch };
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(s)) {
    if (v === undefined || v === null || v === "") continue;
    if (Array.isArray(v)) { if (v.length) p.set(k, v.join(",")); continue; }
    if (k === "x" && v === "step") continue;           // default x stays out of the URL
    p.set(k, String(v));
  }
  const h = "#" + p.toString().replace(/%2C/gi, ",");
  if (h === location.hash) return;
  if (!replace) { location.hash = h; return; }
  history.replaceState(null, "", h);
  if (notify) window.dispatchEvent(new HashChangeEvent("hashchange"));
}

// A control inside a view changed: same view, new state, no history entry.
export function setInView(patch) { writeState(patch, { replace: true, notify: true }); }

// ---- fetch -------------------------------------------------------------------
export class ApiError extends Error {
  constructor(status, body) {
    super((body && body.error && body.error.message) || `HTTP ${status}`);
    this.status = status; this.body = body;
  }
}

const listeners = { ok: [], down: [] };
export function onConnection(kind, fn) { listeners[kind].push(fn); }

// ---- static snapshot (bgrl-dash export) ---------------------------------------
// An exported page carries {answers: {snapKey(url): JSON}} in
// <script id="bgrl-snapshot">; api() answers from it and refuses writes.
const snapEl = document.getElementById("bgrl-snapshot");
export const SNAPSHOT = snapEl ? JSON.parse(snapEl.textContent) : null;

// path + decoded query pairs sorted (bgrl/dash/export.py snap_key)
export function snapKey(path) {
  const [p, q = ""] = path.split("?");
  const pairs = [...new URLSearchParams(q).entries()].filter(([, v]) => v !== "");
  pairs.sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0);
  return pairs.length ? p + "?" + pairs.map(([k, v]) => `${k}=${v}`).join("&") : p;
}

const READ_ONLY = "read-only snapshot: this needs the live server (bgrl-dash serve)";

function fromSnapshot(path, opts) {
  if (opts.method && opts.method !== "GET") throw new ApiError(403, { error: { message: READ_ONLY } });
  const k = snapKey(path);
  if (k in SNAPSHOT.answers) return structuredClone(SNAPSHOT.answers[k]);
  const why = `not in this snapshot (it holds the ${SNAPSHOT.view} view` +
              (SNAPSHOT.runs.length ? ` of ${SNAPSHOT.runs.join(", ")})` : ")");
  if (path.startsWith("/api/figure/")) {
    return { data: [], layout: {}, meta: { empty: { why,
      next: "export this view or open the live dashboard",
      command: `bgrl-dash export --game ${SNAPSHOT.pkg || "<pkg>"} --view ${SNAPSHOT.view}` } } };
  }
  throw new ApiError(404, { error: { message: why } });
}

// A control that needs the server: disabled with a tooltip in a snapshot.
export function serverOnly(el) {
  if (SNAPSHOT && el) { el.disabled = true; el.title = READ_ONLY; }
  return el;
}

// ETag revalidation is the browser's: cache 'no-cache' sends If-None-Match
// and a 304 comes back as the cached 200 body.
export async function api(path, opts = {}) {
  if (SNAPSHOT) return fromSnapshot(path, opts);
  if (!opts.method || opts.method === "GET") path = sized(path);
  let r;
  try {
    r = await fetch(path, { cache: "no-cache", credentials: "same-origin", ...opts });
  } catch (e) {
    listeners.down.forEach(f => f(e));
    throw e;
  }
  listeners.ok.forEach(f => f());
  const ct = r.headers.get("Content-Type") || "";
  const body = ct.startsWith("application/json") ? await r.json() : await r.text();
  if (!r.ok) throw new ApiError(r.status, body);
  return body;
}

export function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    p.set(k, Array.isArray(v) ? v.join(",") : String(v));
  }
  return p.toString().replace(/%2C/gi, ",");
}

// ---- DOM ---------------------------------------------------------------------
export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) {
    if (c === undefined || c === null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

// THE date format: epoch seconds -> local "YYYY-MM-DD HH:MM", as
// bgrl/dash/fmt.py datetime() (DATETIME_FORMAT "%Y-%m-%d %H:%M") writes it.
// time=true -> "23:34" only. No page module uses the browser's locale
// formats (a test greps for them).
export function datetime(ts, { time = false } = {}) {
  if (ts === null || ts === undefined || !isFinite(ts)) return "–";
  const d = new Date(ts * 1000);
  const p = n => String(n).padStart(2, "0");
  const hm = `${p(d.getHours())}:${p(d.getMinutes())}`;
  return time ? hm : `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${hm}`;
}

// Sentence case for server text: first letter upper, the rest as sent (keys,
// run ids and units keep their case).
export function sentence(s) {
  s = String(s ?? "");
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

// Empty state: the server says why there is nothing, what happens next and,
// when there is one, the command that fixes it. Compact (one line with an
// icon) inside a card or chart; a block when it is the whole view (CSS:
// .view > .empty).
export function emptyState(info) {
  const e = info || {};
  return h("div", { class: "empty", role: "note" },
    h("span", { class: "empty-icon", "aria-hidden": "true", text: "ⓘ" }),
    h("span", { class: "empty-body" },
      h("span", { class: "empty-why", text: sentence(e.why || "nothing to show yet") }),
      e.next ? h("span", { class: "empty-next", text: " " + sentence(e.next) }) : null,
      e.command ? h("code", { class: "empty-cmd", text: e.command }) : null));
}

export function errorBox(err) {
  return h("div", { class: "empty error", role: "alert" },
    h("span", { class: "empty-icon", "aria-hidden": "true", text: "■" }),
    h("span", { class: "empty-why", text: sentence(String(err && err.message || err)) }));
}

// ---- components ------------------------------------------------------------------
// info(text): a (?) button with the explanation in a popover. Opens on hover /
// keyboard focus, pins on click, closes on Escape or a click elsewhere.
let openInfo = null;
document.addEventListener("click", ev => {
  if (openInfo && !openInfo.contains(ev.target)) { openInfo.classList.remove("open"); openInfo = null; }
});
document.addEventListener("keydown", ev => {
  if (ev.key !== "Escape") return;
  if (openInfo) { openInfo.classList.remove("open"); openInfo = null; }
  const a = document.activeElement;
  if (a && a.classList.contains("info-btn")) a.blur();
});
// ---- help texts ------------------------------------------------------------------
// ONE source: bgrl/dash/helptext.py, served by /api/help (and inlined in an
// exported snapshot). hx("runs.col.games") is a page item's text; a string
// "@<id>" passed to info() / titleRow() / thx() is looked up the same way.
// An id with no text is recorded in window.__bgrlMissingHelp (the browser
// test fails on any).
let HELP = { ui: {}, metrics: {}, prefixes: [] };
export function setHelp(m) { HELP = { ui: {}, metrics: {}, prefixes: [], ...(m || {}) }; }
export function hx(id) {
  const t = HELP.ui[id];
  if (!t) (window.__bgrlMissingHelp = window.__bgrlMissingHelp || new Set()).add(id);
  return t || "";
}
// keyHelp(key): a metric key's text (the key catalogue's own help, which
// carries a game's declared label help, wins where the page has it).
export function keyHelp(key) {
  const k = String(key || "").replace(/^learner\./, "");
  if (HELP.metrics[k]) return HELP.metrics[k];
  const p = (HELP.prefixes || []).find(([pre]) => k.startsWith(pre));
  return p ? p[1] : "";
}
function helpText(t) {
  if (Array.isArray(t)) return t.map(helpText).filter(Boolean);
  return typeof t === "string" && t.startsWith("@") ? hx(t.slice(1)) : t;
}

// The popover is position: fixed, placed next to its button when shown, so a
// scrolling table or card never clips it and it stays inside a narrow window.
let infoSeq = 0;
let shownInfo = null;
function placeInfo(wrap) {
  const pop = wrap.querySelector(".info-pop");
  const b = wrap.querySelector(".info-btn").getBoundingClientRect();
  const w = pop.offsetWidth, ht = pop.offsetHeight;
  const vw = document.documentElement.clientWidth, vh = window.innerHeight;
  const left = Math.max(8, Math.min(b.left - 8, vw - w - 8));
  const below = b.bottom + 4;
  pop.style.left = left + "px";
  pop.style.top = (below + ht > vh - 8 && b.top - ht - 4 > 8 ? b.top - ht - 4 : below) + "px";
  shownInfo = wrap;
}
window.addEventListener("scroll", () => { if (shownInfo) placeInfo(shownInfo); }, true);
window.addEventListener("resize", () => { if (shownInfo) placeInfo(shownInfo); });

export function info(text, { label = "About this" } = {}) {
  const t = helpText(text);
  if (!t || (Array.isArray(t) && !t.length)) return null;
  const paras = Array.isArray(t) ? t : [t];
  const wrap = h("span", { class: "info" });
  const pid = "info-pop-" + (++infoSeq);
  const btn = h("button", { type: "button", class: "info-btn", "aria-label": label,
    "aria-describedby": pid,       // the "?" is CSS (::before): not part of a header's text
    onclick: ev => {
      ev.stopPropagation();
      ev.preventDefault();
      const open = !wrap.classList.contains("open");
      if (openInfo && openInfo !== wrap) openInfo.classList.remove("open");
      wrap.classList.toggle("open", open);
      openInfo = open ? wrap : null;
      if (open) placeInfo(wrap);
    } });
  wrap.addEventListener("mouseenter", () => placeInfo(wrap));
  wrap.addEventListener("focusin", () => placeInfo(wrap));
  wrap.append(btn, h("span", { class: "info-pop", role: "tooltip", id: pid },
    ...paras.map(p => h("span", { class: "info-p", text: sentence(p) }))));
  return wrap;
}
// tip(id, label): the info icon of one page item.
export function tip(id, label = "About this") { return info("@" + id, { label: "About " + label }); }
// thx(label, help, attrs): a table header cell with its info icon; help is an
// id ("@runs.col.games") or a text. attrs go on the <th> (class, title, ...).
export function thx(label, help, attrs = {}) {
  return h("th", attrs, h("span", { class: "th-label", text: label }),
           info(help, { label: "About " + label }));
}

// A card title row: title, optional (?) popover, optional extras on the right.
export function titleRow(title, help, ...extra) {
  return h("div", { class: "panel-head" },
    h("h2", { class: "panel-title", text: title }), info(help), ...extra);
}

// chip(label, {on, onclick, title, swatch}): a toggle button. Selected = a
// filled chip (aria-pressed), never an underline.
export function chip(label, { on = false, onclick = null, title = null, swatch = null,
                              cls = "" } = {}) {
  return h("button", { type: "button", class: ("chip " + cls).trim(), "aria-pressed": on ? "true" : "false",
                       title, onclick },
    swatch ? h("span", { class: "swatch", style: `background: ${swatch}` }) : null, label);
}

// A labelled group of chips (one segmented control).
export function chipGroup(label, chips) {
  return h("span", { class: "chip-group", role: "group", "aria-label": label },
    h("span", { class: "meta", text: label }), ...chips);
}

// ---- charts ------------------------------------------------------------------
// A quiet modebar: only on hover, only "reset axes" + "PNG".
export const PLOT_CONFIG = { displaylogo: false, responsive: true, displayModeBar: "hover",
                             modeBarButtons: [["resetScale2d", "toImage"]] };

// Each chart is described by its card's subtitle lines for screen readers:
// role=figure, aria-labelledby = the card title, aria-describedby = the
// subtitle lines (.panel-sub / .sub / .note directly in the card), else the
// title. Ids are given on demand.
let describeSeq = 0;
function idOf(node) {
  if (!node.id) node.id = "dsc-" + (++describeSeq);
  return node.id;
}
export function describeChart(el) {
  const card = el.closest(".panel, .health-extra, .fn-cell, .gal-card");
  if (!card) return;
  const title = card.querySelector(":scope > .panel-head .panel-title, :scope > .panel-head h2, " +
                                   ":scope > h2, :scope > h3, :scope > .panel-subtitle");
  const subs = [...card.querySelectorAll(":scope > .panel-sub, :scope > .sub, :scope > .note, " +
                                         ":scope > p.meta")].filter(n => n.textContent.trim());
  el.setAttribute("role", "figure");
  if (title) el.setAttribute("aria-labelledby", idOf(title));
  const desc = subs.length ? subs : (title ? [title] : []);
  if (desc.length) el.setAttribute("aria-describedby", desc.map(idOf).join(" "));
}

// ---- size hints ----------------------------------------------------------------
// The server sends meta.size, never layout.height; the height follows the
// chart's width. Mirrors bgrl/dash/figures/layout.py
// height_for() (a test compares them).
export function figHeight(s, w) {
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  if (!s) return 300;
  const lane = s.lane_h || 0;                 // the event lane row
  if (s.kind === "grid") {
    const cols = Math.max(1, s.cols);
    return Math.round(s.rows * clamp(w / cols / s.panel_aspect, s.panel_min_h, s.panel_max_h)
                      + s.chrome_h) + lane;
  }
  if (s.kind === "rows") return s.rows * s.row_h + s.chrome_h + lane;
  return Math.round(clamp(w / s.aspect, s.min_h, s.max_h)) + lane;
}

// The event lane (figures/lane.py add_lane) keeps its px height as the chart
// grows: the server laid the domains out for the minimum height
// (meta.lane.f0 = lane + gap share of the plot area); rescale the panels'
// y domains below it and pin the lane's for height hgt.
function laneDomains(lane, layout0, hgt) {
  if (!lane || !layout0) return {};
  const m = layout0.margin || {};
  const plot = hgt - (m.t ?? 80) - (m.b ?? 80);
  if (!(plot > lane.px + lane.gap)) return {};
  const f = (lane.px + lane.gap) / plot, k = (1 - f) / (1 - lane.f0);
  const out = {};
  for (const key of Object.keys(layout0)) {
    if (!/^yaxis\d*$/.test(key) || !layout0[key] || !layout0[key].domain) continue;
    const d = layout0[key].domain;
    out[key + ".domain"] = lane.axes.includes(key) ? [1 - lane.px / plot, 1]
      : [d[0] * k, Math.min(1 - f, d[1] * k)];
  }
  return out;
}

const resizeTimers = new WeakMap();
const ro = ("ResizeObserver" in window) ? new ResizeObserver(entries => {
  for (const en of entries) {
    const el = en.target;
    clearTimeout(resizeTimers.get(el));
    resizeTimers.set(el, setTimeout(() => fit(el), 120));
  }
}) : null;

function fit(el) {
  if (!el._plotted || !el._size || !el.isConnected) return;
  const w = el.clientWidth;
  if (!w) return;
  const hgt = figHeight(el._size, w);
  const widthChanged = Math.abs(w - (el._w || 0)) > 2;
  el._w = w;
  if (Math.abs(hgt - (el._h || 0)) > 2) {
    el._h = hgt;
    el.style.height = hgt + "px";
    Plotly.relayout(el, { height: hgt, ...laneDomains(el._lane, el._layout0, hgt) });
  } else if (widthChanged) {
    Plotly.Plots.resize(el);
  }
}

// The encoding key (what dots / lines / bands / dashes mean) goes once into
// the card header; a chart outside a card gets it just above.
function encodingKey(el, enc) {
  const card = el.closest(".panel");
  const host = card ? (card.querySelector(":scope > .panel-head") || card) : el.parentElement;
  if (!host) return;
  const id = el.dataset.key || el.dataset.url || "";
  let k = [...host.querySelectorAll(":scope > .enc-key")].find(x => x.dataset.for === id);
  if (!enc || !enc.length) { if (k) k.remove(); return; }
  const node = h("span", { class: "enc-key", "data-for": id },
    ...enc.map(e => h("span", { class: "enc-item" },
      h("span", { class: "enc-mark mark-" + e.mark, "aria-hidden": "true" }), e.label)));
  if (k) { k.replaceWith(node); return; }
  if (host.classList.contains("panel-head")) { host.append(node); return; }
  let c = el;                               // the host's child that holds the chart
  while (c.parentElement && c.parentElement !== host) c = c.parentElement;
  host.insertBefore(node, c.parentElement === host ? c : null);
}

// Draw a server figure into el. A figure with meta.empty becomes an empty
// state, never a blank chart.
export function draw(el, fig) {
  if (fig && fig.meta && fig.meta.empty) {
    if (el._plotted) { Plotly.purge(el); el._plotted = false; }
    el.replaceChildren(emptyState(fig.meta.empty));
    el.classList.add("is-empty");
    el.style.height = "";
    encodingKey(el, null);
    dataTable(el, null);
    chartNotes(el, null);
    return;
  }
  if (!el._plotted) el.replaceChildren();
  el.classList.remove("is-empty");
  const meta = fig.meta || {};
  const layout = { ...(fig.layout || {}) };
  if (meta.size) {
    const w = el.clientWidth || (el.parentElement && el.parentElement.clientWidth) || 800;
    el._size = meta.size;
    el._w = w;
    el._h = figHeight(meta.size, w);
    layout.height = el._h;
    el.style.height = el._h + "px";
    el.classList.add("sized");
    if (ro && !el._observed) { ro.observe(el); el._observed = true; }
  }
  el._lane = meta.lane || null;
  el._layout0 = fig.layout || null;
  if (el._lane && layout.height) {
    for (const [k, d] of Object.entries(laneDomains(el._lane, el._layout0, layout.height))) {
      const ax = k.slice(0, -".domain".length);
      layout[ax] = { ...layout[ax], domain: d };
    }
  }
  el._ptitles = meta.panel_titles || null;
  Plotly.react(el, fig.data || [], layout, el._ptitles ? titlesConfig() : PLOT_CONFIG);
  el._plotted = true;
  panelTitles(el);
  el._enc = meta.encoding || null;
  el._xq = meta.x || null;
  encodingKey(el, el._enc);
  hookSpikes(el);
  describeChart(el);
  dataTable(el, meta.alt_table || null);
  chartNotes(el, meta.notes || null);
}

// ---- HTML panel titles --------------------------------------------------------
// meta.panel_titles [{x, y, text, full, help}] (the Health areas): each
// sub-panel's title is HTML over the gap above its plot area, with its own
// info icon; the figure keeps the title as a hidden annotation, so the layout
// is unchanged and the PNG download shows it (meta.panel_titles[].full: the
// whole title when the text was shortened).
let ptConfig = null;
function titlesConfig() {
  return ptConfig = ptConfig || { ...PLOT_CONFIG, modeBarButtons: [["resetScale2d", {
    name: "toImage", title: "Download plot as a png", icon: Plotly.Icons.camera,
    click: gd => Plotly.downloadImage({ data: gd.data, layout: { ...gd.layout,
      annotations: (gd.layout.annotations || []).map(a =>
        a.name === "panel-title" ? { ...a, visible: true } : a) } },
      { format: "png", filename: "newplot" }) }]] };
}
function placeTitles(gd) {
  const fl = gd._fullLayout, layer = gd.querySelector(":scope > .ptitles");
  if (!fl || !layer) return;
  for (const n of layer.children) {
    const xa = fl["xaxis" + n.dataset.x.slice(1)], ya = fl["yaxis" + n.dataset.y.slice(1)];
    if (!xa || !ya) continue;
    n.style.left = xa._offset + "px";
    n.style.bottom = (fl.height - ya._offset + 2) + "px";     // its foot 2 px above the plot
    n.style.maxWidth = Math.max(80, fl.width - xa._offset - 8) + "px";
  }
}
function panelTitles(gd) {
  const old = gd.querySelector(":scope > .ptitles");
  if (old) old.remove();
  if (!gd._ptitles || !gd._ptitles.length) return;
  if (getComputedStyle(gd).position === "static") gd.style.position = "relative";
  gd.append(h("div", { class: "ptitles" }, ...gd._ptitles.map(t => {
    const lines = String(t.text || "").split("<br>").map(stripTags);
    return h("div", { class: "ptitle", "data-x": t.x, "data-y": t.y },
      h("span", { class: "ptitle-text", title: t.full || null },
        ...lines.flatMap((l, i) => i ? [h("br"), l] : [l])),
      t.help ? info(t.help, { label: "About " + (t.full || lines.join(" ")) }) : null);
  })));
  if (!gd._ptHooked && gd.on) { gd._ptHooked = true; gd.on("plotly_afterplot", () => placeTitles(gd)); }
  placeTitles(gd);
}
function stripTags(s) { return String(s || "").replace(/<[^>]+>/g, ""); }

// ---- figure notes -------------------------------------------------------------
// meta.notes ("y scales differ per panel", a constant series' range, "at
// most N series") show as one small line right above the chart.
function chartNotes(el, notes) {
  const prev = el.previousElementSibling;
  const old = prev && prev.classList.contains("chart-note") ? prev : null;
  const text = (notes || []).filter(Boolean).join(" · ");
  if (!text) { if (old) old.remove(); return; }
  if (old) { old.textContent = text; return; }
  el.before(h("p", { class: "meta chart-note", text }));
}

// ---- data-table text alternative ----------------------------------------------
// A figure with meta.alt_table (figures/base.py alt_table) gets a collapsed
// "Data table" right after the chart, holding the values the chart encodes
// by position only; the chart points at it with aria-details. A redraw
// replaces the table (and keeps it open if the reader opened it).
function dataTable(el, t) {
  const next = el.nextElementSibling;
  const old = next && next.classList.contains("chart-data") ? next : null;
  if (!t) {
    if (old) old.remove();
    el.removeAttribute("aria-details");
    return;
  }
  const head = h("tr", {}, ...t.columns.map(c => h("th", { scope: "col", text: c })));
  const body = t.rows.map(r => h("tr", {}, ...r.map(c => h("td", { text: c }))));
  const d = h("details", { class: "chart-data", open: (old && old.open) || null },
    h("summary", { class: "meta", text: `Data table (${t.rows.length} rows)` }),
    h("div", { class: "table-scroll" },
      h("table", { class: "data" }, h("caption", { class: "meta", text: t.caption }),
        h("thead", {}, head), h("tbody", {}, ...body))));
  if (old) old.replaceWith(d); else el.after(d);
  el.setAttribute("aria-details", idOf(d));
}

// ---- hover sync ---------------------------------------------------------------
// A hover in one panel draws the same x as a hairline on every panel of its
// grid and on every other chart of the view with the same x quantity (step,
// cycle, ...). The lines are plain DOM over the plot areas (no relayout), so
// hovering stays cheap; Plotly draws the hovered panel's own spike and its
// x-unified box.
function spikeLayer(gd) {
  let layer = gd.querySelector(":scope > .xspikes");
  if (!layer) {
    if (getComputedStyle(gd).position === "static") gd.style.position = "relative";
    layer = h("div", { class: "xspikes", "aria-hidden": "true",
                       style: "position:absolute;inset:0;pointer-events:none;z-index:1" });
    gd.append(layer);
  }
  return layer;
}

// Draw x on every numeric x axis of gd; returns the number of lines drawn.
export function drawSpikes(gd, xval) {
  const fl = gd._fullLayout;
  if (!fl || xval === null || xval === undefined || !isFinite(xval)) return 0;
  const layer = spikeLayer(gd);
  layer.replaceChildren();
  let n = 0;
  for (const k of Object.keys(fl)) {
    if (!/^xaxis\d*$/.test(k)) continue;
    const xa = fl[k];
    if (!xa || xa.visible === false || !["linear", "log"].includes(xa.type)) continue;
    const ya = fl["yaxis" + String(xa.anchor || "y").slice(1)];
    if (!ya || !xa.range) continue;
    const lo = Math.min(...xa.range), hi = Math.max(...xa.range);
    const v = xa.type === "log" ? Math.log10(xval) : xval;
    if (!(v >= lo && v <= hi)) continue;
    const px = xa._offset + xa.l2p(v);
    layer.append(h("div", { class: "xspike", style:
      `position:absolute;left:${px.toFixed(1)}px;top:${ya._offset}px;height:${ya._length}px;` +
      "width:0;border-left:1px solid var(--text2);opacity:0.7" }));
    n++;
  }
  return n;
}

export function clearSpikes(root = document) {
  for (const l of root.querySelectorAll(".xspikes")) l.replaceChildren();
}

function hookSpikes(gd) {
  if (gd._spikes || !gd.on) return;
  gd._spikes = true;
  const scope = () => gd.closest("section.view") || document;
  gd.on("plotly_hover", ev => {
    const p = ev && ev.points && ev.points[0];
    const x = p ? p.x : null;
    if (typeof x !== "number") return;
    for (const o of scope().querySelectorAll(".js-plotly-plot")) {
      if (o._xq && o._xq === gd._xq) drawSpikes(o, x);
    }
  });
  gd.on("plotly_unhover", () => clearSpikes(scope()));
}

// Charts load when they scroll into view (IntersectionObserver) and are
// re-fetched by reloadCharts() on refresh.
const pending = new Map();
const io = ("IntersectionObserver" in window) ? new IntersectionObserver(entries => {
  for (const en of entries) {
    if (en.isIntersecting && pending.has(en.target)) {
      const url = pending.get(en.target);
      pending.delete(en.target);
      io.unobserve(en.target);
      loadChart(en.target, url);
    }
  }
}, { rootMargin: "200px" }) : null;

// Under 1000 px every figure AND view payload is asked for with narrow=1:
// the server lays an auto-column grid out as ONE column, also one built
// inside a payload (panels.narrowed). api() adds it to GETs; a snapshot keeps
// the URLs it was exported with.
export const NARROW_PX = 1000;
export function sized(url) {
  if (SNAPSHOT || !(url.startsWith("/api/figure/") || url.startsWith("/api/view/"))
      || window.innerWidth >= NARROW_PX || /[?&]narrow=/.test(url)) return url;
  return url + (url.includes("?") ? "&" : "?") + "narrow=1";
}

async function loadChart(el, url) {
  el.dataset.url = url;
  el.classList.add("loading");
  try {
    draw(el, await api(sized(url)));
  } catch (e) {
    el.replaceChildren(errorBox(e));
  } finally {
    el.classList.remove("loading");
  }
}

// ---- loading state -------------------------------------------------------------
// A chart that has never been drawn holds a skeleton: axes and gridlines in
// the rule colours (--axis / --grid) and a centred spinner that fades in
// after 300 ms (CSS), so a fast answer never flashes one. draw() replaces
// it; a re-fetch of a drawn chart keeps the old figure instead.
export function skeleton() {
  return h("div", { class: "skeleton", "aria-hidden": "true" },
    h("div", { class: "sk-plot" }), h("div", { class: "sk-spin" }));
}

// A view whose payload is still on its way: its title and one skeleton
// panel (only on the first mount; a re-render keeps what is shown).
export function loadingView(el, title) {
  if (el.childElementCount) return;
  el.replaceChildren(h("h1", { text: title }),
    h("section", { class: "panel", "aria-busy": "true" },
      h("div", { class: "chart is-loading-view" }, skeleton())));
}

// chart(url, {key, keep}): a chart element for url. Views re-render by
// building a new tree; to keep the reader's place they pass keep =
// keepCharts(viewEl) taken BEFORE rebuilding and a stable key per chart. A
// kept element is moved into the new tree as is (no blank, no re-fetch) and
// re-drawn in place only when its url changed (Plotly.react keeps its size).
export function chart(url, { cls = "chart", key = null, keep = null } = {}) {
  const old = key && keep ? keep.get(key) : null;
  if (old) {
    keep.delete(key);
    if (pending.has(old)) pending.set(old, url);
    else if (old.dataset.url !== url) loadChart(old, url);
    else if (old._enc) queueMicrotask(() => encodingKey(old, old._enc));   // its new card
    if (old._plotted) queueMicrotask(() => describeChart(old));             // its new subtitles
    old.dataset.url = url;
    return old;
  }
  const el = h("div", { class: cls }, skeleton());
  el.dataset.url = url;
  if (key) el.dataset.key = key;
  if (io) { pending.set(el, url); queueMicrotask(() => io.observe(el)); }
  else loadChart(el, url);
  return el;
}

// The keyed charts currently inside root, by key (see chart()).
export function keepCharts(root) {
  const m = new Map();
  for (const el of root.querySelectorAll(".chart[data-key]")) m.set(el.dataset.key, el);
  return m;
}

export function reloadCharts(root = document) {
  for (const el of root.querySelectorAll("[data-url]")) {
    if (!pending.has(el)) loadChart(el, el.dataset.url);
  }
}

// ---- empty columns -------------------------------------------------------------
// hideEmptyColumns(root): in every table.data under root (or root itself), a
// column whose body cells are all empty ("", "–", "-", "—", no image /
// control / chart inside) is hidden (class col-empty on its th / td), and
// shown again when a later render fills it. Tables with class keep-cols or a
// colspan / rowspan cell are left alone. The observer below applies it to
// every table any view renders, so views need not call it.
const EMPTY_CELL = new Set(["", "–", "-", "—"]);
function cellEmpty(td) {
  if (!td) return true;
  if (td.querySelector("img, svg, button, input, select, .chart, .spark")) return false;
  return EMPTY_CELL.has(td.textContent.trim());
}

export function hideEmptyColumns(root = document) {
  const tables = root.matches && root.matches("table.data") ? [root]
    : [...(root.querySelectorAll ? root.querySelectorAll("table.data") : [])];
  for (const t of tables) {
    if (t.classList.contains("keep-cols")) continue;
    const head = t.tHead && t.tHead.rows[t.tHead.rows.length - 1];
    const body = [...t.tBodies].flatMap(b => [...b.rows]);
    if (!head || !body.length) continue;
    const all = [head, ...body];
    if (all.some(r => [...r.cells].some(c => c.colSpan > 1 || c.rowSpan > 1))) continue;
    const n = head.cells.length;
    if (body.some(r => r.cells.length !== n)) continue;
    let hidden = 0;
    for (let i = 0; i < n; i++) {
      const empty = body.every(r => cellEmpty(r.cells[i]));
      for (const r of all) r.cells[i].classList.toggle("col-empty", empty);
      if (empty) hidden++;
    }
    t.dataset.hiddenCols = String(hidden);
  }
}

// Only mutations that touch a table count (Plotly's hover layers do not).
const colsDirty = new Set();
let colsQueued = false;
function tablesOf(m) {
  const out = [];
  const t = m.target && m.target.closest ? m.target.closest("table.data") : null;
  if (t) out.push(t);
  for (const n of m.addedNodes) {
    if (n.nodeType !== 1) continue;
    if (n.matches("table.data")) out.push(n);
    else if (n.querySelector && !n.closest(".js-plotly-plot")) out.push(...n.querySelectorAll("table.data"));
  }
  return out;
}
if (typeof MutationObserver !== "undefined") {
  new MutationObserver(muts => {
    for (const m of muts) for (const t of tablesOf(m)) colsDirty.add(t);
    if (!colsDirty.size || colsQueued) return;
    colsQueued = true;
    requestAnimationFrame(() => {
      colsQueued = false;
      const ts = [...colsDirty];
      colsDirty.clear();
      for (const t of ts) if (t.isConnected) hideEmptyColumns(t);
    });
  }).observe(document.documentElement, { childList: true, subtree: true });
}

// ---- toast -------------------------------------------------------------------
let toastTimer = null;
export function toast(msg, ms = 6000) {
  const t = document.getElementById("toast");
  if (!t) return;
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}
