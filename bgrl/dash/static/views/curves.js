// Curves view: metric picker with sparklines and "unusual now", split-by,
// x axes, smoothing, schedule ribbon.
// Every rule (x coordinates, fork stitching, the EMA and when it is off) is
// decided in Python (bgrl/dash/views/curves.py); this file only picks and
// toggles. Hash state: r=runs, k=keys, x, split, sm (EMA weight, 0 = off).
//
// Updates keep the reader's place: the picker element survives
// every update for the same run set (its scroll, open groups and search stay;
// only the checkboxes are synced) and charts are reused by key.
import { normalizeSelection } from "bgrl-dash/runbar.js";
import { api, qs, h, chart, keepCharts, emptyState, errorBox, setInView, info,
         reloadCharts, tip, keyHelp } from "bgrl-dash/lib.js";
import { xRange, xRangeOf } from "bgrl-dash/views/health.js";

// the x range (xr=) applies to a step or cycle axis only
const xrOf = state => (["step", "cycle"].includes(state.x || "step") ? xRangeOf(state) : "");

const DEFAULT_KEYS = ["ratio.p95", "metrics.probe_kl_end", "games"];
const MAX_KEYS = 8;
const SMOOTH = [["0", "Off"], ["0.3", "0.3"], ["0.6", "0.6"], ["0.8", "0.8"],
                ["0.9", "0.9"], ["0.95", "0.95"]];
const X_LABELS = { step: "Training step", games: "Games played", cycle: "Cycle",
                   wall: "Wall time", active: "Active wall time" };
const SVGNS = "http://www.w3.org/2000/svg";

let cache = { runs: "", payload: null };
let search = "";
let shown = [];                       // keys drawn now (the toggle reads them)
let kept = { runs: "", payload: null, el: null };   // the live picker

function keysOf(state) { return (state.k || "").split(",").filter(Boolean); }


async function payloadFor(runs) {
  const key = runs.join(",");
  if (cache.payload && cache.runs === key) return cache.payload;
  const p = await api("/api/view/curves/keys?" + qs({ runs }));
  cache = { runs: key, payload: p };
  return p;
}

function spark(values) {
  const w = 60, ht = 16;
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("width", w); svg.setAttribute("height", ht);
  svg.setAttribute("class", "spark");
  const v = (values || []).filter(x => x !== null && isFinite(x));
  if (v.length < 2) return svg;
  const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
  const pts = v.map((y, i) => `${(i / (v.length - 1) * (w - 2) + 1).toFixed(1)},` +
                              `${(ht - 2 - (y - lo) / span * (ht - 4)).toFixed(1)}`);
  const pl = document.createElementNS(SVGNS, "polyline");
  pl.setAttribute("points", pts.join(" "));
  svg.append(pl);
  return svg;
}

function zBadge(e) {
  if (e.z === null || e.z === undefined) return h("span", { class: "z muted", text: "" });
  const a = Math.abs(e.z);
  const cls = a >= 3 ? "z hot" : "z";
  return h("span", { class: cls, title: `last value vs ${e.z_run}'s history` +
                     (e.z_split ? ` (${e.z_split})` : ""),
                     text: (e.z > 0 ? "+" : "") + (a >= 99 ? "99" : e.z.toFixed(1)) + "σ" });
}

// Key names show in full, wrapping to two lines (CSS); only a name longer
// than two lines gets a middle ellipsis, keeping its distinctive tail.
const NAME_MAX = 64;
function middle(name) {
  return name.length <= NAME_MAX ? name
    : name.slice(0, NAME_MAX / 2 - 1) + "…" + name.slice(-(NAME_MAX / 2 - 1));
}

// A key with a break opportunity (<wbr>) after every '.' and '_', and CSS
// that breaks nowhere else: a name wraps between its parts, never mid-word.
function keyName(key, cls) {
  return h("span", { class: cls }, ...middle(key).split(/(?<=[._])/)
    .flatMap((part, i) => i ? [h("wbr"), part] : [part]));
}

// The label (the key's help, first sentence) first, the key second in small
// mono; a key without help shows the key alone. In "Unusual now" the row
// names the run (and split) the z score is about.
function keyRow(e, picked, toggle, { unusual = false } = {}) {
  // the key's facts stay in the hover; what it means is its info icon:
  // the catalogue's help (a game's declared label help wins), else the registry
  const facts = [e.key, `scale: ${e.scale}`, `source: ${e.source} event`,
                 e.dims && e.dims.length ? `split by: ${e.dims.join(", ")}` : "",
                 `last: ${e.last}`, `runs: ${e.runs.join(", ")}`].filter(Boolean).join("\n");
  const help = e.help || keyHelp(e.key) || "@curves.key";
  const box = h("input", { type: "checkbox", checked: picked.includes(e.key), "data-key": e.key });
  box.addEventListener("change", () => toggle(e.key, box.checked));
  return h("label", { class: "krow" + (e.constant ? " constant" : ""), title: facts,
                      "data-search": (e.key + " " + e.help).toLowerCase() },
    box,
    h("span", { class: "kmain" },
      e.label ? h("span", { class: "klabel", text: e.label }) : null,
      keyName(e.key, e.label ? "kname kkey mono" : "kname mono"),
      ...(e.dims || []).map(d => h("span", { class: "kdim", text: `split: ${d}` })),
      unusual && e.z_run ? h("span", { class: "krun", text: `in ${e.z_run}` + (e.z_split ? ` (${e.z_split})` : "") }) : null),
    spark(e.spark), zBadge(e), info(help, { label: "About " + (e.label || e.key) }));
}

function filterPicker(root) {
  const q = search.trim().toLowerCase();
  for (const g of root.querySelectorAll("details.kgroup")) {
    let n = 0;
    for (const r of g.querySelectorAll(".krow")) {
      const show = !q || r.dataset.search.includes(q);
      r.hidden = !show; if (show) n++;
    }
    g.hidden = n === 0;
    if (q) g.open = true;
  }
  for (const c of root.querySelectorAll("details.kconst")) {
    const n = [...c.querySelectorAll(".krow")].filter(r => !r.hidden).length;
    c.hidden = n === 0;
    if (q) c.open = true;
  }
}

function picker(p, picked) {
  const toggle = (key, on) => {
    let ks = shown.filter(k => k !== key);
    if (on) ks = [...ks, key].slice(-MAX_KEYS);
    setInView({ k: ks });
  };
  const byKey = {};
  for (const g of p.groups) for (const e of g.keys) byKey[e.key] = e;
  const input = h("input", { type: "search", placeholder: `Search ${p.n_keys} keys…`,
                             class: "ksearch", value: search });
  const root = h("div", { class: "picker panel" });
  input.addEventListener("input", () => { search = input.value; filterPicker(root); });
  const unusual = h("details", { class: "kgroup", open: true },
    h("summary", {}, "Unusual now ", tip("curves.unusual", "Unusual now")),
    ...p.unusual.map(k => keyRow(byKey[k], picked, toggle, { unusual: true })));
  // groups start collapsed unless they hold a picked key; constant keys
  // (flat in every run) sink into a "Constant" sub-fold at the end;
  // the search sticks to the top of the scrolling picker
  root.append(h("div", { class: "ksearch-bar" }, input), unusual, ...p.groups.map(g => {
    const moving = g.keys.filter(e => !e.constant);
    const flat = g.keys.filter(e => e.constant);
    return h("details", { class: "kgroup", open: g.keys.some(e => picked.includes(e.key)) },
      h("summary", {}, g.group, h("span", { class: "muted", text: ` ${g.keys.length} ` }),
        g.help ? info(g.help, { label: "About " + g.group }) : null),
      ...moving.map(e => keyRow(e, picked, toggle)),
      flat.length ? h("details", { class: "kconst", open: flat.some(e => picked.includes(e.key)) },
        h("summary", {}, `Constant (${flat.length}) `, tip("curves.constant", "Constant")),
        ...flat.map(e => keyRow(e, picked, toggle))) : null);
  }));
  filterPicker(root);
  return root;
}

function select(label, value, options, onchange) {
  const s = h("select", {}, ...options.map(([v, t]) => h("option", { value: v, text: t,
                                                                     selected: v === value })));
  s.addEventListener("change", () => onchange(s.value));
  return h("label", { class: "ctl" }, h("span", { class: "muted", text: label }), s);
}

// The kept picker for this run set, its checkboxes synced to keys.
function livePicker(p, runs, keys) {
  const id = runs.join(",");
  if (!kept.el || kept.runs !== id || kept.payload !== p) {
    kept = { runs: id, payload: p, el: picker(p, keys) };
    return kept.el;
  }
  const on = new Set(keys);
  for (const b of kept.el.querySelectorAll("input[data-key]")) b.checked = on.has(b.dataset.key);
  return kept.el;
}

// The smoothing control: when the server turns smoothing off for every shown
// key (fewer than min_smooth_points points, or estimates) it reads
// "off (n < 100)" / "off (estimates)" and is disabled; the chosen weight
// stays in the hash for keys that can be smoothed.
function smoothControl(p, state, entries) {
  const sm = state.sm || String(p.default_smooth);
  const can = !entries.length || entries.some(e => e.smooth_ok !== false);
  if (can) return select("Smoothing (EMA weight; off = raw)", sm, SMOOTH, v => setInView({ sm: v }));
  const why = entries.every(e => e.no_smooth) ? "off (estimates)" : `off (n < ${p.min_smooth_points})`;
  const s = h("select", { disabled: true, "data-smooth": "off", "aria-label": "Smoothing",
                          title: entries.every(e => e.no_smooth)
                            ? "estimates (values with a CI) are never smoothed"
                            : `smoothing needs at least ${p.min_smooth_points} points; the shown keys have fewer` },
    h("option", { value: "0", text: why, selected: true }));
  return h("label", { class: "ctl" }, h("span", { class: "muted", text: "Smoothing" }), s);
}

function controls(p, state, shell, runs, keys) {
  const set = setInView;
  const sched = Object.fromEntries((p.schedules || []).map(s => [s.path, s.label]));
  const xopts = p.x_options.map(x => [x, x.startsWith("sched:")
    ? "Schedule: " + (sched[x.slice(6)] || x.slice(6)) : X_LABELS[x] || x]);
  const byKey = {};
  for (const g of p.groups) for (const e of g.keys) byKey[e.key] = e;
  const dims = [...new Set(keys.flatMap(k => (byKey[k] && byKey[k].dims) || []))];
  const splitOpts = [["", "Auto (first dim)"], ["none", "None (mean)"],
                     ...dims.map(d => [d, d])];
  return h("div", { class: "ctlbar panel" },
    h("div", { class: "ctlrow" },
      select("x axis", state.x || "step", xopts, v => set({ x: v })),
      // the x range counts cycles: on a step or cycle axis only
      ["step", "cycle"].includes(state.x || "step") ? xRange(state) : null,
      dims.length ? select("Split by", state.split || "", splitOpts, v => set({ split: v })) : null,
      dims.length ? tip("curves.split", "Split by") : null,
      smoothControl(p, state, keys.map(k => byKey[k]).filter(Boolean)),
      info(["@curves.smoothing", `It is off below ${p.min_smooth_points} points.`],
           { label: "About smoothing" })));
}

async function render(el, state, shell) {
  const runs = normalizeSelection(state, shell);       // the shared run bar
  if (!runs.length) {
    el.replaceChildren(h("h1", { text: "Curves" }),
      emptyState({ why: "No runs in scope.", next: "Start a run, then press Refresh." }));
    return;
  }
  let p;
  try { p = await payloadFor(runs); } catch (e) { el.replaceChildren(errorBox(e)); return; }
  const have = new Set(p.groups.flatMap(g => g.keys.map(e => e.key)));
  let keys = keysOf(state).filter(k => have.has(k));
  if (!state.k) {
    keys = DEFAULT_KEYS.filter(k => have.has(k)).slice(0, 2);
    if (!keys.length) keys = p.unusual.slice(0, 2);
  }
  shown = keys;
  const sm = state.sm || String(p.default_smooth);
  const keep = keepCharts(el);
  const charts = keys.map(k => h("div", { class: "panel" }, chart("/api/figure/curves/chart?" +
    qs({ runs, key: k, x: state.x || "step", xr: xrOf(state), split: state.split, sm }),
    { key: "k:" + k, keep })));
  const body = h("div", { class: "curves-main" }, controls(p, state, shell, runs, keys),
    ...(charts.length ? charts : [emptyState({ why: "No key picked.",
                                               next: "Tick keys in the picker on the left." })]));
  if ((p.schedules || []).length && !(state.x || "").startsWith("sched:")) {
    body.append(h("div", { class: "panel" }, chart("/api/figure/curves/schedules?" +
      qs({ runs, x: state.x || "step", xr: xrOf(state) }), { cls: "chart ribbon", key: "schedules", keep })));
  }
  const pk = livePicker(p, runs, keys);
  const grid = el.querySelector(":scope > .curves");
  if (grid && grid.firstChild === pk && grid.children.length === 2) {
    grid.lastChild.replaceWith(body);       // the picker never leaves the DOM (keeps scrollTop)
  } else {
    el.replaceChildren(h("h1", { text: "Curves" }), h("div", { class: "curves" }, pk, body));
  }
}

export default {
  mount(el, state, shell) { return render(el, state, shell); },
  update(el, state, shell) { return render(el, state, shell); },
  refresh(el, state, shell) {
    cache = { runs: "", payload: null };
    kept = { runs: "", payload: null, el: null };
    return render(el, state, shell).then(() => reloadCharts(el));
  },
};
