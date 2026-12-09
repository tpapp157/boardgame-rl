// Gallery. Every number and rule (fixed move colours, snapping, TV strips,
// A-B differences, schema checks) is decided in bgrl/dash/views/gallery.py;
// this file lays the payloads out.
//   grid   the set picker, the coverage line with "Compute N missing", one
//          thumbnail per state (board, badge row, mini policy-change strip),
//          the labelled-set rates and the value-head card
//   state  #gn=<name>: the board (overlay of the shown checkpoint), the
//          checkpoint slider snapping to computed steps (hollow ticks for
//          missing ones; arrow keys step), moves with their fixed colours,
//          per-seat values ("slot 0 only" chip), and the charts over steps;
//          modes single | side (two selected runs) | diff (A minus B)
// Hash state: gs set, gn state, gk step, gb step B, gm mode, gv viewer, go order.
import { api, qs, h, chart, keepCharts, emptyState, errorBox, reloadCharts, titleRow,
         info, chip, chipGroup, setInView, serverOnly, toast, SNAPSHOT, tip, thx } from "bgrl-dash/lib.js";
import { normalizeSelection, focusRun } from "bgrl-dash/runbar.js";

const POLL_MS = 3000;
const MOVES_SHOWN = 12;
let pollTimer = null;
let keyHandler = null;
let showAllMoves = false;

const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body),
                                          headers: { "Content-Type": "application/json" } });

function jobLine(j) {
  if (!j || j.state !== "running") return null;
  const n = (j.done || 0) + (j.skipped || 0) + (j.failed || 0);
  return h("span", { class: "st warn", text: `computing… ${n} of ${j.total}` });
}

async function compute(run, jobs, rerender, stride = null) {
  try {
    await post("/api/compute", stride ? { run, jobs, stride } : { run, jobs });
    toast(stride ? `Started for every ${stride}th checkpoint (CPU)` : "Started in the background (CPU)", 3000);
  } catch (e) { toast(String(e.message || e)); }
  rerender();
}

// Mini policy-change strip: one bar per step, height = TV to the previous one.
function stripSvg(points, { onpick = null, current = null } = {}) {
  const W = 120, H = 22, n = points.length;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "gal-strip");
  if (!n) return svg;
  const bw = W / n;
  points.forEach((p, i) => {
    const r = document.createElementNS(svg.namespaceURI, "rect");
    const v = p.tv == null ? 0 : p.tv;
    r.setAttribute("x", (i * bw + 0.5).toFixed(1));
    r.setAttribute("width", Math.max(1, bw - 1).toFixed(1));
    r.setAttribute("y", (H - 1 - v * (H - 2)).toFixed(1));
    r.setAttribute("height", Math.max(1, v * (H - 2)).toFixed(1));
    r.setAttribute("class", p.step === current ? "on" : "");
    const t = document.createElementNS(svg.namespaceURI, "title");
    t.textContent = p.tv == null ? `step ${p.step}: no decision` : `step ${p.step}: TV ${p.tv.toFixed(3)}`;
    r.append(t);
    if (onpick) r.addEventListener("click", () => onpick(p.step));
    svg.append(r);
  });
  return svg;
}

function boardImg(url, alt) {
  return url ? h("img", { class: "gal-board", src: url, alt, loading: "lazy" })
             : h("div", { class: "meta", text: "No board yet: the gallery job draws it." });
}

// ---- grid -----------------------------------------------------------------------------
function thumb(t, run, set, step) {
  const url = t.board ? "/api/gallery/board?" + qs({ run, set, name: t.name, step, viewer: "omni" }) : null;
  const flags = [];
  if (t.blunder) flags.push(h("span", { class: "st bad", text: "blunder" }));
  if (t.suspect_top) flags.push(h("span", { class: "st warn", text: "suspect top move" }));
  return h("button", { type: "button", class: "gal-thumb", "data-state": t.name,
                       onclick: () => setInView({ gn: t.name }) },
    t.error ? h("div", { class: "empty error", text: t.error })
            : t.missing ? h("div", { class: "meta", text: "not computed at this checkpoint" })
            : boardImg(url, t.name),
    h("div", { class: "gal-name mono", text: t.name }),
    h("div", { class: "gal-badges meta" },
      t.phase ? h("span", { class: "badge", text: t.phase }) : null,
      t.seat_label ? h("span", { text: t.seat_label }) : null,
      t.f_entropy ? h("span", { title: "normalised entropy", text: `H ${t.f_entropy}` }) : null,
      t.f_top_share ? h("span", { title: `top move: ${t.top_label}`, text: `top ${t.f_top_share}` }) : null,
      ...flags),
    stripSvg(t.strip, { current: step }));
}

function setPicker(p, gs) {
  return chipGroup("State set", p.sets.map(s => chip(s.title, { on: s.hash === gs,
    title: s.hash_mismatch ? "this file was edited by hand" : null,
    onclick: () => setInView({ gs: s.hash, gn: null, gk: null }) })));
}

function coverage(p, s, run, rerender) {
  const running = p.job && p.job.state === "running";
  const btn = s.missing && !running ? serverOnly(h("button", { class: "action", text: s.compute_text,
    disabled: !!p.lock || null, title: p.lock ? `another job runs: ${p.lock.cmd}` : "CPU, in the background",
    onclick: () => compute(run, ["gallery"], rerender) })) : null;
  // a cheaper first look: every 4th checkpoint (the same job, --stride)
  const sbtn = s.stride_missing && s.stride_missing < s.missing && !running ? serverOnly(h("button", {
    class: "action", "data-stride": String(s.stride),
    text: `Compute every ${s.stride}th checkpoint (${s.stride_missing})`,
    disabled: !!p.lock || null, title: p.lock ? `another job runs: ${p.lock.cmd}` : "CPU, in the background",
    onclick: () => compute(run, ["gallery"], rerender, s.stride) })) : null;
  return h("p", {}, `${s.computed} of ${s.present} archived checkpoints computed. `, btn, " ", sbtn, " ",
    jobLine(p.job), s.missing ? h("span", { class: "meta" }, " Or: ", h("code", { text: p.command }),
      sbtn ? [" (every 4th: ", h("code", { text: p.stride_command }), ")"] : null) : null);
}

function valueCard(p, run, rerender, keep) {
  const v = p.value;
  const btn = (!v || v.missing) ? serverOnly(h("button", { class: "action",
    text: v ? `Compute ${v.missing} missing` : "Compute value health",
    onclick: () => compute(run, ["value"], rerender) })) : null;
  return h("section", { class: "panel" }, titleRow("Value head on a fixed set", p.help.value, btn),
    chart("/api/figure/gallery/value_health?" + qs({ runs: run }), { key: "value", keep }));
}

async function renderGrid(el, state, run, p, keep, rerender) {
  const s = p.sets.find(x => x.hash === state.gs) || p.sets[0];
  let g;
  try { g = await api("/api/view/gallery/grid?" + qs({ runs: run, set: s.hash, step: state.gk })); }
  catch (e) { return [errorBox(e)]; }
  const order = ["recent", "unstable", "name"].includes(state.go) ? state.go : "recent";
  const byName = Object.fromEntries(g.thumbs.map(t => [t.name, t]));
  const sorted = g.order[order].map(n => byName[n]);
  const out = [h("section", { class: "panel" },
    titleRow(s.title, p.help.sets), setPicker(p, s.hash), coverage(p, s, run, rerender),
    h("div", { class: "cycling-ctrl" },
      chipGroup("Order", [["recent", "changed most recently"], ["unstable", "most unstable"],
                          ["name", "name"]].map(([k, label]) =>
        chip(label, { on: k === order, onclick: () => setInView({ go: k }) }))), tip("gallery.order", "Order"),
      h("span", { class: "meta", text: "Card badges" }), tip("gallery.badges", "the card badges"),
      g.step != null ? h("span", { class: "meta", text: `Checkpoint ${g.step}` }) : null,
      h("span", { class: "meta", text: `Boards: ${p.viewer} view` }), info(p.help.viewer, { label: "About the boards" })),
    g.steps.length ? h("div", { class: "gal-grid" }, ...sorted.map(t => thumb(t, run, s.hash, g.step)))
                   : emptyState({ why: "No checkpoint of this run has gallery results for this set yet.",
                                  next: "Compute them (CPU, in the background).", command: p.command }))];
  if (g.labelled) {
    out.push(h("section", { class: "panel" }, titleRow("Labelled states", p.help.labelled),
      h("p", { class: "meta", text: `${g.labelled.n_scored} labelled states scored at checkpoint ${g.step}` }),
      chart("/api/figure/gallery/labelled?" + qs({ runs: run, set: s.hash }), { key: "labelled", keep })));
  }
  return out;
}

// ---- one state ----------------------------------------------------------------------------
function ticks(block, onpick) {
  const all = [...new Set([...block.steps, ...block.present])].sort((a, b) => a - b);
  const done = new Set(block.steps);
  return h("div", { class: "gal-ticks", role: "group", "aria-label": "checkpoints" },
    ...all.map(s => h("button", { type: "button", class: "gal-tick" + (done.has(s) ? "" : " hollow") +
                                  (s === block.step ? " on" : ""),
      title: done.has(s) ? `step ${s}` : `step ${s}: not computed`, disabled: !done.has(s) || null,
      onclick: () => onpick(s) })));
}

// Moves by probability, each with its fixed colour; long lists fold to the
// top MOVES_SHOWN.
function moveTable(moves) {
  const shown = showAllMoves ? moves : moves.slice(0, MOVES_SHOWN);
  const wrap = h("div", { class: "gal-moves-wrap" }, h("div", { class: "table-scroll" },
    h("table", { class: "data compact gal-moves" },
      h("thead", {}, h("tr", {}, thx("Move", "@gallery.col.move"),
                       thx("Probability", "@gallery.col.prob", { class: "num" }), thx("Head", "@gallery.col.head"))),
      h("tbody", {}, ...shown.map(m => h("tr", { "data-key": m.key },
        h("td", {}, h("span", { class: "swatch", style: `background: ${m.colour}` }), " ", m.label),
        h("td", { class: "num", text: m.f_prob }), h("td", { class: "meta", text: m.head || "" })))))));
  if (moves.length > MOVES_SHOWN) {
    wrap.append(h("button", { class: "small", text: showAllMoves ? `Top ${MOVES_SHOWN}` : `Show all ${moves.length}`,
      onclick: () => { showAllMoves = !showAllMoves; wrap.replaceWith(moveTable(moves)); } }));
  }
  return wrap;
}

function valuesTable(values, help, seatLabel) {
  return h("div", { class: "gal-values" },
    h("h3", { class: "sec-h" }, `Values (as ${seatLabel} sees them) `, tip("gallery.values", "Values")),
    h("table", { class: "data compact" }, h("tbody", {}, ...values.map(v => h("tr", {},
    h("td", { class: "key", text: v.stream }),
    h("td", {}, ...v.seats.map(s => h("span", { class: "gal-seat" },
      h("span", { class: "swatch", style: `background: ${s.colour}` }), ` ${s.label} ${s.f}`))),
    h("td", {}, v.slot0 ? h("span", { class: "badge", title: help, text: "slot 0 only" }) : null))))));
}

function column(block, d, state, viewer, side, ctx) {
  const pick = s => setInView(side === "b" ? { gb: s } : { gk: s });
  const kids = [h("div", { class: "gal-col-head" }, h("strong", { text: block.run }),
                  h("span", { class: "meta", text: block.step != null ? ` · step ${block.step}` : "" }))];
  if (block.missing.length && side !== "b") {
    const n = block.missing.length;
    const running = ctx.job && ctx.job.state === "running";
    kids.push(h("p", { class: "meta" }, `${n} archived checkpoint(s) not computed (hollow). `,
      running ? jobLine(ctx.job) : serverOnly(h("button", { class: "action",
        text: `Compute ${n} missing (~${block.estimate_text} CPU)`, disabled: !!ctx.lock || null,
        title: ctx.lock ? `another job runs: ${ctx.lock.cmd}` : "CPU, in the background",
        onclick: () => compute(block.run, ["gallery"], ctx.rerender) }))));
  }
  kids.push(ticks(block, pick), stripSvg(block.strip, { onpick: pick, current: block.step }));
  if (block.error) { kids.push(errorBox(block.error)); return h("div", { class: "gal-col" }, ...kids); }
  const p = block.payload;
  if (!p) { kids.push(emptyState({ why: "No result for this state yet." })); return h("div", { class: "gal-col" }, ...kids); }
  const url = (block.board_urls || {})[viewer] || block.board_url;
  kids.push(h("div", { class: "gal-card" }, boardImg(url, d.name)),
    h("p", { class: "meta", text: `${p.seat_label} to move · ${p.phase} · ${p.n_legal} legal moves · ` +
      `entropy ${p.f_entropy}` }),
    h("h3", { class: "sec-h" }, "Moves ", tip("gallery.moves", "Moves")), moveTable(p.moves),
    valuesTable(p.values, d.help.slot0, p.seat_label));
  return h("div", { class: "gal-col" }, ...kids);
}

function diffCard(d) {
  const x = d.diff;
  if (!x) return emptyState({ why: "Pick two computed checkpoints to compare." });
  return h("section", { class: "panel" }, titleRow(`A − B: ${d.a.run} step ${d.a.step} vs ${d.b.run} step ${d.b.step}`,
      "@gallery.diff"),
    h("p", { class: "meta", text: `Total variation ${x.tv == null ? "–" : x.tv.toFixed(3)}` }),
    h("div", { class: "gal-card" }, boardImg(x.board_url, "A minus B")),
    h("table", { class: "data compact" }, h("thead", {}, h("tr", {}, ...[["Move", "gallery.col.move"],
      ["A", "gallery.col.a"], ["B", "gallery.col.b"], ["A − B", "gallery.col.a_b"]].map(([t, id], i) =>
      thx(t, "@" + id, { class: i ? "num" : "" })))),
      h("tbody", {}, ...x.moves.slice(0, MOVES_SHOWN).map(m => h("tr", {}, h("td", { text: m.label }),
        h("td", { class: "num", text: m.a.toFixed(3) }), h("td", { class: "num", text: m.b.toFixed(3) }),
        h("td", { class: "num", text: m.f_delta }))))));
}

async function renderState(el, state, ids, run, p, keep, rerender) {
  const s = p.sets.find(x => x.hash === state.gs) || p.sets[0];
  const cctx = { job: p.job, lock: p.lock, rerender };
  const mode = ["single", "side", "diff"].includes(state.gm) ? state.gm : "single";
  const two = ids.length > 1;
  const runs = (mode === "side" || (mode === "diff" && two)) ? [run, ids.find(r => r !== run)] : [run];
  let d;
  try {
    d = await api("/api/view/gallery/state?" + qs({ runs, set: s.hash, name: state.gn, step: state.gk,
                                                    mode: mode === "side" && !two ? "single" : mode, step_b: state.gb }));
  } catch (e) { return [h("p", {}, h("a", { href: "#", onclick: ev => { ev.preventDefault(); setInView({ gn: null }); },
                                            text: "← all states" })), errorBox(e)]; }
  const viewer = (d.a.viewers || []).some(v => v.key === state.gv) ? state.gv : ((d.a.viewers || [])[0] || {}).key;
  const ctrl = h("div", { class: "cycling-ctrl" },
    chipGroup("Mode", [["single", "single"], ["side", "side by side"], ["diff", "A − B"]].map(([k, label]) =>
      chip(label, { on: k === mode, title: k === "side" && !two ? "select a second run in the run bar" : null,
                    onclick: () => setInView({ gm: k, gb: null }) }))), tip("gallery.mode", "Mode"),
    (d.a.viewers || []).length > 1 ? chipGroup("Board", d.a.viewers.map(v => chip(v.label,
      { on: v.key === viewer, onclick: () => setInView({ gv: v.key }) }))) : null,
    info([d.help.viewer, "@gallery.keys"], { label: "About the boards" }));
  const steps = d.a.steps;
  keyHandler = ev => {
    if (el.hidden || !el.isConnected || ["INPUT", "TEXTAREA", "SELECT"].includes((ev.target.tagName || ""))) return;
    if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
    const i = steps.indexOf(d.a.step);
    const j = ev.key === "ArrowLeft" ? i - 1 : i + 1;
    if (j >= 0 && j < steps.length) { ev.preventDefault(); setInView({ gk: steps[j] }); }
  };
  const label = d.labels ? h("p", { class: "meta", text: "Labels: " + Object.entries(d.labels)
    .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.length + " move(s)" : v}`).join(" · ") }) : null;
  const out = [h("p", {}, h("a", { href: "#", onclick: ev => { ev.preventDefault(); setInView({ gn: null, gk: null }); },
                                   text: "← all states" })),
    h("section", { class: "panel" }, titleRow(d.name, d.help.sets), h("p", { class: "meta",
      text: `${d.set.title} · board: ${viewer === "omni" ? "omniscient" : "acting seat's view"}` }), label, ctrl,
      h("div", { class: "gal-cols" }, column(d.a, d, state, viewer, "a", cctx),
        (mode === "side" || mode === "diff") && d.b ? column(d.b, d, state, viewer, "b", cctx) : null))];
  if (mode === "diff") out.push(diffCard(d));
  const q = { runs: run, set: s.hash, name: d.name };
  out.push(h("div", { class: "grid g2" },
    h("section", { class: "panel" }, titleRow("Top moves", "@gallery.top_moves"),
      chart("/api/figure/gallery/top_moves?" + qs(q), { key: "top", keep })),
    h("section", { class: "panel" }, titleRow("Value per seat", "@gallery.value_per_seat"),
      chart("/api/figure/gallery/values?" + qs(q), { key: "values", keep })),
    h("section", { class: "panel" }, titleRow("Entropy", "@gallery.entropy"),
      chart("/api/figure/gallery/entropy?" + qs(q), { key: "entropy", keep }))));
  return out;
}

// ---- page -----------------------------------------------------------------------------
async function render(el, state, shell) {
  const ids = normalizeSelection(state, shell);
  const head = run => h("div", { class: "view-head" }, h("h1", { text: "Gallery" }),
    info("@gallery.about", { label: "About the Gallery" }),
    run ? h("span", { class: "meta", text: `Showing ${run}` }) : null);
  if (!ids.length) {
    el.replaceChildren(head(null), emptyState({ why: "No runs in this scope.", next: "Start a run with bgrl-run." }));
    return;
  }
  const run = focusRun(state, ids);
  if (!el.firstChild) el.replaceChildren(head(run), h("div", { class: "muted", text: "Loading…" }));
  const keep = keepCharts(el);
  const rerender = () => render(el, state, shell);
  let p;
  try { p = await api("/api/view/gallery/sets?" + qs({ runs: run })); }
  catch (e) { el.replaceChildren(head(run), errorBox(e)); return; }
  keyHandler = null;
  let body;
  if (!p.sets.length) {
    const btn = serverOnly(h("button", { class: "action", text: p.sample.text, onclick: async () => {
      try { const r = await post("/api/action/gallery/sample", { run });
            toast(`Saved ${r.n} states`, 4000); } catch (e) { toast(String(e.message || e)); }
      rerender(); } }));
    body = [h("section", { class: "panel" }, titleRow("State sets", p.help.sets),
      emptyState({ why: "This run has no state set yet.", next: "Sample one from its logged games (nothing is sampled until you ask).",
                   command: p.sample_command }), btn), valueCard(p, run, rerender, keep)];
  } else if (state.gn) {
    body = await renderState(el, state, ids, run, p, keep, rerender);
  } else {
    body = [...await renderGrid(el, state, run, p, keep, rerender), valueCard(p, run, rerender, keep)];
  }
  el.replaceChildren(head(run), ...body);
  clearTimeout(pollTimer);
  if (!SNAPSHOT && p.job && p.job.state === "running") {
    pollTimer = setTimeout(async () => { if (el.isConnected && !el.hidden) { await rerender(); reloadCharts(el); } }, POLL_MS);
  }
}

document.addEventListener("keydown", ev => { if (keyHandler) keyHandler(ev); });

export default {
  mount(el, state, shell) { return render(el, state, shell); },
  update(el, state, shell) { return render(el, state, shell); },
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};
