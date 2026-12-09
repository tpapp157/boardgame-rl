// Cycling tab. Everything is computed in Python (bgrl/dash/cycling.py,
// recurrence.py, views/cycling.py); this file lays out the payloads:
// oscillation ranking with sparklines, anchor scores with their instability
// ratio, then the probe records (coverage + compute button, recurrence
// matrix, return ratio, contested states, crossplay). The run comes from the
// shared run bar: the FOCUS run (cr=, marked on its chip) of the selection;
// figures pass the whole selection as hl= so the run keeps its selection
// colour.
import { api, qs, h, chart, keepCharts, emptyState, errorBox, draw,
         reloadCharts, titleRow, info, chip, chipGroup, setInView, serverOnly,
         toast, SNAPSHOT, tip, thx } from "bgrl-dash/lib.js";
import { normalizeSelection, focusRun } from "bgrl-dash/runbar.js";

// "Compute N missing" starts the probe job in the background (POST
// /api/compute) and this page polls its progress.
const POLL_MS = 3000;
const START_WAIT_MS = 180000;     // after a click, poll this long for the job to start and end
let pollTimer = null;
let pending = null;               // {run, t0}: a compute this page started

const TOP = 20;
let ui = { run: null, splits: false, all: false };

// The focus run (runbar.js focusRun): cr= when it is selected, else the first
// selected run; Cycling takes one run.
export { focusRun };

// Inline SVG sparkline; stroke / fill only via CSS classes (theme tokens).
function spark(ys) {
  const pts = (ys || []).map((y, i) => [i, y]).filter(p => p[1] !== null);
  const W = 120, H = 22, P = 2;
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "spark");
  if (pts.length < 2) return svg;
  const n = ys.length - 1 || 1;
  let lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
  if (hi === lo) { hi += 1; lo -= 1; }
  const X = i => P + (W - 2 * P) * i / n;
  const Y = y => H - P - (H - 2 * P) * (y - lo) / (hi - lo);
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("points", pts.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" "));
  svg.append(line);
  const last = pts[pts.length - 1];
  const dot = document.createElementNS(svg.namespaceURI, "circle");
  dot.setAttribute("cx", X(last[0]).toFixed(1)); dot.setAttribute("cy", Y(last[1]).toFixed(1));
  dot.setAttribute("r", "2");
  svg.append(dot);
  return svg;
}

function verdictCell(v) {
  const cls = { oscillating: "serious", "oscillating?": "warn", drifting: "muted",
                "drifting?": "muted" }[v] || "muted";
  return h("span", { class: "st " + cls, text: v });
}

// The ranking: the server orders the rows (findings first, by
// evidence) and numbers them as shown (rank_main without split series,
// rank_all with them); volatility is in the lag-1 tooltip.
function rankingTable(rows, interpret, splits) {
  const head = h("tr", {},
    thx("#", "@common.rank", { class: "num" }), thx("Series", "@cycling.col.series"),
    thx("n", "@cycling.col.n", { class: "num" }),
    thx("lag-1", [interpret.lag1, interpret.volatility].filter(Boolean), { class: "num" }),
    thx("95% CI", "@cycling.col.ci"),
    thx("q", interpret.q || "@cycling.col.q", { class: "num" }),
    thx("Reading", "@cycling.col.reading"),
    thx("Swing", interpret.swing || "@cycling.col.swing", { class: "num" }),
    thx("Range", "@cycling.col.range"), thx("Recent cycles", "@cycling.col.recent"));
  const body = rows.map(r => h("tr", { class: r.finding ? "finding" : "" },
    h("td", { class: "num", text: splits ? r.rank_all : r.rank_main }),
    h("td", { class: r.source === "anchor" ? "key anchor" : "key", title: r.key, text: r.label }),
    h("td", { class: "num", text: r.n }),
    h("td", { class: "num", text: r.f_lag1, title: r.lag1_title || null }),
    h("td", { class: "muted", text: r.f_ci }),
    h("td", { class: "num muted", text: r.f_q || "–", title: r.q_title || null }),
    h("td", { title: r.fdr_note || null }, verdictCell(r.verdict)),
    h("td", { class: "num", text: r.f_swing }),
    h("td", { class: "muted num", text: r.f_range }),
    h("td", {}, spark(r.spark))));
  return h("div", { class: "table-scroll" },
    h("table", { class: "data cycling-rank" }, h("thead", {}, head), h("tbody", {}, body)));
}

// The ordinal reading scale: noise < drift < moves more than noise
// < oscillating, one step darker each; the legend sits above the table.
function levelCell(r) {
  if (r.level == null) return h("span", { class: "muted", text: r.instability_note });
  return h("span", { class: `lvl lvl-${r.level}`, text: r.level_word });
}

function readingLegend(scale) {
  const items = [];
  scale.forEach((s, i) => {
    if (i) items.push(h("span", { class: "meta", "aria-hidden": "true", text: "<" }));
    items.push(h("span", { class: `lvl lvl-${s.level}`, title: s.text, text: s.word }));
  });
  return h("p", { class: "lvl-legend" }, h("span", { class: "meta", text: "Reading scale: " }), ...items,
           " ", tip("cycling.reading_scale", "the reading scale"));
}

// Instability as a mini bar in its unit (× noise SD); the tick marks 1 (noise).
function insBar(r) {
  if (r.ins_bar == null) return "–";
  return h("span", { class: "ins", title: `instability ${r.ins_unit} (bar full at 8)` },
    h("span", { class: "ins-bar", "aria-hidden": "true" },
      h("span", { class: `ins-fill lvl-${r.level ?? 0}`, style: `width: ${(100 * r.ins_bar).toFixed(1)}%` }),
      h("span", { class: "ins-tick", style: `left: ${(100 * r.ins_noise).toFixed(1)}%` })),
    h("span", { class: "ins-num", text: r.ins_unit }),
    // the bar's text alternative: its level and its scale in words
    h("span", { class: "sr-only", text: `; reading ${r.level_word || "none"}; 1 = noise, bar full at 8` }));
}

function anchorTable(rows, interpret) {
  const head = h("tr", {}, thx("Anchor score", "@strength.col.anchor"),
    thx("Instability (× noise SD)", "@cycling.col.instability", { class: "num" }),
    thx("Reading", "@cycling.col.reading"), thx("lag-1", "@cycling.col.lag1", { class: "num" }),
    thx("95% CI", "@cycling.col.ci"),
    thx("q", "@cycling.col.q", { class: "num" }), thx("Trend", "@common.trend"),
    thx("Significant turns", "@cycling.col.turns", { class: "num" }), thx("Recent", "@cycling.col.recent"));
  const body = rows.map(r => h("tr", {},
    h("td", { class: "key", title: r.key, text: r.label }),
    h("td", { class: "num" }, insBar(r)),
    h("td", { title: r.instability_note }, levelCell(r)),
    h("td", { class: "num", text: r.f_lag1 }),
    h("td", { class: "muted", text: r.f_ci }),
    h("td", { class: "num muted", text: r.f_q || "–", title: r.q_title || null }),
    h("td", { text: r.trend || "" }),
    h("td", { class: "num", text: `${r.n_alternating} of ${r.n}` }),
    h("td", {}, spark(r.spark))));
  return h("div", { class: "table-scroll" },
    h("table", { class: "data" }, h("thead", {}, head), h("tbody", {}, body)));
}

async function render(el, state, shell) {
  const ids = normalizeSelection(state, shell);
  if (!ids.length) {
    el.replaceChildren(h("h1", { text: "Cycling" }),
      emptyState({ why: "No runs in this scope.", next: "Start a run with bgrl-run." }));
    return;
  }
  const run = focusRun(state, ids);
  if (ui.run !== run) { ui.run = run; ui.all = false; }
  const hl = ids.length > 1 ? ids : null;            // colours of the selection
  const head = () => h("div", { class: "view-head" },
    h("h1", { text: "Cycling" }),
    info("@cycling.about", { label: "About Cycling" }),
    h("span", { class: "meta", text: `Showing ${run}` }));
  // first visit only: a re-render keeps the old content until the new is ready
  if (!el.firstChild) el.replaceChildren(head(), h("div", { class: "muted", text: "Loading…" }));
  const keep = keepCharts(el);
  let d;
  try {
    d = await api("/api/view/cycling/stats?" + qs({ runs: run }));
  } catch (e) { el.replaceChildren(head(), errorBox(e)); return; }
  const R = d.runs[0];
  const I = d.interpret;
  const kids = [head()];

  // ---- ranking: findings first, the noise-like rest folded ----
  const rows = R.ranking.filter(r => ui.splits || !r.split);
  const found = rows.filter(r => r.finding);
  const rest = rows.filter(r => !r.finding);
  const restShown = ui.all ? rest : rest.slice(0, TOP);
  const wasOpen = !!(el.querySelector("details.cyc-rest") || {}).open;
  const ctrl = h("div", { class: "cycling-ctrl" },
    h("label", { class: "toggle" },
      h("input", { type: "checkbox", checked: ui.splits || null,
        onchange: ev => { ui.splits = ev.target.checked; render(el, state, shell); } }),
      " Per family / split series"));
  const restFold = rest.length ? h("details", { class: "cyc-rest", open: wasOpen || !found.length },
    h("summary", { text: `${rest.length} series look like noise, are constant or too short` }),
    rankingTable(restShown, I, ui.splits),
    rest.length > TOP ? h("button", { text: ui.all ? `Top ${TOP}` : `Show all ${rest.length}`,
      onclick: () => { ui.all = !ui.all; render(el, state, shell); } }) : null) : null;
  kids.push(h("section", { class: "panel" },
    titleRow("Oscillation ranking",
             ["@cycling.ranking", `Lag-1 needs at least ${d.min_points} points, its CI at least ${d.min_ci_points}.`]),
    h("div", { class: "panel-sub", text: `${R.n_cycles} cycles` }),
    ctrl,
    rows.length ? [found.length ? rankingTable(found, I, ui.splits)
                                : h("p", { class: "muted", text: "No series oscillates or drifts." }),
                   restFold]
      : emptyState({ why: "No anchor-score or game_diag series with data yet.",
                     next: "game_diag comes from the game's summarize_round; anchor scores from mini-evals." })));

  // ---- anchor scores ----
  const anchorsPanel = h("section", { class: "panel" },
    titleRow("Anchor scores: instability", "@cycling.anchors"));
  if (R.anchors.length) {
    if (d.reading_scale) anchorsPanel.append(readingLegend(d.reading_scale));
    anchorsPanel.append(anchorTable(R.anchors, I));
  }
  anchorsPanel.append(chart("/api/figure/cycling/anchors?" + qs({ runs: run, hl }),
                            { key: "anchors", keep }));
  kids.push(anchorsPanel);

  // ---- lookback ----
  if (d.lookback && d.lookback.available) {
    kids.push(h("section", { class: "panel" }, titleRow("Lookback", "@cycling.lookback")));
  }

  // ---- probe records ----
  let p = null;
  try { p = await api("/api/view/cycling/probe?" + qs({ runs: run })); }
  catch (e) { kids.push(errorBox(e)); }
  if (p) kids.push(...probeSections(p, state, run, hl, keep, el, shell));
  el.replaceChildren(...kids);
  if (p) schedule(el, state, shell, p);
}

function jobLine(p) {
  const j = p.job || {};
  if (j.state === "running") {
    const n = (j.done || 0) + (j.skipped || 0) + (j.failed || 0);
    return h("span", { class: "st warn", text: `computing… ${n} of ${j.total}` });
  }
  if (j.state === "failed") return h("span", { class: "st bad", text: "the last compute failed: " + (j.error || "") });
  if (j.state === "done_with_errors") return h("span", { class: "st warn",
    text: `the last compute had ${j.failed} failed checkpoint(s): ${(j.errors || []).slice(-1)[0] || ""}` });
  return null;
}

async function startCompute(run, el, state, shell, stride = null) {
  try {
    const body = stride ? { run, jobs: ["probe"], stride } : { run, jobs: ["probe"] };
    const r = await api("/api/compute", { method: "POST", body: JSON.stringify(body),
                                          headers: { "Content-Type": "application/json" } });
    toast(stride ? `Probe job started for every ${stride}th checkpoint (CPU)`
                 : "Probe job started in the background (CPU)", 3000);
    pending = { run, t0: Date.now(), pid: r.pid };
  } catch (e) { toast(String(e.message || e)); }
  render(el, state, shell);
}

function coverageCard(p, state, run, el, shell) {
  const running = p.job && p.job.state === "running";
  const other = p.lock && !running;
  const btn = p.n_missing && !running ? serverOnly(h("button", { class: "action",
    text: `Compute ${p.n_missing} missing`, disabled: !!other || null,
    title: other ? `another job runs: ${p.lock.cmd}` : "probe policies of the missing checkpoints, CPU, in the background",
    onclick: () => startCompute(run, el, state, shell) })) : null;
  // a cheaper first look: every 4th checkpoint (the same job, --stride)
  const sd = p.stride || {};
  const sbtn = sd.n && !running && sd.n < p.n_missing ? serverOnly(h("button", { class: "action",
    "data-stride": String(sd.k), text: `Compute every ${sd.k}th checkpoint (${sd.n})`,
    disabled: !!other || null,
    title: other ? `another job runs: ${p.lock.cmd}`
                 : `probe policies of every ${sd.k}th archived checkpoint that has no record yet, CPU, in the background`,
    onclick: () => startCompute(run, el, state, shell, sd.k) })) : null;
  const set = p.set;
  return h("section", { class: "panel", "data-probe": "coverage" },
    titleRow("Probe records", p.help.coverage),
    h("p", {}, `${p.n_computed} of ${p.n_present} archived checkpoints have probe records`,
      p.pruned_computed ? ` (+${p.pruned_computed} pruned since)` : "", ". ", btn, " ", sbtn, " ",
      jobLine(p)),
    set ? h("p", { class: "meta", text: `Probe set: ${set.n} states` + (set.stratify ? ` stratified by ${set.stratify}` : "") +
      ` from ${set.from}` + (set.own ? " (the run's own probe/)" : " (dashboard store)") })
        : h("p", { class: "meta", text: "No probe set yet: the first compute builds one from the run's newest shard." }),
    p.n_missing ? h("p", { class: "meta" }, "Or from a shell: ", h("code", { text: p.command }),
      sbtn ? [" (every 4th: ", h("code", { text: sd.command }), ")"] : null) : null);
}

function probeSections(p, state, run, hl, keep, el, shell) {
  const out = [coverageCard(p, state, run, el, shell)];
  if (p.probe_empty) {
    // no records yet -> ONE empty state for all probe panels (the command
    // and the Compute buttons are in the card above)
    out.push(h("section", { class: "panel", "data-probe": "empty" },
      titleRow("Recurrence, return ratio and contested states", "@cycling.probe_charts"),
      emptyState({ why: p.probe_empty.why, next: p.probe_empty.next })));
  } else out.push(...probeCharts(p, state, run, hl, keep));
  return out.concat(probeTail(p, run));
}

function probeCharts(p, state, run, hl, keep) {
  const out = [];
  const metric = p.metrics.includes(state.cm) ? state.cm : "tv";
  const phase = p.phases.includes(state.cp) ? state.cp : "all";
  const ctrl = h("div", { class: "cycling-ctrl" },
    chipGroup("Distance", p.metrics.map(m => chip(m.toUpperCase(), { on: m === metric,
      onclick: () => setInView({ cm: m }) }))), info(p.help.metric),
    p.phases.length > 1 ? chipGroup("Phase", ["all", ...p.phases].map(ph => chip(ph, { on: ph === phase,
      onclick: () => setInView({ cp: ph }) }))) : null,
    p.phases.length > 1 ? tip("cycling.phase", "Phase") : null);
  out.push(h("section", { class: "panel" }, titleRow("Recurrence matrix", p.help.recurrence), ctrl,
    chart("/api/figure/cycling/recurrence?" + qs({ runs: run, hl, metric, phase }), { key: "recurrence", keep })));
  const rr = p.return_ratio;
  out.push(h("section", { class: "panel" }, titleRow("Return ratio", p.help.return_ratio),
    rr ? h("p", {}, "Latest ", h("strong", { text: rr.latest }), ` (${rr.word}) at step ${rr.step}; ` +
      `median of the last 5: ${rr.median5}; ${rr.n} points at stride ${rr.stride}.`) : null,
    chart("/api/figure/cycling/return_ratio?" + qs({ runs: run, hl, phase }), { key: "return", keep })));
  return out;
}

function probeTail(p, run) {
  const out = [];
  const c = p.contested;
  if (c && c.items.length) {
    const freeze = serverOnly(h("button", { class: "action", text: "Freeze for the Gallery",
      title: "Save these states as a fixed set (the Gallery shows each checkpoint's policy on them)",
      onclick: async () => {
        try {
          const r = await api("/api/action/cycling/freeze_contested", { method: "POST",
            body: JSON.stringify({ run }), headers: { "Content-Type": "application/json" } });
          toast(r.created ? `Saved ${r.n} states: ${r.path}` : `Already saved: ${r.path}`, 6000);
        } catch (e) { toast(String(e.message || e)); }
      } }));
    out.push(h("section", { class: "panel" }, titleRow("Contested states", p.help.contested, freeze),
      h("p", { class: "meta", text: `Over checkpoints ${c.steps_text} (${c.steps.length}); mean max-TV ${c.mean_tv}.` }),
      h("div", { class: "table-scroll" }, h("table", { class: "data compact contested-table" },
        h("thead", {}, h("tr", {}, ...[["#", "common.rank"], ["Phase", "cycling.col.phase"],
          ["Max TV", "cycling.col.max_tv"], ["Between", "cycling.col.between"],
          ["Logged at", "cycling.col.logged_at"], ["Family", "cycling.col.family"]].map(([t, id], i) =>
          thx(t, "@" + id, { class: [0, 2].includes(i) ? "num" : "" })))),
        h("tbody", {}, ...c.items.map((it, i) => h("tr", {},
          h("td", { class: "num", text: i + 1 }), h("td", { text: it.phase }),
          h("td", { class: "num", text: it.tv_text }), h("td", { class: "mono", text: it.between_text }),
          h("td", { class: "meta", text: it.source }), h("td", { class: "meta", text: it.family }))))))));
  }
  if (p.crossplay && p.crossplay.length) {
    const xp = p.crossplay;
    const withFig = xp.find(x => x.fig);
    const figEl = withFig ? h("div", { class: "chart", "data-key": "crossplay" }) : null;
    if (figEl) queueMicrotask(() => draw(figEl, withFig.fig));
    out.push(h("section", { class: "panel" }, titleRow("Crossplay", "@cycling.crossplay"),
      h("ul", { class: "meta" }, ...xp.map(x => h("li", {},
        h("a", { href: "#" + qs({ v: "studies", st: x.id }), class: "mono", text: x.name }), ` · ${x.state}`))),
      withFig && withFig.audit ? h("p", { class: "meta",
        text: `${withFig.audit.observed} of ${withFig.audit.triangles} triangles are 3-cycles (null ${withFig.audit.null}, p = ${withFig.audit.p}).` }) : null,
      figEl));
  }
  return out;
}

// Poll while a job runs, and after "Compute" until the job WE started has
// ended (the detached process may not have written its status yet when the
// page first re-renders).
function waiting(p) {
  const j = p.job || {};
  if (j.state === "running") return true;
  if (!pending || pending.run !== p.run) return false;
  if (Date.now() - pending.t0 > START_WAIT_MS) { pending = null; return false; }
  // the status of THE process this page started (its pid came back from the POST)
  const ended = ["done", "done_with_errors", "failed"].includes(j.state) && j.pid === pending.pid;
  if (ended) { pending = null; return false; }
  return true;
}

function schedule(el, state, shell, p) {
  clearTimeout(pollTimer);
  if (SNAPSHOT || !waiting(p)) return;
  pollTimer = setTimeout(async () => {
    if (!el.isConnected || el.hidden) return;
    await render(el, state, shell);
    reloadCharts(el);
  }, POLL_MS);
}


export default {
  mount(el, state, shell) { return render(el, state, shell); },
  update(el, state, shell) { return render(el, state, shell); },
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};
