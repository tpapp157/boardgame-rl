// Strength view: the drill-down of strength. Refit (default) or as-of Elo per
// run, the per-N anchor-score panels, and vs-previous / coop when the run's
// outcome has them. What applies, the titles and the help text come from
// bgrl/dash/views/strength.py.
import { api, h, chart, keepCharts, qs, emptyState, errorBox, setInView, draw, writeState,
         reloadCharts, titleRow, chip, chipGroup, info, tip, thx } from "bgrl-dash/lib.js";
import { pickRuns, xToggle, xRange, xRangeOf } from "bgrl-dash/views/health.js";

// a run's column: its name (no info: the run bar explains runs) or "Now"
function runHead(r, many) {
  return many ? h("th", { class: "num", text: r, "data-nohelp": "" })
              : thx("Now", "@strength.col.now", { class: "num" });
}

// The summary table above the anchor grid: per series, per run the
// current value, CI, a significant trend and the instability ratio.
function anchorTable(rows, runs) {
  if (!rows.length) return null;
  const many = runs.length > 1;
  const head = h("tr", {}, thx("Anchor score", "@strength.col.anchor"), thx("Design", "@common.design"),
    ...runs.flatMap(r => [
      runHead(r, many),
      thx("Recent trend", "@strength.col.recent_trend"),
      thx("Instability", "@strength.col.instability", { class: "num" })]));
  const body = rows.map(row => h("tr", { class: row.saturated ? "saturated" : "" },
    h("td", { text: row.label }), h("td", { class: "muted", text: row.design }),
    ...runs.flatMap(r => {
      const c = row.runs[r];
      if (!c) return [h("td", { class: "num muted", text: "–" }), h("td", {}), h("td", {})];
      return [h("td", { class: "num" }, c.text, c.ci ? h("span", { class: "ci", text: " " + c.ci }) : null,
                c.note ? h("span", { class: "meta", text: " · " + c.note }) : null),
              h("td", {}, c.trend,
                c.trend_all && c.trend_all !== "unknown"
                  ? h("span", { class: "meta", text: ` (whole run: ${c.trend_all})` }) : null,
                c.drawdown ? h("div", { class: "st warn drawdown", title: c.drawdown.title || "",
                                        text: c.drawdown.text }) : null),
              h("td", { class: "num", text: c.instability || "–" })];
    })));
  return h("div", { class: "table-scroll anchor-table" },
    h("table", { class: "data" }, h("thead", {}, head), h("tbody", {}, ...body)));
}

// The latest anchor scores as a dot plot first (rows = anchor x N, one dot +
// CI per run), the full table behind a disclosure (sa=1 in the hash keeps it
// open).
function anchorSummary(s, runs, state) {
  const table = anchorTable(s.anchor_table || [], runs);
  if (!table) return [];
  const out = [];
  if (s.anchor_dots) {
    const el = h("div", { class: "chart anchor-dots", "data-key": "anchor-dots" });
    queueMicrotask(() => draw(el, s.anchor_dots));
    out.push(el);
  }
  const d = h("details", { class: "anchor-table-fold", open: state.sa === "1" || !s.anchor_dots || null },
    h("summary", { text: `Full table: value, CI, recent trend and instability per run (${(s.anchor_table || []).length} rows)` }),
    table);
  d.addEventListener("toggle", () => writeState({ sa: d.open ? "1" : "" }, { replace: true }));
  out.push(d);
  return out;
}

// Per game role, per run: the latest score, CI, the role's fair share and a significant recent trend (folded; the chart comes first).
function roleTable(rows, runs) {
  if (!rows.length) return null;
  const many = runs.length > 1;
  const head = h("tr", {}, thx("Role · bot · N", "@strength.col.role"),
    ...runs.flatMap(r => [runHead(r, many), thx("Fair", "@strength.col.fair", { class: "num" }),
                          thx("Trend", "@common.trend")]));
  const body = rows.map(row => h("tr", {}, h("td", { text: row.label }),
    ...runs.flatMap(r => {
      const c = row.runs[r];
      if (!c) return [h("td", { class: "num muted", text: "–" }), h("td", {}), h("td", {})];
      return [h("td", { class: "num" }, c.text, c.ci ? h("span", { class: "ci", text: " " + c.ci }) : null),
              h("td", { class: "num muted", text: c.fair_text,
                        title: c.fair_from === "self-play" ? "the role's self-play share × N"
                                                           : "no per-role self-play logged: 1.0" }),
              h("td", {}, c.arrow, c.drawdown ? h("span", { class: "st warn", text: " down from peak" }) : null)];
    })));
  return h("details", { class: "role-table-fold" },
    h("summary", { text: `Table: latest score per role (${rows.length} rows)` }),
    h("div", { class: "table-scroll" },
      h("table", { class: "data compact" }, h("thead", {}, head), h("tbody", {}, ...body))));
}

function modeToggle(mode) {
  const g = chipGroup("Elo", [
    chip("Latest refit", { on: mode === "refit",
      onclick: () => setInView({ v: "strength", elo: "refit" }) }),
    chip("As estimated then", { on: mode === "asof",
      onclick: () => setInView({ v: "strength", elo: "asof" }) })]);
  g.append(tip("strength.elo_mode", "the Elo modes"));
  return g;
}

async function render(el, state, shell) {
  const runs = pickRuns(state, shell);
  const mode = state.elo === "asof" ? "asof" : "refit";
  if (!runs.length) {
    el.replaceChildren(h("h1", { text: "Strength" }), emptyState({
      why: "No runs in this game package yet.", command: "bgrl-run <run file>" }));
    return;
  }
  let s;
  try {
    s = await api("/api/view/strength/summary?" + qs({ runs }));
  } catch (e) {
    el.replaceChildren(h("h1", { text: "Strength" }), errorBox(e));
    return;
  }
  const q = p => qs({ runs, x: state.x, xr: xRangeOf(state), ...p });
  const keep = keepCharts(el);
  const sec = (key, title, help, sub, url, ...extra) => h("section", { class: "panel" },
    titleRow(title, help),
    sub ? h("div", { class: "panel-sub", text: sub }) : null, ...extra,
    chart(url, { cls: "chart strength-chart", key, keep }));
  const parts = [];
  parts.push(sec("elo", mode === "refit" ? "Elo, latest refit" : "Elo, as estimated then",
                 [s.help[mode], s.help.dots],
                 null, "/api/figure/strength/elo?" + q({ mode })));
  if (s.panels.includes("anchors") || !s.panels.length) {
    parts.push(sec("anchors", "Anchor scores per table size",
                   "@strength.anchors",
                   // the design string the grid's rows share, said once
                   (s.anchor_grid && s.anchor_grid.header) || null,
                   "/api/figure/strength/anchors?" + q({}),
                   ...anchorSummary(s, runs, state),
                   (s.saturated || []).length ? h("p", { class: "note saturated" },
                     h("span", { class: "meta", text: "At ceiling (not charted): " }),
                     s.saturated.map(n => n.text.replace(" in every run", "")).join("; ") + ".")
                     : null));
  }
  if (s.panels.includes("roles")) {
    // per game role (GameModule.role_of); only games with roles
    parts.push(sec("roles", "Anchor scores per role", s.help.roles,
                   "Columns: role; rows: bot and table size N. Dotted: the role's fair share.",
                   "/api/figure/strength/roles?" + q({}), roleTable(s.role_table || [], runs)));
  }
  if (s.panels.includes("context_gap")) {
    // clones vs bot minus learner among bots, per N
    parts.push(sec("context_gap", "Context gap: clones vs bot − learner among bots",
                   s.help.context_gap, null, "/api/figure/strength/context_gap?" + q({})));
  }
  if (s.panels.includes("vs_prev")) {
    // N > 2 from the mini ledgers' {newest: N-1, previous: 1}
    // games; 2-seat runs as logged
    parts.push(sec("vs_prev", "Score vs the previous checkpoint", "@strength.vs_prev",
                   s.runs.flatMap(r => Object.entries(r.vs_prev_n || {}).filter(([, t]) => t)
                     .map(([n, t]) => `${r.run} ${n}: ${t}`)).join("; ") || null,
                   "/api/figure/strength/vs_prev?" + q({}),
                   // the N > 2 scores the mini-eval logged are in another unit
                   s.runs.some(r => (r.vs_prev_rank || []).length)
                     ? h("div", { class: "note" }, "Rank score: 0.5 = even. ",
                         info("@strength.vs_prev_rank")) : null));
  }
  if (s.panels.includes("coop")) {
    parts.push(sec("coop", "Mean primary return",
                   "@strength.coop",
                   null, "/api/figure/strength/coop?" + q({})));
  }
  const pooled = s.runs.filter(r => r.pooled_over_n);
  el.replaceChildren(
    h("div", { class: "view-head" }, h("h1", { text: "Strength" }),
      modeToggle(mode), xToggle(state, "strength"), xRange(state)),
    // (replaceChildren turns a null into the text "null": spread instead)
    ...(pooled.length ? [h("div", { class: "note" },
      `Elo pooled over table sizes: ${pooled.map(r => `${r.run} (N = ${r.ns.join(", ")})`).join("; ")}. `,
      info("@strength.pooled"))] : []),
    ...parts);
}

export default {
  mount: render,
  update: render,
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};
