// Compare. Everything is decided in bgrl/dash/views/compare.py; this lays it
// out top to bottom:
//   what differs (facets, lineage, code, descriptions, seed note), the verdict
//   as ONE runs x runs matrix (cell = class glyph + headline delta with CI;
//   a click opens the pair's tables below it, cp=a|b), the matched-budget table
//   (budget chips, b=step|games|hours; median + IQR of 5 cycles, value at B,
//   best so far at B; a fork before B collapses into one line), and the Health
//   charts of the runs on one step axis.
// "Fit" on a cell starts the background fits of the unfitted studies that seat
// both runs (POST /api/action/studies/fit: queued, one at a time); the page
// re-reads itself while they run.
// The runs are the run bar's selection (2-4; Runs -> tick -> Compare).
import { api, h, qs, chart, keepCharts, reloadCharts, emptyState, errorBox, setInView,
         writeState, readState, titleRow, chip, chipGroup, toast, SNAPSHOT, tip, thx, info } from "bgrl-dash/lib.js";
import { pickRuns, xRange, xRangeOf } from "bgrl-dash/views/health.js";

const POLL_MS = 3000;
let pollTimer = null;
const started = new Set();

function card(title, help, ...body) {
  return h("section", { class: "panel" }, titleRow(title, help), ...body);
}

function table(head, rows, cls = "data compact") {
  return h("div", { class: "table-wrap table-scroll" }, h("table", { class: cls },
    // [text, class, help id]: a column with an id gets its info icon;
    // run-name and empty headers need none
    h("thead", {}, h("tr", {}, ...head.map(([t, c, id]) => id ? thx(t, "@" + id, { class: c || "" })
      : h("th", { class: c || "", text: t, "data-nohelp": "" })))),
    h("tbody", {}, ...rows)));
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied", 2000); }
  catch (e) { toast("Copy failed: select the text instead"); }
}

function differsCard(p) {
  const d = p.differs, runs = p.runs;
  const rows = [];
  let group = null;
  for (const f of d.facets) {
    if (f.group_label !== group) {
      group = f.group_label;
      // an icon on the group names that do not explain themselves
      const gh = (d.group_help || {})[group];
      rows.push(h("tr", { class: "group-row" }, h("th", { colspan: runs.length + 1 }, group,
        gh ? info(gh, { label: "About " + group }) : null)));
    }
    rows.push(h("tr", {}, h("td", { class: "mono", text: f.label }),
      ...runs.map(r => h("td", { class: "mono wrap", text: f.values[r] + (f.changed && f.changed[r] ? " *" : ""),
                                 title: f.changed && f.changed[r] ? "changed during the run" : null }))));
  }
  rows.push(h("tr", { class: "group-row" }, h("th", { colspan: runs.length + 1 }, "Lineage and code",
    tip("compare.group.lineage", "Lineage and code"))));
  rows.push(h("tr", {}, h("td", { text: "lineage" }),
    ...d.lineage.map(l => h("td", { class: "wrap", text: l.text }))));
  for (const c of d.code) {
    rows.push(h("tr", { class: c.differs ? "differs" : "" }, h("td", { text: `${c.part} code` }),
      ...runs.map(r => h("td", { class: "mono", text: c.values[r] }))));
  }
  if (Object.keys(d.docs).length) {
    rows.push(h("tr", {}, h("td", { text: "description" }),
      ...runs.map(r => h("td", { class: "wrap meta", text: d.docs[r] || "–" }))));
  }
  return card("What differs", p.help.differs,
    d.single_seed ? h("p", { class: "note", text: "Single seed: " + d.single_seed + "." }) : null,
    p.units.some(u => u.group) ? h("p", { class: "meta", text: "Seed groups: " +
      p.units.filter(u => u.group).map(u => `${u.label} (${u.runs.join(", ")})`).join("; ") }) : null,
    d.facets.length ? null : h("p", { class: "meta", text: "No configuration key differs (only seeds)." }),
    table([["", ""], ...runs.map(r => [r, ""])], rows, "data compact differs-table"));
}

// ---- fits of unfitted studies -------------------------------------------------------
async function startFits(ids, el, shell) {
  if (SNAPSHOT) return;
  let n = 0;
  for (const id of ids) {
    if (started.has(id)) continue;
    started.add(id);
    try {
      await api("/api/action/studies/fit", { method: "POST", body: JSON.stringify({ id }),
                                             headers: { "Content-Type": "application/json" } });
      n++;
    } catch (e) { toast(String(e.message || e)); }
  }
  if (n) toast(`${n} fit${n === 1 ? "" : "s"} started in the background (one at a time)`, 4000);
  schedule(el, shell, true);
}

function fitButton(ids, el, shell) {
  if (SNAPSHOT || !ids || !ids.length) return null;
  return h("button", { type: "button", class: "small fit-unfitted", text: "Fit",
    title: "Fit these studies in the background (Studies fits, one at a time)",
    onclick: ev => { ev.stopPropagation(); ev.target.disabled = true; startFits(ids, el, shell); } });
}

function schedule(el, shell, force = false) {
  clearTimeout(pollTimer);
  if (SNAPSHOT || !force) return;
  pollTimer = setTimeout(() => {
    const s = readState();
    if (s.v === "compare" && el.isConnected && !el.hidden) render(el, s, shell);
  }, POLL_MS);
}

// ---- the verdict matrix ---------------------------------------------------------------
function glyph(c) {
  return h("span", { class: "cls-glyph cls-" + c.cls, text: c.glyph, title: c.word, "aria-label": c.word });
}

function matrixCell(v, el, shell, onOpen) {
  const c = v.cell;
  const kids = [h("div", { class: "cell-top" }, glyph(c),
    c.head ? h("span", { class: "cell-head num" + (c.head.sig ? " strong" : ""), text: c.head.text }) :
      h("span", { class: "meta", text: c.note || "" }))];
  if (c.head) kids.push(h("div", { class: "meta cell-basis", text: c.head.basis }));
  if (c.cls === "H2H" && !(v.studies && v.studies.length) && !c.unfitted) {
    kids.push(h("div", { class: "meta cell-basis", text: "no study holds both: commands inside" }));
  }
  if (c.unfitted) {
    kids.push(h("div", { class: "cell-unfitted" + (c.unfitted.fitting ? " fitting" : "") },
      h("span", { text: c.unfitted.text + (c.unfitted.fitting ? ": fitting…" : ": ") }),
      c.unfitted.fitting ? null : fitButton(c.unfitted.fit_ids, el, shell)));
  }
  if (c.context) {
    kids.push(h("div", { class: "meta cell-context" + (c.context.heterogeneous ? " het" : ""),
                         text: c.context.text }));
  }
  return h("td", { class: "cell", "data-pair": `${v.a}|${v.b}`, "data-cls": c.cls, tabindex: 0,
    title: `${v.a} − ${v.b}: ${c.word}. Click for the tables.`,
    onclick: () => onOpen(v), onkeydown: ev => { if (ev.key === "Enter") onOpen(v); } }, ...kids);
}

function verdictCard(p, state, el, shell) {
  const runs = p.matrix.runs;
  const by = new Map(p.verdict.map(v => [`${v.a}|${v.b}`, v]));
  const detail = h("div", { class: "pair-detail-slot" });
  const open = (v, write = true) => {
    for (const td of el.querySelectorAll(".verdict-matrix td.cell")) {
      td.classList.toggle("open", td.dataset.pair === `${v.a}|${v.b}` && !td.classList.contains("open"));
    }
    const isOpen = el.querySelector(`.verdict-matrix td.cell.open`);
    detail.replaceChildren(isOpen ? pairDetail(v, p, el, shell) : "");
    if (write) writeState({ cp: isOpen ? `${v.a}|${v.b}` : "" }, { replace: true });
  };
  const head = h("tr", {}, thx("row − column", "@compare.corner", { class: "corner" }),
    ...runs.slice(1).map(r => h("th", { class: "run", text: r, "data-nohelp": "" })));
  const rows = runs.slice(0, -1).map((a, i) => h("tr", {}, h("th", { class: "run", text: a }),
    ...runs.slice(1).map((b, j) => {
      const v = j + 1 > i ? by.get(`${a}|${b}`) : null;
      return v ? matrixCell(v, el, shell, open) : h("td", { class: "blank" });
    })));
  const legend = h("p", { class: "meta matrix-legend" },
    ...p.matrix.legend.flatMap(l => [glyph(l), ` ${l.word}  `]),
    ` · ${p.matrix.sign} · ${p.matrix.bold}.`);
  const sec = card("Verdict", [p.help.verdict, p.help.glyphs].filter(Boolean), legend,
    h("div", { class: "table-wrap table-scroll" },
      h("table", { class: "verdict-matrix" }, h("thead", {}, head), h("tbody", {}, ...rows))),
    detail,
    p.rules_declared ? h("p", { class: "meta", text: "Rules as declared by the game (GameHooks.dash rules)." })
      : h("p", { class: "meta", text: "Rules are compared as undeclared (every spec parameter counts as a rule) until the game declares them." }));
  const want = state.cp && by.get(state.cp);
  if (want) queueMicrotask(() => open(want, false));
  return sec;
}

// ---- one pair's tables (opened from its matrix cell) ---------------------------------------
function h2hTable(v) {
  const rows = [];
  for (const s of v.studies) {
    for (const b of s.by_n) {
      rows.push(h("tr", {},
        h("td", {}, h("a", { href: "#" + qs({ v: "studies", st: s.id }), text: s.label }),
          s.state !== "fresh" ? h("span", { class: "meta", text: " · fit not current" }) : null),
        h("td", { class: "num", text: `${b.n}p` }),
        h("td", { class: "num" + (b.best.sig ? " strong" : ""), text: b.best.text,
                  title: `${b.best.a} vs ${b.best.b}` }),
        h("td", { class: "num" + (b.latest.sig ? " strong" : ""), text: b.latest.text,
                  title: `${b.latest.a.join(", ")} vs ${b.latest.b.join(", ")}` }),
        h("td", { class: "meta wrap", text: s.context ? s.context.text : "–" }),
        h("td", { class: "meta", text: b.same_component ? "" : "not connected: Elo not comparable" })));
    }
  }
  return table([["Study", "", "compare.col.study"], ["N", "num", "common.n"],
                [`Best vs best, d(Elo) ${v.a} − ${v.b}`, "num", "compare.col.best"],
                [`Latest median, d(Elo)`, "num", "compare.col.latest"],
                ["Context test", "", "compare.col.context"], ["", ""]], rows);
}

function anchorTable(v) {
  return table([["Anchor", "", "compare.col.anchor"], ["N", "num", "common.n"],
                ["Design", "", "common.design"], [v.a, "num"], [v.b, "num"],
                [`${v.a} − ${v.b}`, "num", "compare.col.diff"]],
    v.anchor.map(a => h("tr", { class: a.matched ? "" : "muted" },
      h("td", { class: "mono", text: a.anchor }), h("td", { class: "num", text: a.n }),
      h("td", { class: "meta", text: a.design }),
      h("td", { class: "num" }, a.a.text, h("span", { class: "meta", text: ` @ ${a.a.step_text}` })),
      h("td", { class: "num" }, a.b.text, h("span", { class: "meta", text: ` @ ${a.b.step_text}` })),
      h("td", { class: "num" + (a.diff.sig ? " strong" : ""), text: a.diff.text,
                title: a.matched ? null : "no common step: each run's nearest point" }))));
}

function commandsBlock(v) {
  const cmds = v.commands || [];
  if (!cmds.length) return null;
  const all = cmds.flatMap(c => c.lines).join("\n");
  return h("div", { class: "pair-cmds" },
    h("p", { class: "meta" }, `Play them in every table composition (latest checkpoints, ~${cmds[0].per_pair} ` +
      "games in all per table size; the dashboard never runs these) ",
      h("button", { type: "button", class: "small", text: "Copy", onclick: () => copy(all) })),
    ...cmds.flatMap(c => c.contexts.length ? [h("p", { class: "meta", text:
      `${c.n}p compositions with a repeated run: ${c.contexts.join("; ")}.` })] : []),
    h("pre", { class: "cmd", text: all }));
}

function pairDetail(v, p, el, shell) {
  const parts = [h("div", { class: "panel-sub" }, h("strong", { text: `${v.a} vs ${v.b}` }), " ",
    glyph(v.cell), h("span", { text: " " + v.cell.word }), h("span", { class: "meta", text: " · " + v.reason }))];
  if (v.cls === "NONE") {
    parts.push(h("p", {}, h("strong", { text: "Strength not comparable across rulesets." }),
      h("span", { class: "meta", text: " " + v.detail + "." })));
  } else if (v.cls !== "REPLICATE") {
    if (v.cls === "H2H" && v.studies && v.studies.length) parts.push(h2hTable(v));
    if (v.unfitted) {
      const u = v.unfitted;
      parts.push(h("p", { class: "cell-unfitted" + (u.fitting ? " fitting" : "") },
        h("span", { text: u.text + ": " }),
        h("span", { class: "meta", text: [...u.studies, ...u.pools].map(x => x.label + (x.state === "fitting" ?
          ` (${x.text || "fitting"})` : "")).join(", ") + " " }),
        u.fitting ? h("span", { class: "meta", text: "fitting…" }) : fitButton(u.fit_ids, el, shell)));
    }
    if (v.empty && !v.unfitted) parts.push(emptyState(v.empty));   // the unfitted line says it
    if (v.cls === "H2H") parts.push(commandsBlock(v));
    if (v.anchor && v.anchor.length) {
      parts.push(h("p", { class: "meta", text: (v.cls === "H2H" ? "Also against shared bots" :
        "Scores against the bots both runs were scored against") +
        (v.anchor.some(a => !a.matched) ? " (greyed rows: no common step, each run's nearest point)" : "") + ":" }),
        anchorTable(v));
    }
    parts.push(h("p", { class: "meta", text: p.help.h2h_bold || "Bold: the 95% CI of the difference excludes 0." }));
  } else {
    parts.push(h("p", { class: "meta", text: v.reason + "." }));
  }
  return h("div", { class: "verdict-pair pair-detail", "data-pair": `${v.a}|${v.b}`, "data-cls": v.cls }, ...parts);
}

// ---- matched budget -------------------------------------------------------------------
function matchedCard(p, state) {
  const m = p.matched, units = p.units;
  const coll = m.collapsed || {};
  const b = state.b || "step";
  const chips = chipGroup("Budget", p.budgets.map(x => chip(x.label, { on: x.id === b,
    onclick: () => setInView({ b: x.id }) })));
  chips.append(tip("compare.budget", "Budget"));
  const cols = u => coll[u.id] ? 1 : 5;
  const width = 2 + units.reduce((s, u) => s + cols(u), 0);
  const rows = [];
  let area = null;
  for (const r of m.rows) {
    if (r.area !== area) {
      area = r.area;
      // a Health area and its charts carry the same icons as on Health
      rows.push(h("tr", { class: "group-row" }, h("th", { colspan: width }, r.area_title,
        tip("health.area." + r.area, r.area_title))));
    }
    rows.push(h("tr", {}, h("td", {}, r.metric, r.help ? info(r.help, { label: "About " + r.metric }) : null),
      h("td", { class: "meta", text: r.level }),
      ...r.cells.flatMap((c, i) => coll[units[i].id] ?
        [h("td", { class: "num u-first", text: c.latest, title: c.latest_at ? `latest, at ${c.latest_at}` : null })] :
        [h("td", { class: "num u-first" }, c.at, c.spread ? h("span", { class: "meta spread", text: " " + c.spread }) : null),
         h("td", { class: "num", text: c.value }),
         h("td", { class: "num", text: c.best }),
         h("td", { class: "num meta", text: c.delta || "" }),
         h("td", { class: "num muted", text: c.latest, title: c.latest_at ? `latest, at ${c.latest_at}` : null })])));
  }
  const top = h("tr", {}, h("th", { colspan: 2, text: "", "data-nohelp": "" }),
    ...units.map(u => h("th", { colspan: cols(u), class: "unit-head" + (coll[u.id] ? " collapsed wrap" : ""),
      "data-nohelp": "", text: coll[u.id] ? `${u.label} · ${coll[u.id]}` : u.label })));
  const sub = h("tr", {}, thx("Metric", "@compare.col.metric"), h("th", { text: "", "data-nohelp": "" }),
    ...units.flatMap(u => coll[u.id] ? [thx("latest", "@compare.col.latest_value", { class: "num u-first" })] :
      [thx(`@ ${m.at_text} (median of ${m.window}, IQR)`, "@compare.col.at_b", { class: "num u-first" }),
       thx("value at B", "@compare.col.value_b", { class: "num" }),
       thx("best so far", "@compare.col.best_b", { class: "num" }),
       thx("Δ", "@compare.col.delta", { class: "num" }),
       thx("latest", "@compare.col.latest_value", { class: "num" })]));
  return card("Matched budget", p.help.matched, h("div", { class: "cycling-ctrl" }, chips),
    ...m.notes.map(n => h("p", { class: "note", text: n.charAt(0).toUpperCase() + n.slice(1) + "." })),
    m.rows.length ? h("div", { class: "table-wrap table-scroll matched-scroll" },
      h("table", { class: "data compact matched-table" }, h("thead", {}, top, sub), h("tbody", {}, ...rows)))
      : emptyState({ why: "No Health metric is logged by these runs yet." }));
}

// The Health charts are ~2,000 px for 4 runs at 1920: folded by default so the
// page stays one screenful of verdict; hs=1 keeps them open. Charts
// inside a closed <details> are not fetched (lazy chart loading).
function healthCard(p, state, runs, keep) {
  const det = h("details", { class: "cmp-health", open: state.hs === "1" },
    h("summary", { text: `Show the Health charts of these runs (${p.multiples.map(m => m.title).join(", ")})` }),
    h("div", { class: "cycling-ctrl" }, xRange(state)),
    h("div", { class: "cmp-multiples" }, ...p.multiples.map(m => h("div", {},
      h("h3", { class: "panel-sub" }, m.title, " ", tip("health.area." + m.cell, m.title)),
      chart("/api/figure/health/" + m.cell + "?" + qs({ runs, x: "step", xr: xRangeOf(state) }),
            { cls: "chart health-chart", key: "cmp:" + m.cell, keep })))));
  det.addEventListener("toggle", () => writeState({ hs: det.open ? "1" : "" }, { replace: true }));
  return card("Health over steps", p.help.multiples, det);
}

async function render(el, state, shell) {
  clearTimeout(pollTimer);
  const runs = pickRuns(state, shell);
  // the open pair (cp=a|b) closes when one of its runs leaves the selection
  if (state.cp && !state.cp.split("|").every(r => runs.includes(r))) {
    state = { ...state, cp: "" };
    writeState({ cp: "" }, { replace: true });
  }
  if (runs.length < 2) {
    el.replaceChildren(h("h1", { text: "Compare" }), emptyState({
      why: "Compare needs 2 to 4 runs.",
      next: "Add runs in the run bar above (or tick them in the Runs table)." }));
    return;
  }
  let p;
  try { p = await api("/api/view/compare/page?" + qs({ runs, b: state.b || "" })); }
  catch (e) { el.replaceChildren(h("h1", { text: "Compare" }), errorBox(e)); return; }
  const keep = keepCharts(el);
  el.replaceChildren(
    h("div", { class: "view-head" }, h("h1", { text: "Compare" }),
      h("span", { class: "meta", text: p.units.map(u => u.group ? `${u.label} (${u.seeds} seeds)` : u.label).join(" · ") })),
    differsCard(p),
    verdictCard(p, state, el, shell),
    matchedCard(p, state),
    healthCard(p, state, runs, keep));
  schedule(el, shell, p.verdict.some(v => v.cell && v.cell.unfitted && v.cell.unfitted.fitting));
}

export default {
  mount: render,
  update: render,
  async refresh(el, state, shell) { await render(el, state, shell); reloadCharts(el); },
};
