// Runs view, the landing page: cards of the most recently active runs + the
// runs table (sticky Run column with the Compare tick box, one Strength
// column per quantity, "n notes" chips). Every rule (filter, sort, alarm
// light, headline anchor, trend words, variations, columns, notes) is decided
// in bgrl/dash/views/runs.py; this module only draws what it is sent.
import { api, h, qs, emptyState, errorBox, writeState, readState, toast, serverOnly, info,
         sentence, loadingView, tip, thx } from "bgrl-dash/lib.js";

// a card section head with its info icon; extra: paragraphs after the text
function secH(label, id, extra = []) {
  return h("div", { class: "sec-h" }, label, " ", info(["@" + id, ...extra], { label: "About " + label }));
}

const sel = new Set();                      // checked runs (Compare, max 4)
const opts = load();                        // per-viewer toggles

function load() {
  try { return JSON.parse(localStorage.getItem("bgrl-dash:runs") || "{}") || {}; }
  catch { return {}; }
}
function save() {
  try { localStorage.setItem("bgrl-dash:runs", JSON.stringify(opts)); } catch { /* private */ }
}

// The run's colour swatch: filled for a selected run (the run bar's r=), an
// empty slot otherwise -- never a grey square that reads as a colour
function chip(r) {
  return r.selected ? h("span", { class: "run-chip", style: `background: var(${r.colour})` })
                    : h("span", { class: "run-chip off", "aria-hidden": "true" });
}

// Data-quality warnings as a collapsible "n notes" chip: plain words first,
// the technical text and the fix behind (?)
function notesChip(notes) {
  if (!notes || !notes.length) return null;
  return h("details", { class: "notes-chip" },
    h("summary", { class: "chip", title: "Data-quality notes" },
      h("span", { class: "st warn" }), `${notes.length} note${notes.length > 1 ? "s" : ""}`),
    h("ul", { class: "notes-list" }, ...notes.map(n => h("li", { "data-code": n.code || "" },
      h("span", { text: sentence(n.plain) }),
      info([n.text, n.fix ? "Fix: " + n.fix : ""].filter(Boolean), { label: "Technical detail" })))));
}
// Listed before the server has read it: fills in on the next poll
function collecting(r) {
  return r.collecting ? h("span", { class: "st muted collecting", text: "collecting" }) : null;
}
// A run whose last refresh failed: a red-outlined chip; the hover
// names the error and how old the data shown is. The other runs are unaffected.
function errChip(e) {
  if (!e) return null;
  return h("span", { class: "badge run-error", tabindex: "0", role: "status",
    style: "border-color: var(--bad); color: var(--bad)",
    title: [e.message, e.since_text, e.last_good_text].filter(Boolean).join("\n"),
    text: e.text });
}
// A run name opens its Run page; the run selection (r=) is left as it is.
function runLink(run) {
  return h("a", { href: "#v=run&run=" + run, class: "run-link", text: run,
                  title: "Open the Run page of " + run,
                  onclick: ev => { ev.preventDefault(); openRun(run); } });
}

// ---- cards ------------------------------------------------------------------
function strengthCell(c) {
  if (!c) return h("td", { class: "num muted", text: "–" });
  const tip = [`${c.anchor} · ${c.n_label || (c.n === "mix" ? "pooled N" : c.n + "p")} · ${c.design}`,
               c.step != null ? `step ${c.step} (c${c.cycle})` : "",
               c.instability != null ? `instability ${c.instability.toFixed(1)}` : ""]
    .filter(Boolean).join("\n");
  return h("td", { class: "num", title: tip },
    h("span", { class: "score", text: c.text }),
    c.ci ? h("span", { class: "ci", text: " " + c.ci }) : null,
    c.arrow ? h("span", { class: "trend t-" + (c.saturated ? "cap" : c.trend), text: " " + c.arrow }) : null);
}

// The drawdown flag: amber, the words "down from peak"; the server writes the
// text and the hover.
function drawdownFlag(dd, full) {
  if (!dd) return null;
  return h("span", { class: "st warn drawdown", title: dd.title || "",
                     text: full ? dd.text : dd.word });
}

// Games with GameModule.role_of: one cell per role ("side_a 1.12 (fair 1.10)")
function roleRow(r) {
  return h("div", { class: "sub role-row", title: r.title },
    h("span", { class: "meta", text: r.label + ": " }),
    ...r.cells.flatMap((c, i) => [i ? " · " : null, `${c.role} `,
      h("span", { class: "score", text: c.text }), c.ci ? h("span", { class: "ci", text: " " + c.ci }) : null,
      h("span", { class: "meta", text: ` (fair ${c.fair_text})` }),
      c.arrow ? h("span", { class: "trend t-" + c.trend, text: " " + c.arrow }) : null]).filter(Boolean));
}

function strengthBlock(s) {
  if (s.kind === "unsupported") {
    return h("div", { class: "card-sec" }, secH("Strength", "runs.card.strength"),
      h("div", { class: "muted", text: s.text }));
  }
  if (s.kind === "coop") {
    const c = s.coop;
    return h("div", { class: "card-sec" }, secH("Strength", "strength.coop"),
      c ? h("div", {}, `mean return ${c.text} `, h("span", { class: "ci", text: c.ci }))
        : h("div", { class: "muted", text: "No evaluation yet" }));
  }
  const names = { learner_vs_bots: "1 learner vs bots",
                  bot_vs_learners: `${s.anchor || "bot"} vs learners` };
  const body = s.rows.length ? h("table", { class: "strength" },
    h("thead", {}, h("tr", {}, thx("N", "@common.n"),
      ...s.designs.map(d => thx(names[d], "@runs.design." + d, { class: "num" })))),
    h("tbody", {}, ...s.rows.map(r => h("tr", {}, h("td", { text: r.label }),
      ...s.designs.map(d => strengthCell(r.cells[d]))))))
    : h("div", { class: "muted", text: "No anchor scores yet (first mini-eval pending)" });
  const others = (s.others || []).map(c => `${c.anchor} ${c.n}p: ${c.text} ${c.ci} ${c.arrow}`).join("\n");
  return h("div", { class: "card-sec" },
    secH("Strength", "runs.card.strength", others ? ["Other anchors: " + others.split("\n").join("; ")] : []),
    body,
    s.roles ? roleRow(s.roles) : null,
    s.drawdown ? h("div", { class: "sub" }, drawdownFlag(s.drawdown, true)) : null,
    s.pooled_over_n ? h("div", { class: "note", text: "Mini-eval pools table sizes (pooled over N)" }) : null,
    s.elo ? h("div", { class: "sub", title: s.elo.label },
      `Elo ${s.elo.text} `, h("span", { class: "ci", text: s.elo.spread }), " · run-local") : null);
}

function card(c, shell, rerender) {
  const s = c.strength, a = c.alarms, inst = s.instability;
  const markSeen = serverOnly(h("button", { class: "small", text: "Mark seen",
    title: "Remember this run's state as seen (a refresh is not a visit)",
    onclick: async () => {
      try {
        await api("/api/action/runs/seen", { method: "POST", body: JSON.stringify({ runs: [c.run] }),
                                             headers: { "Content-Type": "application/json" } });
        rerender();
      } catch (e) { toast(String(e.message || e)); }
    } }));
  return h("article", { class: "run-card st-" + c.light.cls, "data-run": c.run },
    h("div", { class: "card-head" }, chip(c), runLink(c.run), errChip(c.error)),
    h("div", { class: "card-line" },
      h("span", { class: "mono", text: `c${c.cycle ?? "–"} · step ${c.step_text}` }),
      h("span", { class: "muted", text: " · " + c.last_cycle.text })),
    strengthBlock(s),
    h("div", { class: "card-grid" },
      secH("Stability", "runs.card.stability"),
      h("div", {}, inst ? [h("span", { class: "mono", text: inst.text }), ` ${inst.word} `,
                           h("span", { class: "muted", text: `(${inst.series})` })]
                        : h("span", { class: "muted", text: "– (too few cycles)" }),
        c.probe && c.probe.return_ratio ? h("div", { class: "meta" },
          "return ratio ", h("span", { class: "mono", text: c.probe.return_ratio.text }),
          ` ${c.probe.return_ratio.word} `, tip("runs.card.return_ratio", "return ratio")) : null),
      secH("Alarms", "runs.card.alarms"),
      h("div", { title: a.items.map(i => i.line).join("\n") || "no active alarm" },
        // new (filled, bold) vs chronic (hollow, regular): shape AND weight
        h("span", { class: "st " + (a.new ? (a.items.some(i => i.cls === "bad") ? "bad new" : "warn new") :
                                    (a.chronic ? "warn chronic" : "ok")), text: a.text }),
        ...a.badges.map(b => h("span", { class: "badge", text: b }))),
      secH("GPU", "runs.card.gpu"),
      h("div", {}, c.gpu ? h("span", { class: "st " + c.gpu.cls, text: c.gpu.text })
                         : h("span", { class: "muted", text: "No GPU samples" })),
      secH("Since last look", "runs.card.since"),
      h("div", { class: "since" }, h("span", { class: c.since.changed ? "" : "muted", text: c.since.text }),
        " ", markSeen)),
    a.items.length ? h("ul", { class: "alarm-lines" },
      ...a.items.map(i => h("li", { class: "st " + i.cls + (i.kind ? " " + i.kind : ""),
                                    title: i.hint || "", text: i.line }))) : null);
}

// ---- table ----------------------------------------------------------------------
// The server decides which columns are identical on every row (they become the
// caption), which are hidden (empty Tags or GPU) and what the
// Strength header names; this draws it. A row click opens the run; pin and
// select are hover actions.
const SVGNS = "http://www.w3.org/2000/svg";

function spark(ys) {
  const W = 60, H = 16, P = 2;
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "spark mini");
  const pts = (ys || []).map((y, i) => [i, y]).filter(p => p[1] !== null && isFinite(p[1]));
  if (pts.length < 2) return svg;
  const n = (ys.length - 1) || 1;
  let lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
  if (hi === lo) { hi += 1; lo -= 1; }
  const xy = ([i, y]) => [P + (W - 2 * P) * i / n, H - P - (H - 2 * P) * (y - lo) / (hi - lo)];
  const line = document.createElementNS(SVGNS, "polyline");
  line.setAttribute("points", pts.map(p => xy(p).map(v => v.toFixed(1)).join(",")).join(" "));
  // the end value as a dot: where the cell's number sits on the line
  const [ex, ey] = xy(pts[pts.length - 1]);
  const dot = document.createElementNS(SVGNS, "circle");
  dot.setAttribute("class", "end");
  dot.setAttribute("cx", ex.toFixed(1)); dot.setAttribute("cy", ey.toFixed(1)); dot.setAttribute("r", "1.8");
  svg.append(line, dot);
  return svg;
}

// sparkline + its scale: min-max of the points drawn
function sparkCell(hd) {
  const r = hd.spark_range;
  return h("span", { class: "spark-wrap",
                     title: r ? `last ${(hd.spark || []).length} points: now ${r.end}, min ${r.min}, max ${r.max}` : null },
    spark(hd.spark), r ? h("span", { class: "spark-range", text: r.text }) : null);
}

// a cell whose one-liners open on hover / focus
function hoverCell(text, lines, cls = "") {
  return h("td", { class: "hover-cell " + cls, tabindex: lines.length ? "0" : null },
    text, lines.length ? h("div", { class: "hover-list", role: "tooltip" },
      ...lines.map(l => h("div", { class: "hover-line " + (l.cls ? "st " + l.cls : ""), text: l.text })))
      : null);
}

// One quantity per column; every cell carries its N cue ("pooled N"
// = one share normalised over table sizes, "3p" = tables of three).
function strengthTd(hd) {
  return h("td", { class: "num strength-cell", title: [hd.label, hd.unit].filter(Boolean).join("\n") },
    h("span", { class: "score", text: hd.text }),
    hd.ci ? h("span", { class: "ci", text: " " + hd.ci }) : null,
    hd.arrow ? h("span", { class: "trend t-" + hd.trend, text: " " + hd.arrow }) : null,
    hd.n_label ? h("span", { class: "n-cue", text: hd.n_label }) : null,
    hd.note ? h("span", { class: "meta", text: " · " + hd.note }) : null,
    hd.drawdown ? [" ", drawdownFlag(hd.drawdown, false)] : null,
    " ", sparkCell(hd));
}

function table(t, shell, state, rerender) {
  const compareBuilt = ((shell.status && shell.status.views) || [])
    .some(v => v.id === "compare" && v.built);
  const hide = new Set(t.hidden || []);
  const idle = `Compare (select 2-${t.max_compare})`;
  const cmp = compareBuilt ? h("button", { class: "compare-btn", text: idle, disabled: true,
    title: `Tick 2-${t.max_compare} runs in the Run column to compare them`,
    onclick: () => writeState({ v: "compare", r: [...sel] }) }) : null;
  const syncCmp = () => {
    if (!cmp) return;
    cmp.disabled = !(sel.size >= 2 && sel.size <= t.max_compare);
    cmp.textContent = sel.size >= 2 ? `Compare (${sel.size})` : idle;
    for (const b of root.querySelectorAll("input.pick")) b.disabled = !b.checked && sel.size >= t.max_compare;
  };
  const toggle = (key, label, enabled = true) => h("label", { class: "toggle" + (enabled ? "" : " muted") },
    h("input", { type: "checkbox", checked: !!opts[key], disabled: !enabled,
                 onchange: ev => { opts[key] = ev.target.checked; save(); rerender(); } }), label);
  const var_ = opts.variations && t.variations.length ? t.variations : [];
  const head = t.strength_head || { text: "Strength", title: "" };
  // one Strength column per quantity; a payload without strength_cols: one column
  const scols = (t.strength_cols && t.strength_cols.length) ? t.strength_cols
    : [{ id: "", text: head.text, title: head.title }];
  // [id, header, class, title]; the Run column comes first, sticky, and holds
  // the Compare tick box (always visible)
  const cols = [
    ["run", "Run", "run-col"], ["cycle", "Cycle", "num"], ["step", "Step", "num"],
    ["games", "Games", "num"], ["update", "Last update", "num"],
    ...scols.map(sc => ["s:" + sc.id, sc.text, "num", sc.title]), ["alarms", "Alarms"],
    ["gpu", "GPU shared peak", "num"], ["warnings", "Notes"], ["tags", "Tags"],
  ].filter(c => !hide.has(c[0]));
  // every header has its info icon; a Strength column adds the
  // server's description of its quantity
  const COL_HELP = { run: "runs.col.run", cycle: "common.cycle",
                     step: "common.step", games: "runs.col.games", update: "runs.col.update",
                     alarms: "runs.col.alarms", gpu: "runs.col.gpu", warnings: "runs.col.notes",
                     tags: "runs.col.tags" };
  const headRow = h("tr", {}, ...cols.map(([id, label, cls, title]) =>
      thx(label, id.startsWith("s:") ? ["@runs.col.strength", title].filter(Boolean) : "@" + COL_HELP[id],
          { class: cls || "" })),
    ...(opts.seeds ? [thx("Seed group", "@runs.col.seed_group")] : []),
    ...(opts.lineage ? [thx("Parent", "@runs.col.parent")] : []),
    ...var_.map(k => thx((t.facets && t.facets[k] && t.facets[k].label) || k,
      ["@runs.col.facet", `${(t.facets && t.facets[k] ? t.facets[k].group_label + ": " : "")}${k}`],
      { class: "var" })),
    h("th", { class: "actions", "aria-label": "Actions", "data-nohelp": "" }));
  const cell = (id, r) => {
    if (id.startsWith("s:")) {
      const q = id.slice(2);
      return !q || r.headline.col === q ? strengthTd(r.headline)
        : h("td", { class: "num muted", text: "–", title: "a different quantity: see its column" });
    }
    switch (id) {
      case "run": return h("td", { class: "run-col", title: r.doc || r.module },
        pickBox(r), chip(r), " ", runLink(r.run), errChip(r.error), collecting(r));
      case "cycle": return h("td", { class: "num", text: r.cycle ?? "–" });
      case "step": return h("td", { class: "num", text: r.step_text });
      case "games": return h("td", { class: "num", text: r.games_text });
      case "update": return h("td", { class: "num", text: r.last_update_text });
      case "alarms": return hoverCell(r.alarms.text,
        r.alarms.items.map(i => ({ text: i.line, cls: i.cls + (i.kind ? " " + i.kind : "") })));
      case "gpu": return h("td", { class: "num " + (r.gpu && r.gpu.spill ? "st bad" : ""),
                                   text: r.gpu ? r.gpu.peak_text : "–" });
      case "warnings": return h("td", { class: "warns" }, notesChip(r.own_warnings || []));
      case "tags": return h("td", { text: (r.tags || []).join(", ") });
    }
    return h("td", {});
  };
  const pickBox = r => cmp ? h("input", { type: "checkbox", class: "pick", checked: sel.has(r.run),
      title: `Select for Compare (2-${t.max_compare} runs)`, "aria-label": `Select ${r.run}`,
      onchange: ev => { if (ev.target.checked) sel.add(r.run); else sel.delete(r.run); syncCmp(); } })
      : null;
  const row = r => {
    const pin = serverOnly(h("button", { class: "small pin" + (r.pinned ? " on" : ""),
      text: r.pinned ? "Pinned" : "Pin", title: "A pinned run stays at the top of the table",
      onclick: async () => {
        try {
          await api("/api/action/runs/pin", { method: "POST", body: JSON.stringify({ run: r.run, pinned: !r.pinned }),
                                              headers: { "Content-Type": "application/json" } });
          rerender();
        } catch (e) { toast(String(e.message || e)); }
      } }));
    return h("tr", { "data-run": r.run, class: "run-row", tabindex: "0",
                     title: `Open ${r.run}`,
                     onclick: ev => { if (!ev.target.closest("a, button, input, label, details")) openRun(r.run); },
                     onkeydown: ev => { if (ev.key === "Enter" && ev.target === ev.currentTarget) openRun(r.run); } },
      ...cols.map(([id]) => cell(id, r)),
      ...(opts.seeds ? [h("td", { text: r.seed_group || "" })] : []),
      ...(opts.lineage ? [h("td", { text: r.parent || "" })] : []),
      ...var_.map(k => h("td", { class: "var", text: r.variations[k] })),
      h("td", { class: "actions" }, h("span", { class: "row-actions" + (r.pinned ? " keep" : "") }, pin)));
  };
  const ndata = cols.length + (opts.seeds ? 1 : 0) + (opts.lineage ? 1 : 0) + var_.length;
  const ncol = ndata + 1;
  const body = h("tbody", {});
  // For many runs: group by seed group or one facet's value (rg=, collapsible
  // groups) and a text filter over names and facet values (rf=; the server
  // writes each row's `search` text). While a filter is typed, every match
  // shows (groups open).
  const gopts = (t.grouping && t.grouping.options) || [];
  const by = gopts.some(o => o.id === state.rg) ? state.rg : "";
  const optOf = id => gopts.find(o => o.id === id);
  const collapsed = opts.collapsed || (opts.collapsed = {});
  const count = h("span", { class: "meta filter-count", "aria-live": "polite" });
  const filter = h("input", { type: "search", class: "runs-filter", value: state.rf || "",
    placeholder: "Filter runs: name, facet value, tag…", "aria-label": "Filter runs" });
  const groupBy = gopts.length ? h("label", { class: "ctl runs-group" },
    h("span", { class: "muted", text: "Group by" }),
    h("select", { "aria-label": "Group runs by", onchange: ev => {
      writeState({ rg: ev.target.value }, { replace: true }); render_(ev.target.value); } },
      h("option", { value: "", text: "none", selected: !by }),
      ...gopts.map(o => h("option", { value: o.id, text: o.label, selected: o.id === by,
                                      title: o.group_label })))) : null;
  let groupNow = by;
  const groupHead = (key, label, shown, all, closed) => h("tr", { class: "group-head", "data-group": label },
    h("td", { colspan: ncol }, h("button", { type: "button", class: "small group-toggle",
      "aria-expanded": closed ? "false" : "true",
      text: `${closed ? "▸" : "▾"} ${label} (${shown === all ? all : `${shown} of ${all}`})`,
      onclick: () => { collapsed[key] = !closed; save(); render_(groupNow); } })));
  const render_ = g => {
    groupNow = g;
    const q = filter.value.trim().toLowerCase();
    const match = r => !q || (r.search || r.run.toLowerCase()).includes(q);
    const rows = t.rows.filter(match);
    const kids = [];
    if (g) {
      const o = optOf(g);
      const byRun = new Map(rows.map(r => [r.run, r]));
      for (const grp of (t.grouping.groups[g] || [])) {
        const gr = grp.runs.map(r => byRun.get(r)).filter(Boolean);
        if (!gr.length) continue;
        const key = g + "\u0001" + grp.label;
        const closed = !q && !!collapsed[key];
        const label = g === "seed" ? grp.label : `${o.label} = ${grp.label}`;
        kids.push(groupHead(key, label, gr.length, grp.runs.length, closed));
        if (!closed) kids.push(...gr.map(row));
      }
    } else {
      kids.push(...rows.map(row));
    }
    if (!rows.length) {
      kids.push(h("tr", { class: "no-match" }, h("td", { colspan: ncol, class: "meta",
        text: `No run matches “${filter.value.trim()}”.` })));
    }
    body.replaceChildren(...kids);
    count.textContent = q ? `${rows.length} of ${t.rows.length}` : "";
    syncCmp();
  };
  let typing = null;
  filter.addEventListener("input", () => {
    render_(groupNow);
    clearTimeout(typing);
    typing = setTimeout(() => writeState({ rf: filter.value.trim() }, { replace: true }), 300);
  });
  const root = h("div", { class: "runs-table" },
    h("div", { class: "toolbar" }, cmp,
      toggle("variations", `What differs (${t.variations.length})`, t.variations.length > 0),
      tip("runs.toggle.variations", "What differs"),
      toggle("seeds", "Seed groups", t.seed_groups), tip("runs.col.seed_group", "Seed groups"),
      t.single_seed ? h("span", { class: "meta", title: "Add a seed replicate for a decision that matters",
                                  text: "· " + t.single_seed }) : null,
      toggle("lineage", "Lineage"), tip("runs.toggle.lineage", "Lineage")),
    // a visible label, not only the placeholder
    h("div", { class: "toolbar runs-find" },
      h("label", { class: "ctl find-label" }, h("span", { class: "muted", text: "Filter" }), filter),
      count, groupBy),
    // right-sized: full width only from 8 data columns on
    h("div", { class: "table-wrap" }, h("table", { class: "data" + (ndata < 8 ? " fit" : "") },
      h("thead", {}, headRow), body)));
  for (const r of [...sel]) if (!t.rows.some(x => x.run === r)) sel.delete(r);
  render_(by);
  return root;
}

function openRun(run) { writeState({ v: "run", run }); }

// ---- view ---------------------------------------------------------------------
async function render(el, shell) {
  // colour dots only for the selected runs (the run bar's r=)
  const sel_ = readState().r;
  const q = sel_.length ? "?" + qs({ sel: sel_ }) : "";
  const [c, t] = await Promise.all([api("/api/view/runs/cards" + q),
                                    api("/api/view/runs/table" + q)]);
  const rerender = () => render(el, shell).catch(e => el.replaceChildren(errorBox(e)));
  const cards = c.cards.length
    ? [h("h2", { class: "section" }, `Recent activity (${c.cards.length}) `, tip("runs.recent", "Recent activity")),
       h("div", { class: "run-cards" }, ...c.cards.map(x => card(x, shell, rerender)))]
    : [];
  const caption = (t.caption || []).length || (t.notes || []).length
    ? h("div", { class: "caption-row" },
        (t.caption || []).length ? h("p", { class: "table-caption", text: t.caption.join(" · ") }) : null,
        (t.notes || []).length ? h("span", { class: "meta", text: "every run:" }) : null,
        notesChip(t.notes || []))
    : null;
  // (replaceChildren prints a null as text: filter the optional caption)
  el.replaceChildren(...[
    h("h1", { text: "Runs" }), ...cards,
    h("h2", { class: "section" }, `All runs (${t.rows.length}) `, tip("runs.all", "All runs")),
    caption,
    t.rows.length ? table(t, shell, readState(), rerender) : emptyState(t.empty)].filter(Boolean));
}

export default {
  async mount(el, state, shell) {
    loadingView(el, "Runs");
    await render(el, shell);
  },
  async update(el, state, shell) { await render(el, shell); },
  async refresh(el, state, shell) { await render(el, shell); },
};
