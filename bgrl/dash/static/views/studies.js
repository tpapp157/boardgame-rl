// Studies. Everything is decided in bgrl/dash/views/studies.py; this lays it
// out:
//   no st=   the list: named pools, then ONE filterable table of every
//            study, each with its fit state
//   st=<id>  one study or pool: fit state (+ refit / audit), provenance
//            header, then per player count N (chips, sn=): health, ratings,
//            vs step, pairwise, context, audit
// A missing or stale fit is started in the background (POST studies/fit);
// while it runs the last fit stays shown and the page polls every 3 s.
import { api, h, qs, draw, emptyState, errorBox, readState, writeState, setInView,
         titleRow, chip, chipGroup, toast, serverOnly, SNAPSHOT, datetime, tip, thx, info } from "bgrl-dash/lib.js";

// a header row: [label, help id] per column; nums: indices of numeric columns
function headRow(cols, nums = []) {
  return h("tr", {}, ...cols.map(([t, id], i) => thx(t, "@" + id, { class: nums.includes(i) ? "num" : "" })));
}

const POLL_MS = 3000;
let pollTimer = null;
const started = new Set();          // keys this page asked to fit (one POST each)

const STATE = {
  fresh: ["ok", "fit up to date"],
  fitting: ["warn", "fitting… (the last fit stays shown)"],
  stale: ["warn", "ledgers or options changed since the shown fit"],
  failed: ["bad", "the fit failed"],
  none: ["muted", "not fitted yet"],
  debounced: ["ok", "fit recent"],
};

// text: the server's own wording when it has one ("queued (1 ahead)",
// "fit from c12; refits every 5 cycles")
function stateBadge(state, text) {
  const [cls, word] = STATE[state] || ["muted", state];
  return h("span", { class: "st " + cls, text: text || word });
}

async function postFit(id, audit = false) {
  return api("/api/action/studies/fit", { method: "POST", body: JSON.stringify({ id, audit }),
                                          headers: { "Content-Type": "application/json" } });
}

function openStudy(id) { writeState({ st: id, sn: "" }); }

// ---- the list -----------------------------------------------------------------------
function poolSection(p) {
  if (!p.pools.length && !p.pools_error) {
    return h("section", { class: "panel" }, titleRow("Named pools", "@studies.pools"),
      emptyState({ why: "No named pool yet.",
        next: `Add one under "pools" in ${p.settings_path}, e.g. {"mygame 3p": {"roots": ["_tournaments/mygame"], "include": ["run_a*_t*"], "exclude": ["run_a12_*"], "anchor": "bot:random"}}.` }));
  }
  return h("section", { class: "panel" }, titleRow("Named pools", "@studies.pools"),
    p.pools_error ? errorBox(p.pools_error) : null,
    h("div", { class: "table-wrap" }, h("table", { class: "data compact studies-table" },
      h("thead", {}, headRow([["Pool", "studies.col.pool"], ["Studies", "studies.col.studies"],
        ["Size", "studies.col.size"], ["Include / exclude", "studies.col.include"], ["Fit", "common.fit"]])),
      h("tbody", {}, ...p.pools.map(x => h("tr", { class: "click-row", "data-id": x.id,
                                                   onclick: () => openStudy(x.id) },
        h("td", {}, h("strong", { text: x.label })),
        h("td", { class: "num", text: x.studies }), h("td", { class: "num", text: x.size_text }),
        h("td", { class: "mono muted", text: x.include.join(" ") +
                  (x.exclude.length ? " − " + x.exclude.join(" ") : "") }),
        h("td", {}, stateBadge(x.state))))))));
}

// ---- the one filterable table -------------------------------------------------------
// Every study in one table (study, root / run, games, modified, fit, kind),
// in the server's natural order (run_a2 before run_a10). The filter (sf=)
// matches study and root text as you type, without a re-render; a run's
// mini-evals are listed on request (smi=1). An all-empty Kind column hides
// itself (lib.js hideEmptyColumns).
const fmtTime = datetime;            // the one date format (lib.js, local time)

function allStudiesTable(rows) {
  return h("table", { class: "data compact studies-table studies-all" },
    h("thead", {}, headRow([["Study", "studies.col.study"], ["Root / run", "studies.col.root"],
      ["Games", "studies.col.games"], ["Modified", "studies.col.modified"], ["Fit", "common.fit"],
      ["Kind", "studies.col.kind"]], [2])),
    h("tbody", {}, ...rows.map(s => h("tr", { class: "click-row", "data-id": s.target,
                                              "data-root": s.root, "data-q": `${s.name} ${s.root_text}`.toLowerCase(),
                                              onclick: () => openStudy(s.target) },
      h("td", {}, h("a", { href: "#" + qs({ v: "studies", st: s.target }), class: "mono",
                           text: s.name, onclick: ev => { ev.preventDefault(); openStudy(s.target); } })),
      h("td", { class: "mono muted", text: s.root_text }),
      h("td", { class: "num", text: s.games_text }),
      h("td", { class: "muted", text: fmtTime(s.mtime) }),
      h("td", {}, stateBadge(s.state)),
      h("td", { class: "muted", text: s.kind_text })))));
}

function applyFilter(box, q) {
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  let shown = 0;
  for (const tr of box.querySelectorAll("tbody tr")) {
    const ok = words.every(w => tr.dataset.q.includes(w));
    tr.hidden = !ok;
    if (ok) shown++;
  }
  const c = box.querySelector(".studies-count");
  if (c) c.textContent = `${shown} shown`;
}

function studiesSection(p, state) {
  const withMini = state.smi === "1";
  const rows = p.rows.filter(s => withMini || !s.mini);
  const nMini = p.rows.filter(s => s.mini).length;
  const q = state.sf || "";
  const input = h("input", { type: "search", class: "studies-filter", placeholder: "Filter: study or root",
                             "aria-label": "Filter studies", value: q });
  const sec = h("section", { class: "panel studies-list" },
    titleRow("Studies", "@studies.list"),
    h("div", { class: "studies-tools" },
      h("label", { class: "ctl find-label" }, h("span", { class: "muted", text: "Filter" }), input),
      h("label", { class: "meta" }, h("input", { type: "checkbox", checked: withMini,
        onchange: ev => setInView({ smi: ev.target.checked ? "1" : "" }) }),
        ` include runs' mini-evals (${nMini})`),
      h("span", { class: "meta studies-count" })),
    rows.length ? h("div", { class: "table-wrap studies-scroll" }, allStudiesTable(rows))
                : emptyState({ why: "No study found yet.", next: "Play one with bgrl-eval, or add an eval root." }));
  input.addEventListener("input", () => {
    applyFilter(sec, input.value);
    writeState({ sf: input.value }, { replace: true });   // no re-render: keeps the focus
  });
  applyFilter(sec, q);
  return sec;
}

async function renderList(el, state) {
  let p;
  try { p = await api("/api/view/studies/list"); }
  catch (e) { el.replaceChildren(h("h1", { text: "Studies" }), errorBox(e)); return; }
  const n = p.rows.length;
  const nRoots = new Set(p.rows.map(s => s.root)).size;
  const had = el.querySelector(".studies-filter");
  const focus = had && document.activeElement === had;
  el.replaceChildren(...[
    h("div", { class: "view-head" }, h("h1", { text: "Studies" })),
    h("p", { class: "run-sub", text: `${n} studies under ${nRoots} roots · ` +
      `${p.pools.length} named ${p.pools.length === 1 ? "pool" : "pools"}. ` +
      "Open one to rate it; fits run in the background on the CPU." }),
    poolSection(p),
    studiesSection(p, state),
    !p.eval_roots.length ? h("p", { class: "meta", text: "Tournament trees outside the runs are listed " +
      `when you add them to "eval_roots" in ${p.settings_path}.` }) : null].filter(Boolean));
  if (focus) el.querySelector(".studies-filter").focus();
}

// ---- one study ----------------------------------------------------------------------
function chartEl(fig, key) {
  const el = h("div", { class: "chart", "data-key": key });
  queueMicrotask(() => draw(el, fig));
  return el;
}

function card(title, help, ...body) {
  return h("section", { class: "panel" }, titleRow(title, help), ...body);
}

function healthCard(b, help) {
  const hh = b.health;
  return card("Health", help.health,
    h("table", { class: "data compact" }, h("tbody", {}, ...hh.rows.map(r =>
      // an icon only on the rows whose name needs one
      h("tr", {}, h("th", { scope: "row" }, r.label,
        r.help ? info(r.help, { label: "About " + r.label }) : null), h("td", { text: r.value }))))),
    h("table", { class: "data compact" },
      h("thead", {}, headRow([["Seat", "studies.col.seat"], ["Score", "studies.col.score"],
                              ["95% CI", "common.ci95"]], [1])),
      h("tbody", {}, ...hh.seats.map(s => h("tr", {},
        // a seat fixed to a role is named by it, and an imbalance is not a warning
        h("td", {}, s.off && !hh.faction ? h("span", { class: "st warn", text: s.seat })
                    : s.seat + (hh.seat_roles && hh.seat_roles[s.seat] ? " · " + hh.seat_roles[s.seat] : "")),
        h("td", { class: "num", text: s.score }), h("td", { class: "ci", text: s.ci }))))),
    h("p", { class: hh.rotation_ok ? "meta" : "st warn",
             text: (hh.check_label || "Rotation check") + ": " + hh.rotation }),
    byRoleTable(hh));
}

// The tournament's by_role: mean primary return per role and entrant
function byRoleTable(hh) {
  if (!hh.by_role || !hh.by_role.length) return null;
  return h("div", { class: "table-scroll by-role" },
    h("p", { class: "meta", text: `By role: mean ${hh.by_role_stream || "primary"} return per role and entrant` }),
    h("table", { class: "data compact" },
      h("thead", {}, headRow([["Role", "studies.col.role"], ["Entrant", "studies.col.entrant"],
        ["Mean", "studies.col.mean"], ["95% CI", "common.ci95"], ["Games", "common.games"]], [2, 4])),
      h("tbody", {}, ...hh.by_role.map(b => h("tr", {},
        h("td", { text: b.role }), h("td", { class: "mono", text: b.entrant }),
        h("td", { class: "num", text: b.mean }), h("td", { class: "ci", text: b.ci }),
        h("td", { class: "num", text: String(b.n) }))))));
}

function ratingsCard(b, fit, help) {
  return card("Ratings", [help.ratings, fit.ci_method],
    h("p", { class: "meta", text: `Anchor ${b.anchor} = 0` +
      (b.components > 1 ? ` · ${b.components} disconnected groups: Elo compares only within a group` : "") }),
    h("div", { class: "table-wrap table-scroll" }, h("table", { class: "data compact ratings-table" },
      h("thead", {}, headRow([["#", "common.rank"], ["Entrant", "studies.col.entrant"], ["Elo", "common.elo"],
        ["95% CI", "common.ci95"], ["Games", "common.games"], ["d(Elo)", "studies.col.d_elo"],
        ["d / SE", "studies.col.d_se"]], [0, 2, 4, 5, 6])),
      h("tbody", {}, ...b.ratings.map(r => h("tr", {},
        h("td", { class: "num", text: r.rank }),
        h("td", { class: "mono" }, r.run ? h("a", { href: `#v=run&run=${r.run}`, class: "run-link", text: r.id }) : r.id,
          b.components > 1 ? h("span", { class: "meta", text: ` · group ${r.component + 1}` }) : null),
        h("td", { class: "num", text: r.elo }), h("td", { class: "ci", text: r.ci }),
        h("td", { class: "num", text: r.games }), h("td", { class: "num", text: r.d }),
        h("td", { class: "num" + (r.shift ? " strong" : ""), text: r.d_se,
                  title: r.shift ? "a shift beyond 1.96 SE" : "" })))))));
}

function contextCard(c, help) {
  if (!c) return card("Context", help.context, emptyState({ why: "Two-player games have no third party." }));
  if (!c.pairs.length) return card("Context", help.context, h("p", { class: "meta", text: c.summary }));
  return card("Context", help.context, h("p", { class: "meta", text: c.summary }),
    h("div", { class: "table-wrap" }, h("table", { class: "data compact" },
      h("thead", {}, headRow([["A", "studies.col.a"], ["B", "studies.col.b"], ["A's score", "studies.col.score_ab"],
        ["Games", "common.games"], ["p", "studies.col.p"], ["q", "studies.col.q"],
        ["By table (others: games, A's score)", "studies.col.by_table"]], [2, 3, 4, 5])),
      h("tbody", {}, ...c.pairs.map(p => h("tr", {},
        h("td", { class: "mono", text: p.a }), h("td", { class: "mono", text: p.b }),
        h("td", { class: "num", text: p.score }), h("td", { class: "num", text: p.games }),
        h("td", { class: "num", text: p.p }),
        h("td", { class: "num" }, p.differs ? h("span", { class: "st warn", text: p.q }) : p.q),
        h("td", { class: "meta wrap", text: p.groups.map(g => `${g.others}: ${g.games}, ${g.score}`).join(" · ") })))))));
}

function auditCard(b, p, help) {
  const a = b.audit, st = p.audit_state.state;
  const run = serverOnly(h("button", { class: "small", text: st === "fitting" ? "Audit running…" : "Run audit",
    disabled: st === "fitting", title: "Re-simulates the null; takes several times as long as the fit",
    onclick: async () => {
      try { await postFit(p.id, true); render(document.querySelector('[data-view="studies"]'), readState()); }
      catch (e) { toast(String(e.message || e)); }
    } }));
  if (!a) return card("Transitivity audit", help.audit,
    h("p", { class: "meta" }, st === "failed" ? `The audit failed: ${p.audit_state.error} ` :
      st === "fitting" ? "The audit is running in the background. " : "Not run yet (on request only). ", run));
  return card("Transitivity audit", help.audit,
    h("p", {}, `${a.observed} of ${a.triangles} triangles are 3-cycles; the transitive null gives ${a.null}; p = ${a.p}.`),
    a.cycles.length ? h("ul", { class: "meta" }, ...a.cycles.map(c => h("li", { class: "mono", text: c }))) : null);
}

function stateLine(p) {
  const st = p.state;
  const refit = serverOnly(h("button", { class: "small",
    text: st.state === "debounced" ? "Refit now" : "Refit",
    title: "Fit again from the current ledgers", disabled: st.state === "fitting" || st.state === "fresh",
    onclick: async () => { try { await postFit(p.id); render(document.querySelector('[data-view="studies"]'), readState()); }
                           catch (e) { toast(String(e.message || e)); } } }));
  const f = p.fit;
  return h("p", { class: "run-sub" }, stateBadge(st.state, st.text),
    f && f.finished ? h("span", { class: "meta", text: ` · fitted ${datetime(f.finished)}` +
      (f.seconds ? ` in ${Math.round(f.seconds.read + f.seconds.fit)} s` : "") }) : null,
    st.state === "failed" ? h("span", { class: "st bad", text: " " + (st.error || "") }) : null, " ", refit);
}

async function maybeStart(p) {
  if (SNAPSHOT) return;
  const st = p.state;
  if (!["none", "stale"].includes(st.state) || started.has(st.key)) return;
  started.add(st.key);
  try { await postFit(p.id); } catch (e) { toast(String(e.message || e)); }
}

async function renderStudy(el, state) {
  let p;
  try { p = await api("/api/view/studies/study?" + qs({ id: state.st })); }
  catch (e) {
    el.replaceChildren(h("p", {}, h("a", { href: "#v=studies", text: "← All studies" })), errorBox(e));
    return;
  }
  const head = [
    h("p", { class: "meta" }, h("a", { href: "#v=studies", text: "← All studies",
      onclick: ev => { ev.preventDefault(); writeState({ st: "", sn: "" }); } })),
    h("div", { class: "view-head" }, h("h1", { class: "mono", text: p.label }),
      p.pool ? h("span", { class: "badge", text: "pool" }) : null,
      p.kind ? h("span", { class: "badge", text: `typed: ${p.kind}` }) : null),
    stateLine(p),
    p.typed_note ? h("p", { class: "meta", text: p.typed_note }) : null];
  const f = p.fit;
  if (!f) {
    el.replaceChildren(...head.filter(Boolean), emptyState({
      why: p.state.state === "failed" ? "The fit failed." : "Fitting this study in the background.",
      next: p.state.state === "failed" ? "Fix the cause and press Refit." :
        "A large pool takes about a minute; this page updates when it is done." }));
  } else {
    const ns = f.ns.map(String);
    const sn = ns.includes(state.sn) ? state.sn : ns[0];
    const b = f.blocks.find(x => String(x.n) === sn);
    const pv = f.provenance;
    el.replaceChildren(...[...head,
      h("section", { class: "panel provenance" }, titleRow("Provenance", "@studies.provenance"),
        h("p", { text: pv.line }), ...pv.notes.map(n => h("p", { class: "meta", text: n })),
        h("details", {}, h("summary", { text: `Dirs (${pv.dirs.length})` }),
          h("div", { class: "table-wrap" }, h("table", { class: "data compact" },
            h("thead", {}, headRow([["Study", "studies.col.study"], ["Status", "studies.col.status"],
              ["Rows", "studies.col.rows"], ["Unique", "studies.col.unique"], ["Dropped", "studies.col.dropped"]],
              [2, 3, 4])),
            h("tbody", {}, ...pv.dirs.map(d => h("tr", {}, h("td", { class: "mono", text: d.study }),
              h("td", { class: d.status === "used" ? "" : "muted", text: d.status }),
              h("td", { class: "num", text: d.rows }), h("td", { class: "num", text: d.unique }),
              h("td", { class: "num", text: d.dropped }))))))) ),
      ns.length > 1 ? h("div", { class: "cycling-ctrl" }, chipGroup("Table size", f.blocks.map(x =>
        chip(x.label, { on: String(x.n) === sn, onclick: () => setInView({ sn: String(x.n) }) }))),
        tip("common.n", "Table size")) : null,
      h("p", { class: "meta", text: "Every number below is for " + b.label +
        " only: table sizes are never pooled (each N is its own scale)." }),
      h("div", { class: "grid g2" }, healthCard(b, p.help), auditCard(b, p, p.help)),
      ratingsCard(b, f, p.help),
      card("Strength vs step", p.help.vs_step, chartEl(b.vs_step, `vs_step:${sn}`)),
      card("Pairwise", p.help.pairwise, chartEl(b.pairwise, `pairwise:${sn}`)),
      contextCard(b.context, p.help)].filter(Boolean));
  }
  await maybeStart(p);
  schedule(el, p);
}

function schedule(el, p) {
  clearTimeout(pollTimer);
  const busy = ["fitting", "none", "stale"].includes(p.state.state) || p.audit_state.state === "fitting";
  if (!busy || SNAPSHOT) return;
  pollTimer = setTimeout(() => {
    const s = readState();
    if (s.v === "studies" && s.st === p.id && el.isConnected && !el.hidden) render(el, s);
  }, POLL_MS);
}

async function render(el, state) {
  if (!el) return;
  clearTimeout(pollTimer);
  if (state.st) await renderStudy(el, state);
  else await renderList(el, state);
}

export default {
  mount(el, state) { return render(el, state); },
  update(el, state) { return render(el, state); },
  refresh(el, state) { return render(el, state); },
};
