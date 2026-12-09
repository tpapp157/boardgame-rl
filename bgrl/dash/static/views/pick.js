// Pick checkpoint. Every rule (P(best), the tied set, the commands, rollback
// candidates) is decided in bgrl/dash/views/pick.py; this lays it out:
//   scale chips (ps=), table-size chips (pn=), the header sentence, the
//   ranked table, the confirmation commands with a copy button and rollback
//   candidates. The run is the run bar's FOCUS run (cr=; Pick takes one run):
//   Pick has no run chips of its own.
// A missing or stale fit is started in the background like on Studies.
import { api, h, qs, draw, emptyState, errorBox, readState, writeState, setInView, titleRow, chip,
         chipGroup, toast, info, SNAPSHOT, datetime, tip, thx } from "bgrl-dash/lib.js";
import { normalizeSelection, focusRun } from "bgrl-dash/runbar.js";

let lastRun = null;             // a new focus run starts on its default scale / N

const POLL_MS = 3000;
let pollTimer = null;
const started = new Set();

const STATE = {
  fresh: ["ok", "fit up to date"],
  fitting: ["warn", "fitting… (the last fit stays shown)"],
  stale: ["warn", "ledgers changed since the shown fit"],
  failed: ["bad", "the fit failed"],
  none: ["muted", "not fitted yet"],
  debounced: ["ok", "fit recent"],
};

function badge(state, text) {
  const [cls, word] = STATE[state] || ["muted", state];
  return h("span", { class: "st " + cls, text: text || word });
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied", 2000); }
  catch (e) { toast("Copy failed: select the text instead"); }
}

function copyBtn(text, label = "Copy") {
  return h("button", { type: "button", class: "small", text: label, onclick: () => copy(text) });
}

async function postFit(id) {
  return api("/api/action/studies/fit", { method: "POST", body: JSON.stringify({ id }),
                                          headers: { "Content-Type": "application/json" } });
}

function scaleChips(p) {
  return chipGroup("Scale", p.scales.map(s => chip(s.label.replace(`${p.run} · `, ""), {
    on: s.id === p.scale, title: `${s.label} · ${(STATE[s.state] || [, s.state])[1]}`,
    onclick: () => setInView({ ps: s.id, pn: "" }) })));
}

// The table shows the tied block + the next 5 (p.shown, from the server);
// "Show all N" (pa=1 in the hash) lists every checkpoint.
function shownRows(p) {
  const all = readState().pa === "1";
  return all || p.shown == null ? p.rows : p.rows.slice(0, p.shown);
}

function showAll(p) {
  if (p.shown == null || p.shown >= p.rows.length) return null;
  const all = readState().pa === "1";
  return h("p", { class: "meta pick-more" }, all ? `All ${p.rows.length} checkpoints. ` :
      `The tied block and the next ${p.shown - Math.max(p.tied, 1)}; ${p.rows.length - p.shown} more. `,
    h("button", { type: "button", class: "small", "data-act": "show-all",
                  text: all ? "Show fewer" : `Show all ${p.rows.length}`,
                  onclick: () => setInView({ pa: all ? "" : "1" }) }));
}

function caterpillarEl(p) {
  if (!p.caterpillar) return null;
  const el = h("div", { class: "chart pick-cat", "data-key": "pick-cat" });
  queueMicrotask(() => draw(el, p.caterpillar));
  return el;
}

function rankTable(p) {
  const bots = p.bots || [];
  const th = (t, id, cls = "") => thx(t, "@" + id, { class: cls });
  const head = h("tr", {}, th("#", "common.rank", "num"), th("Checkpoint", "common.checkpoint"),
    th("Elo", "common.elo", "num"), th("95% CI", "common.ci95"),
    th("Games", "common.games", "num"), th("P(best)", "pick.col.p_best", "num"),
    th("Tied", "pick.col.tied"),
    ...bots.map(b => th("vs " + b.replace(/^bot:/, ""), "pick.col.vs_bot", "num")),
    th("Archive", "pick.col.archive"), th("Gallery", "pick.col.gallery"));
  const body = shownRows(p).map(r => h("tr", { class: (r.selectable ? "" : "muted ") + (r.tied ? "tied" : ""),
                                         "data-id": r.id },
    h("td", { class: "num", text: r.rank }),
    h("td", { class: "mono" }, r.step_text,
      r.cycle != null ? h("span", { class: "meta", text: ` · c${r.cycle}` }) : null,
      r.few_games ? h("span", { class: "meta", text: " · few games" }) : null),
    h("td", { class: "num", text: r.elo, title: r.bound ? `a ${r.bound} bound: never ${r.bound === "lower" ? "lost" : "won"}` : null }),
    h("td", { class: "ci", text: r.ci }),
    h("td", { class: "num", text: r.games_text }),
    h("td", { class: "num strong", text: r.p_best }),
    h("td", {}, r.tied ? h("span", { class: "st ok", text: "tied" }) : ""),
    ...bots.map(b => h("td", { class: "num", text: r.vs_bots[b] })),
    h("td", {}, r.present ? h("span", { class: "meta mono", text: r.hash || "present" })
                          : h("span", { class: "st warn", text: r.state,
                                        title: "the archive dir is gone: this checkpoint cannot be loaded or picked" })),
    h("td", { class: "meta", text: "–", title: "the checkpoint gallery is not built yet" })));
  return h("div", { class: "table-wrap table-scroll" },
    h("table", { class: "data compact pick-table" }, h("thead", {}, head), h("tbody", {}, ...body)));
}

function commandsCard(p) {
  const c = p.commands || {};
  const lines = c.lines || [];
  const all = lines.join("\n");
  const ho = c.held_out;
  return h("section", { class: "panel" },
    titleRow("Confirm the pick", p.help.winners_curse,
      lines.length ? copyBtn(all, "Copy all") : null),
    lines.length ? h("p", { class: "meta", text: `Candidates: ${p.candidates.join(", ")} · ` +
      `~${c.per_pair} games per pair · --games ${c.games_per_cell} per cell · ${c.matches} ` +
      `match${c.matches === 1 ? "" : "es"}` }) : null,
    ...(c.notes || []).map(n => h("p", { class: "meta", text: n })),
    lines.length ? h("pre", { class: "cmd pick-cmd", text: all }) : null,
    ho ? h("div", {}, h("p", { class: "meta" }, `Held-out re-evaluation of ${ho.best} (new seeds, ` +
           `the cells of ${ho.study} that seat it; prints the shrinkage) `, copyBtn(ho.line)),
         h("pre", { class: "cmd", text: ho.line })) : null);
}

function rollbackCard(p) {
  const rb = p.rollback || [];
  return h("section", { class: "panel" }, titleRow("Rollback candidates", p.help.rollback),
    rb.length ? h("table", { class: "data compact" },
      h("thead", {}, h("tr", {}, thx("Checkpoint", "@common.checkpoint"),
        thx("Rank", "@common.rank", { class: "num" }), thx("Elo", "@common.elo", { class: "num" }),
        thx("Why", "@pick.col.why"))),
      h("tbody", {}, ...rb.map(r => h("tr", {},
        h("td", { class: "mono" }, r.step_text, r.cycle != null ? h("span", { class: "meta", text: ` · c${r.cycle}` }) : null),
        h("td", { class: "num", text: r.rank ?? "–" }), h("td", { class: "num", text: r.elo || "–" }),
        h("td", { class: "meta wrap", text: r.reasons.join("; ") })))))
      : h("p", { class: "meta", text: "None: no drawdown, no active alarm episode and no significant downward trend on this scale." }),
    (p.rollback_suppressed || []).length
      ? h("p", { class: "meta wrap", text: "Not candidates: " + p.rollback_suppressed.join("; ") + "." }) : null);
}

async function maybeStart(p) {
  if (SNAPSHOT) return;
  const st = p.state;
  if (!["none", "stale"].includes(st.state) || started.has(st.key)) return;
  started.add(st.key);
  try { await postFit(p.scale); } catch (e) { toast(String(e.message || e)); }
}

function schedule(el, p, shell) {
  clearTimeout(pollTimer);
  if (!["fitting", "none", "stale"].includes(p.state.state) || SNAPSHOT) return;
  pollTimer = setTimeout(() => {
    const s = readState();
    if (s.v === "pick" && el.isConnected && !el.hidden) render(el, s, shell);
  }, POLL_MS);
}

async function render(el, state, shell) {
  clearTimeout(pollTimer);
  const runs = normalizeSelection(state, shell);
  if (!runs.length) {
    el.replaceChildren(h("h1", { text: "Pick checkpoint" }), emptyState({
      why: "No runs in this game package yet.", command: "bgrl-run <run file>" }));
    return;
  }
  const run = focusRun(state, runs);
  // the scale / table size belong to the run shown before: drop them
  if (lastRun !== null && lastRun !== run && (state.ps || state.pn)) {
    state = { ...state, ps: "", pn: "" };
    writeState({ ps: "", pn: "" }, { replace: true });
  }
  lastRun = run;
  let p;
  try {
    p = await api("/api/view/pick/table?" + qs({ runs: [run], scale: state.ps || "", n: state.pn || "" }));
  } catch (e) {
    el.replaceChildren(h("h1", { text: "Pick checkpoint" }), errorBox(e));
    return;
  }
  const head = [
    h("div", { class: "view-head" }, h("h1", { text: "Pick checkpoint" }),
      h("span", { class: "meta", text: `Showing ${run}` })),
    h("div", { class: "cycling-ctrl" }, scaleChips(p), info(p.help.scale)),
    h("p", { class: "run-sub" }, badge(p.state.state, p.state.text),
      p.fit && p.fit.finished ? h("span", { class: "meta", text: ` · fitted ${datetime(p.fit.finished)}` }) : null,
      p.state.state === "failed" ? h("span", { class: "st bad", text: " " + (p.state.error || "") }) : null,
      h("span", { class: "meta" }, " · ", h("a", { href: "#" + qs({ v: "studies", st: p.scale }), text: "open on Studies" })))];
  let body;
  if (!p.fit) {
    body = [emptyState({
      why: p.state.state === "failed" ? "The fit failed." : "Fitting this scale in the background.",
      next: p.state.state === "failed" ? "Fix the cause, then refit it on the Studies page." :
        "A run's mini-evals fit in seconds; this page updates when it is done." })];
  } else if (!p.fit.ns.length) {
    body = [emptyState({ why: `No checkpoint of ${run} on this scale.`,
      next: "Pick another scale, or play a study that seats this run's checkpoints.",
      command: `bgrl-eval ladder ${run}` })];
  } else {
    const n = String(p.n);
    body = [
      p.fit.ns.length > 1 ? h("div", { class: "cycling-ctrl" }, chipGroup("Table size", p.fit.ns.map(x =>
        chip(`${x} players`, { on: String(x) === n, onclick: () => setInView({ pn: String(x) }) }))),
        tip("common.n", "Table size")) : null,
      h("p", { class: "pick-header", text: p.header }),
      h("p", { class: "meta", text: `${p.n} players only (each N is its own scale) · anchor ${p.anchor} = 0 · ` + p.fit.ci_method }),
      h("section", { class: "panel" }, titleRow("Ranked checkpoints", p.help.table),
        caterpillarEl(p), rankTable(p), showAll(p)),
      commandsCard(p), rollbackCard(p)];
  }
  el.replaceChildren(...[...head, ...body].filter(Boolean));
  await maybeStart(p);
  schedule(el, p, shell);
}

export default {
  mount: render,
  update: render,
  refresh: render,
};
