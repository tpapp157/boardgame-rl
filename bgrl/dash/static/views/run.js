// The Run page: the drill-down for one run, reached from any run name
// (#v=run&run=<id>). Everything is decided in bgrl/dash/views/run.py (payload
// run/page); this lays it out:
//   header (cycle / step, last cycle vs typical, lineage, module)
//   health strip (six areas; a click opens that Health area for this run)
//   strength (anchor scores per N x design + Elo) | alarms with hints
//   recent checkpoints | warnings + since last look
//   event lane + lifecycle changes folded behind "List" (segments, config
//     diffs; unplaced events apart)
//   notes (one line while empty) | replay links (static/views/notes.js)
import { api, h, qs, chart, keepCharts, emptyState, errorBox, readState, writeState,
         reloadCharts, titleRow, toast, serverOnly, loadingView, info, sentence, tip, thx } from "bgrl-dash/lib.js";
import { notesCard, replaysCard } from "bgrl-dash/views/notes.js";


function openHealth(run, area) { writeState({ v: "health", r: [run], ha: area }); }

function healthStrip(p) {
  return [h("div", { class: "strip-head meta" }, "Health by area ", tip("run.health", "the health strip")),
    h("div", { class: "health-strip", role: "list" }, ...p.health.map(c =>
    h("button", { type: "button", class: "hs-cell", role: "listitem", "data-area": c.area,
                  title: c.detail || c.reason || "", onclick: () => openHealth(p.run, c.area) },
      h("span", { class: "hs-title" }, h("span", { class: "st " + (c.level || "muted") }), c.title),
      h("span", { class: "hs-reason", text: c.reason || "–" }))))];
}

function strengthBlock(s, headline) {
  if (s.kind === "unsupported") return emptyState({ why: s.text + "." });
  if (s.kind === "coop") {
    const c = s.coop;
    return c ? h("p", {}, `Mean return ${c.text} `, h("span", { class: "ci", text: c.ci }))
             : emptyState({ why: "No evaluation yet." });
  }
  const names = { learner_vs_bots: "1 learner vs bots", bot_vs_learners: `${s.anchor || "bot"} vs learners` };
  const cell = c => !c ? h("td", { class: "num muted", text: "–" })
    : h("td", { class: "num", title: c.instability != null ? `instability ${c.instability.toFixed(2)}` : "" },
        c.text, c.ci ? h("span", { class: "ci", text: " " + c.ci }) : null,
        ["up", "down"].includes(c.trend) ? h("span", { class: "trend t-" + c.trend, text: " " + c.arrow }) : null,
        c.saturated ? h("span", { class: "meta", text: " · at ceiling" }) : null,
        // the series' drawdown flag: amber, the words; details on hover
        c.drawdown ? [" ", h("span", { class: "st warn drawdown", title: c.drawdown.title || "",
                                       text: c.drawdown.word })] : null);
  const table = s.rows.length ? h("table", { class: "data compact" },
    h("thead", {}, h("tr", {}, thx("N", "@common.n"),
      ...s.designs.map(d => thx(names[d], "@runs.design." + d, { class: "num" })))),
    h("tbody", {}, ...s.rows.map(r => h("tr", {}, h("td", { text: r.label }),
      ...s.designs.map(d => cell(r.cells[d]))))))
    : emptyState({ why: "No anchor scores yet.", next: "The first mini-eval runs after a training cycle." });
  return [table,
    s.drawdown ? h("p", {}, h("span", { class: "st warn drawdown", title: s.drawdown.title || "",
                                        text: s.drawdown.text }), " ", tip("common.drawdown", "down from peak")) : null,
    s.instability ? h("p", { class: "meta" }, `Stability: ${s.instability.text} ${s.instability.word} `,
                      `(${s.instability.series}) `, tip("runs.card.stability", "Stability")) : null,
    s.elo ? h("p", { class: "meta", title: s.elo.label },
              `Elo ${s.elo.text} `, h("span", { class: "ci", text: s.elo.spread }),
              ` · rolling median, refit @ c${s.elo.cycle} · run-local scale`) : null];
}

function alarmsBlock(a) {
  if (!a.items.length) {
    return h("p", { class: "muted" }, "No active alarm",
             a.cleared ? ` (${a.cleared} cleared)` : "", ".");
  }
  return [h("ul", { class: "alarm-list" }, ...a.items.map(i => h("li", {},
      h("span", { class: "st " + i.cls + (i.kind ? " " + i.kind : ""), text: i.line }),
      i.hint ? h("div", { class: "meta hint", text: i.hint }) : null))),
    a.cleared ? h("p", { class: "meta", text: `${a.cleared} cleared` }) : null,
    a.escalations ? h("p", { class: "meta" }, `${a.escalations} escalation${a.escalations > 1 ? "s" : ""} over the run `,
                      tip("run.escalation", "escalations")) : null,
    ...a.badges.map(b => h("span", { class: "badge", text: b }))];
}

// One data-driven line linking strength oscillation to the trust region; its
// inputs are in the hover.
function synthesisLine(s) {
  if (!s) return null;
  return h("p", { class: "synthesis" }, h("span", { class: "st " + s.cls, text: s.text, title: s.inputs.join("\n") }));
}

function ckptTable(rows) {
  if (!rows.length) return emptyState({ why: "No checkpoints indexed yet." });
  return h("div", { class: "table-wrap" }, h("table", { class: "data compact" },
    h("thead", {}, h("tr", {}, ...[["Step", "common.step"], ["Cycle", "common.cycle"],
      ["Hash", "run.ckpt.hash"], ["Present", "run.ckpt.present"], ["Created", "run.ckpt.created"],
      ["Elo (refit)", "run.ckpt.elo"]]
      .map(([t, id], i) => thx(t, "@" + id, { class: [0, 1].includes(i) ? "num" : "" })))),
    h("tbody", {}, ...rows.map(c => h("tr", {},
      h("td", { class: "num", text: c.step_text }), h("td", { class: "num", text: c.cycle ?? "–" }),
      h("td", { class: "mono", text: c.hash || "–" }),
      h("td", {}, h("span", { class: "st " + (c.present ? "ok" : "muted"), text: c.present ? "yes" : "pruned" })),
      h("td", { class: "muted", text: (c.created || "").replace("T", " ").slice(0, 16) }),
      h("td", {}, c.elo || "–", c.elo_ci ? h("span", { class: "ci", text: " " + c.elo_ci }) : null))))));
}

function segItems(segs) {
  return segs.map(e => h("li", {},
    e.cls ? h("span", { class: "st " + e.cls, "aria-label": e.cls }) : null,
    h("span", { class: "seg-word", text: e.word }),
    e.unplaced ? null
      : h("span", { class: "meta", text: ` c${e.cycle ?? "–"} · step ${e.step_text}` +
                                         (e.by_cycle ? " (the cycle's step)" : "") }),
    e.detail ? h("span", { class: "seg-detail", text: " · " + e.detail }) : null));
}

// The lane above already shows every placed event; the list that names what
// changed is folded behind "List". Events with no step and no known cycle are
// not on the lane: they are listed apart as "Unplaced (n)", as under every
// other lane.
function segmentList(segs) {
  if (!segs.length) return h("p", { class: "muted", text: "No lifecycle changes logged." });
  const placed = segs.filter(e => !e.unplaced), loose = segs.filter(e => e.unplaced);
  const open = readState().evl === "1";            // evl=1: the list stays open
  const fold = h("details", { class: "seg-fold", open: open || null },
    h("summary", { text: `List (${segs.length})`,
                   title: "What changed at each event: config keys, fork source, failure" }),
    placed.length ? h("ul", { class: "seg-list" }, ...segItems(placed)) : null,
    loose.length ? [h("p", { class: "unplaced-h", text: `Unplaced (${loose.length}): no step or cycle logged` }),
                    h("ul", { class: "seg-list unplaced" }, ...segItems(loose))] : null);
  fold.addEventListener("toggle", () => writeState({ evl: fold.open ? "1" : "" }, { replace: true }));
  return fold;
}

function card(title, help, ...body) {
  return h("section", { class: "panel" }, titleRow(title, help), ...body);
}

async function render(el, state) {
  const run = state.run || (state.r || [])[0];
  if (!run) {
    el.replaceChildren(h("h1", { text: "Run" }), emptyState({
      why: "No run picked.", next: "Open a run from the Runs page." }));
    return;
  }
  let p;
  if (el.dataset.run !== run) el.replaceChildren();     // another run: no stale page under the skeleton
  el.dataset.run = run;
  loadingView(el, run);                // the run's name + a skeleton until the page arrives
  try {
    p = await api("/api/view/run/page?" + qs({ runs: [run] }));
  } catch (e) { el.replaceChildren(h("h1", { text: run }), errorBox(e)); return; }
  const keep = keepCharts(el);
  const done = () => render(el, readState());
  // the notes box is one line until a note exists
  const [notes, reps] = await Promise.all([notesCard(run, p.checkpoints, done, { compact: true }),
                                           replaysCard(run)]);
  const hd = p.header;
  const markSeen = serverOnly(h("button", { class: "small", text: "Mark seen",
    title: "Remember this run's state as seen (a refresh is not a visit)",
    onclick: async () => {
      try {
        await api("/api/action/runs/seen", { method: "POST", body: JSON.stringify({ runs: [run] }),
                                             headers: { "Content-Type": "application/json" } });
        render(el, readState());
      } catch (e) { toast(String(e.message || e)); }
    } }));
  const lineage = hd.parent ? h("span", {}, " · fork of ",
    h("a", { href: `#v=run&run=${hd.parent_run}`, class: "run-link", text: hd.parent })) : null;
  // (replaceChildren prints a null as text: filter the optional blocks)
  el.replaceChildren(...[
    h("div", { class: "view-head" }, h("h1", { class: "mono", text: run }),
      h("button", { class: "small", text: "Open in Health", title: "Health with only this run selected",
                    onclick: () => writeState({ v: "health", r: [run] }) })),
    h("p", { class: "run-sub" },
      h("span", { class: "mono", text: `c${hd.cycle ?? "–"} · step ${hd.step_text}` }),
      ` · ${hd.games_text} games · ${hd.last_cycle}`, lineage,
      h("span", { class: "meta", text: ` · ${hd.module || ""}` }),
      hd.tags.length ? h("span", { class: "meta", text: ` · tags: ${hd.tags.join(", ")}` }) : null),
    hd.doc ? h("p", { class: "meta", text: hd.doc }) : null,
    ...healthStrip(p),
    synthesisLine(p.synthesis),
    h("div", { class: "grid g2" },
      card("Strength", "@run.strength", ...strengthBlock(p.strength, p.headline)),
      card("Alarms", "@run.alarms",
           ...[alarmsBlock(p.alarms)].flat())),
    h("div", { class: "grid g2" },
      card("Recent checkpoints", "@run.checkpoints",
           ckptTable(p.checkpoints)),
      card("Since last look", "@run.since",
           h("p", {}, h("span", { class: p.since.changed ? "" : "muted", text: p.since.text }), " ", markSeen),
           // plain words first, the technical text and the fix behind (?)
           p.warnings.length ? h("ul", { class: "warn-list" }, ...p.warnings.map(w =>
             h("li", { class: "st warn", "data-code": w.code || "" },
               w.plain ? [sentence(w.plain), " ", info([w.text, w.fix ? "Fix: " + w.fix : ""].filter(Boolean),
                                                       { label: "Technical detail" })]
                       : w.text)))
             : h("p", { class: "muted", text: "No data-quality warning." }))),
    card("Events", "@run.events",
         chart("/api/figure/events/lane?" + qs({ runs: [run] }), { key: "lane", keep }),
         segmentList(p.segments)),
    h("div", { class: "grid g2 notes-row" }, notes, reps)].filter(Boolean));
}

export default {
  mount(el, state) { return render(el, state); },
  update(el, state) { return render(el, state); },
  async refresh(el, state) { await render(el, state); reloadCharts(el); },
};
