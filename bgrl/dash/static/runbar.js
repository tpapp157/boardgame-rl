// The shared run bar: one bar under the header on EVERY view that takes runs.
// It IS the legend: each selected run is a chip with its colour swatch, name
// and alarm light.
// Colours come from the server (bgrl/dash/colours.py: assigned on first
// selection, unique within the selection; unselected runs are grey).
//
// ONE selection model. The selection lives in the hash (r=a,b, in order, 1-4
// runs) and is shared by every view; a view only says how many runs it takes
// (its ARITY, from the server's view registry, views/__init__.py VIEWS):
//   (1, 4)  Health, Strength, Curves, Game: every selected run is shown;
//   (2, 4)  Compare: the bar is the picker; fewer than 2 -> a hint;
//   (1, 1)  Pick, Cycling, Gallery: one FOCUS run (cr=, radio-like chips, ◉);
//           the other selected runs stay in the bar greyed as context, so
//           going back to Health finds them still selected.
// The "+ Add run" list filters by name and by facet value (what differs
// between the runs) and groups by the Runs table's grouping (rg=).
import { api, h, qs, setInView, writeState, readState, toast, SNAPSHOT, tip } from "bgrl-dash/lib.js";

const DEFAULT_RUNS = 2;         // selected when the link names none
const INLINE_MAX = 6;           // up to this many runs, unselected ones show as chips
export const MAX_RUNS = 4;

// The arity of a view entry ({id, arity: [min, max] | null}); null = no runs.
export function arityOf(view) {
  const a = view && view.arity;
  return Array.isArray(a) && a.length === 2 ? a : null;
}

// The selection for a state: known runs of r=, at most 4; when empty, the
// two most recently active. Written back to the hash (replace, no router run)
// so every view and a copied link agree. A link's pr= (one run for Pick)
// becomes the focus run (cr=).
export function normalizeSelection(state, shell, max = MAX_RUNS) {
  const cards = (shell.runs && shell.runs.runs) || [];
  const known = new Set(cards.map(c => c.run_id));
  let sel = (state.r || []).filter(r => known.has(r));
  sel = [...new Set(sel)].slice(0, max);
  if (!sel.length && cards.length) {
    const age = c => (c.activity && c.activity.age_s) ?? 1e12;
    sel = [...cards].sort((a, b) => age(a) - age(b) || a.run_id.localeCompare(b.run_id))
      .map(c => c.run_id).slice(0, Math.min(DEFAULT_RUNS, max));
  }
  const patch = {};
  if (state.pr) {
    if (sel.includes(state.pr) && !state.cr) { patch.cr = state.pr; state.cr = state.pr; }
    patch.pr = "";
    delete state.pr;
  }
  if (sel.join(",") !== (state.r || []).join(",")) patch.r = sel;
  if (Object.keys(patch).length) writeState(patch, { replace: true });
  state.r = sel;
  return sel;
}

// The focus run of a one-run view: cr= when it is selected, else the first.
export function focusRun(state, ids) {
  return state.cr && ids.includes(state.cr) ? state.cr : ids[0];
}

function glyph(st) {
  return h("span", { class: "st glyph " + (st.cls || "muted"), title: st.word || "",
                     "aria-label": st.word || "" });
}

// A selection change is POSTed: the server records a first-selected run's
// colour as its preference (a GET never writes dash.json). The
// hash changes first, so a failed POST costs only the remembered colour.
function setSel(next, extra = {}) {
  if (!next.length) { toast("Keep at least one run selected", 2500); return; }
  setInView({ r: next, ...extra });
  if (!SNAPSHOT) {
    api("/api/selection", { method: "POST", body: JSON.stringify({ runs: next }),
                            headers: { "Content-Type": "application/json" } })
      .catch(e => console.info("selection not saved", e));
  }
}

// Choosing a run in a one-run view makes it the focus: it joins the
// selection, or takes the old focus's place when the selection is full.
function chooseRun(id, sel, focus, max) {
  if (sel.includes(id)) { setInView({ cr: id }); return; }
  const next = sel.length < max ? [...sel, id] : sel.map(x => (x === focus ? id : x));
  setSel(next, { cr: id });
}

// "+ Add run": a search over run names AND facet values (the server's
// `search` text per run), grouped like the Runs table (rg=).
function addMenu(unselected, sel, max, d, onPick, single) {
  const full = !single && sel.length >= max;
  const wrap = h("span", { class: "add-run" });
  const btn = h("button", { type: "button", class: "chip add", text: single ? "+ Other run" : "+ Add run",
    "aria-haspopup": "listbox", "aria-expanded": "false", disabled: !unselected.length || null,
    title: full ? `At most ${max} runs; remove one first`
                : single ? "Show another run here" : "Add a run to the selection" });
  const list = h("div", { class: "add-list", role: "listbox", "aria-label": "Runs" });
  const search = h("input", { type: "search", placeholder: "Name or facet value…",
                              class: "add-search", "aria-label": "Find a run" });
  // a visible label, not only the placeholder
  const searchBox = h("label", { class: "ctl find-label add-find" },
    h("span", { class: "muted", text: "Find" }), search);
  const opts = (d.grouping && d.grouping.options) || [];
  const groupSel = opts.length ? h("select", { class: "add-group", "aria-label": "Group runs by" },
    h("option", { value: "", text: "No grouping" }),
    ...opts.map(o => h("option", { value: o.id, text: "By " + o.label }))) : null;
  if (groupSel) groupSel.value = opts.some(o => o.id === readState().rg) ? readState().rg : "";
  const item = r => h("button", { type: "button", class: "add-item", role: "option",
    disabled: full || null, "data-run": r.run, tabindex: "-1", "aria-selected": "false",
    title: r.facet_text || r.run,
    onclick: () => { close(); onPick(r.run); } },
    glyph(r.light), h("span", { class: "add-name", text: r.run }),
    h("span", { class: "meta", text: r.ago || r.light.word }));
  const fill = () => {
    const q = search.value.trim().toLowerCase();
    const hits = unselected.filter(r => !q || (r.search || r.run.toLowerCase()).includes(q));
    const by = groupSel ? groupSel.value : "";
    const kids = [];
    if (!by) kids.push(...hits.map(item));
    else {
      const seen = new Map();
      for (const r of hits) {
        const g = (r.groups && r.groups[by]) || "–";
        if (!seen.has(g)) seen.set(g, []);
        seen.get(g).push(r);
      }
      // listbox > group (named by its visible heading) > option
      let gi = 0;
      for (const [g, rs] of seen) {
        const hid = `add-group-${++gi}`;
        kids.push(h("div", { class: "add-group-box", role: "group", "aria-labelledby": hid },
          h("div", { class: "add-group-head meta", id: hid, role: "presentation", text: `${g} (${rs.length})` }),
          ...rs.map(item)));
      }
    }
    if (!kids.length) kids.push(h("div", { class: "meta", text: "No run matches." }));
    list.replaceChildren(...kids);
  };
  const pop = h("div", { class: "add-pop", hidden: true },
    ...[full ? h("div", { class: "meta", text: `At most ${max} runs are compared; remove one first.` }) : null,
        searchBox, groupSel, list].filter(Boolean));
  const close = () => { pop.hidden = true; btn.setAttribute("aria-expanded", "false");
                        document.removeEventListener("click", outside); };
  const outside = ev => { if (!wrap.contains(ev.target)) close(); };
  btn.addEventListener("click", ev => {
    ev.stopPropagation();
    if (!pop.hidden) { close(); return; }
    pop.hidden = false; btn.setAttribute("aria-expanded", "true"); fill(); search.focus();
    document.addEventListener("click", outside);
  });
  search.addEventListener("input", fill);
  // Arrow keys: Down from the search box enters the list; Up / Down /
  // Home / End move between the options; Up from the first goes back to the box.
  const options = () => [...list.querySelectorAll('[role="option"]:not(:disabled)')];
  const go = el => { if (!el) return; for (const o of options()) o.setAttribute("aria-selected", String(o === el));
                     el.focus(); };
  search.addEventListener("keydown", ev => {
    if (ev.key === "ArrowDown") { ev.preventDefault(); go(options()[0]); }
  });
  list.addEventListener("keydown", ev => {
    const os = options(), i = os.indexOf(document.activeElement);
    if (i < 0) return;
    if (ev.key === "ArrowDown") { ev.preventDefault(); go(os[Math.min(i + 1, os.length - 1)]); }
    else if (ev.key === "ArrowUp") { ev.preventDefault(); if (i === 0) search.focus(); else go(os[i - 1]); }
    else if (ev.key === "Home") { ev.preventDefault(); go(os[0]); }
    else if (ev.key === "End") { ev.preventDefault(); go(os[os.length - 1]); }
  });
  if (groupSel) groupSel.addEventListener("change", () => {
    writeState({ rg: groupSel.value }, { replace: true });     // shared with the Runs table
    fill();
  });
  pop.addEventListener("keydown", ev => { if (ev.key === "Escape") { close(); btn.focus(); } });
  wrap.append(btn, pop);
  return wrap;
}

// The hint at the bar's end: what the view does with the selection.
function hint(view, arity, sel) {
  const [lo, hi] = arity;
  if (lo === 1 && hi === 1) {
    return h("span", { class: "meta runbar-hint", text: sel.length > 1
      ? `◉ = shown in ${view.label}; the greyed runs stay selected for the other views`
      : `${view.label} shows one run` });
  }
  if (sel.length < lo) {
    const n = lo - sel.length;
    return h("span", { class: "st warn runbar-hint", role: "status",
                       text: `${view.label} needs ${lo}–${hi} runs: add ${n} more` });
  }
  return lo > 1 ? h("span", { class: "meta runbar-hint", text: `${view.label} takes ${lo}–${hi} runs` }) : null;
}

// Render the bar for a view entry {id, label, arity}; resolves to the bar
// payload (runs, colours).
export async function renderBar(el, state, view) {
  const arity = arityOf(view) || [1, MAX_RUNS];
  const single = arity[0] === 1 && arity[1] === 1;
  const sel = state.r || [];
  const d = await api("/api/view/runs/bar?" + qs({ sel }));
  const max = Math.min(d.max, arity[1] === 1 ? MAX_RUNS : arity[1]);
  const by = Object.fromEntries(d.runs.map(r => [r.run, r]));
  const focus = single ? focusRun(state, sel) : null;
  const chips = sel.filter(r => by[r]).map(id => {
    const r = by[id];
    const isFocus = id === focus;
    const context = single && !isFocus;
    const main = h("button", { type: "button", class: "chip-main",
      role: single ? "radio" : null,
      "aria-checked": single ? String(isFocus) : null,
      "aria-pressed": single ? null : "true",
      title: single ? (isFocus ? `${id}: the run ${view.label} shows` : `Show ${id} in ${view.label}`)
                    : `Remove ${id} from the selection`,
      // radio chips: one tab stop (the focus run), arrows move it
      tabindex: single ? (isFocus ? "0" : "-1") : null,
      "aria-keyshortcuts": sel.length > 1 ? "Delete" : null,
      onkeydown: ev => chipKey(ev, id, sel, single, focus),
      onclick: () => single ? setInView({ cr: id }) : setSel(sel.filter(x => x !== id)) },
      h("span", { class: "swatch", style: `background: var(${r.colour})` }),
      h("span", { class: "run-name", text: id }), glyph(r.light),
      isFocus ? h("span", { class: "focus-mark", text: "◉", title: "focus run", "aria-hidden": "true" }) : null);
    // × is for the mouse; the keyboard removes with Delete on the chip (one
    // tab stop per run)
    const rm = h("button", { type: "button", class: "chip-x", "aria-label": `Remove ${id}`, tabindex: "-1",
      title: `Remove ${id} from the selection`, text: "×",
      onclick: () => setSel(sel.filter(x => x !== id), single && isFocus ? { cr: "" } : {}) });
    return h("span", { class: "chip run-chip-sel" + (isFocus ? " focus" : "") + (context ? " context" : ""),
                       "data-run": id,
                       style: context ? null : `border-color: var(${r.colour})` },
      ...[main, sel.length > 1 ? rm : null].filter(Boolean));
  });
  const unselected = d.runs.filter(r => !sel.includes(r.run));
  const pick = id => (single ? chooseRun(id, sel, focus, max) : setSel([...sel, id]));
  const room = single || sel.length < max;
  const inline = d.runs.length <= INLINE_MAX && room
    ? unselected.map(r => h("button", { type: "button", class: "chip run-chip-off",
        "aria-pressed": "false", "data-run": r.run,
        title: single ? `Show ${r.run} in ${view.label}` : `Add ${r.run}`,
        onclick: () => pick(r.run) },
        h("span", { class: "swatch off" }), h("span", { class: "run-name", text: r.run }),
        glyph(r.light)))
    : [];
  const menu = d.runs.length > INLINE_MAX || (inline.length === 0 && unselected.length > 0);
  const group = h("span", { class: "runbar-chips", role: single ? "radiogroup" : "group",
                            "aria-label": single ? `The run ${view.label} shows` : "Selected runs" },
    ...chips);
  // (replaceChildren would print a null as text: build the list without them)
  el.replaceChildren(...[
    h("span", { class: "meta runbar-label", text: single ? "Run" : "Runs" }), tip("runbar.label", single ? "Run" : "Runs"), group, ...inline,
    menu ? addMenu(unselected, sel, max, d, pick, single) : null,
    hint(view, arity, sel)].filter(Boolean));
  el.dataset.arity = arity.join("-");
  el.dataset.view = view.id;
  el.hidden = false;
  // a snapshot is read-only: every chip button (select, remove, add) is
  // disabled and says why, so no remove button looks live
  if (SNAPSHOT) {
    for (const b of el.querySelectorAll("button")) {
      b.disabled = true;
      b.title = READ_ONLY_TIP;
    }
    el.classList.add("read-only");
  }
  // a keyboard action re-rendered the bar: keep the keyboard focus on a chip
  if (refocus) {
    const t = el.querySelector(`.run-chip-sel[data-run="${CSS.escape(refocus)}"] .chip-main`)
      || el.querySelector('.run-chip-sel .chip-main[tabindex="0"], .run-chip-sel .chip-main');
    refocus = null;
    if (t) t.focus();
  }
  return d;
}

const READ_ONLY_TIP = "read-only snapshot: changing the selection needs the live server (bgrl-dash serve)";

// Keyboard on a selected-run chip: arrows move the focus run of a one-run
// view (radio group); Delete / Backspace removes the run from the selection
// (the × button is mouse-only).
let refocus = null;
function chipKey(ev, id, sel, single, focus) {
  const i = sel.indexOf(id);
  if ((ev.key === "Delete" || ev.key === "Backspace") && sel.length > 1) {
    ev.preventDefault();
    refocus = sel[i + 1] || sel[i - 1] || null;
    setSel(sel.filter(x => x !== id), single && id === focus ? { cr: "" } : {});
    return;
  }
  if (!single) return;
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[ev.key];
  if (!step) return;
  ev.preventDefault();
  const next = sel[(i + step + sel.length) % sel.length];
  refocus = next;
  setInView({ cr: next });
}
