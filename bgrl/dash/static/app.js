// bgrl-dash page shell: header, hash router, lazy views, refresh / auto-poll,
// delta toast, stale banner.
//
// A view is an ES module under /static/views/ whose default export is
//   { mount(el, state, shell), update?(el, state, shell), refresh?(el, state, shell) }
// mount runs on the first visit; update on later hash changes while the
// view is shown (default: mount again); refresh after the Refresh button
// or a poll (default: re-fetch the view's charts).
//
// The nav comes from the server's view registry (/api/status .views, from
// bgrl/dash/views/__init__.py): only built views are shown; ?all=1 (a
// developer flag) shows the rest greyed.
//
// Modules are imported by the bare names "bgrl-dash/..." (index.html's import
// map points them at /static/; `bgrl-dash export` maps them to inlined
// copies, so the snapshot works under file://). In a snapshot (SNAPSHOT set)
// views outside it are greyed and server-only controls are disabled.
import { api, h, emptyState, errorBox, readState, writeState, reloadCharts,
         toast, onConnection, SNAPSHOT, serverOnly, datetime, setHelp } from "bgrl-dash/lib.js";
import { arityOf, normalizeSelection, renderBar } from "bgrl-dash/runbar.js";
import { savedViews, saveView, deleteView } from "bgrl-dash/views/notes.js";

// Filled from /api/status .views (id, label, built) by navigation().
export const VIEWS = [];
const SHOW_ALL = new URLSearchParams(location.search).get("all") === "1";

const POLL_MS = 60000;

// Shared with views: the latest /api/status and /api/runs answers.
export const shell = {
  status: null,
  runs: null,                 // {runs: [card...], now}
  versions: {},               // run -> version last shown
  card(id) { return (this.runs && this.runs.runs || []).find(c => c.run_id === id); },
  setState: writeState,
};

const mounted = new Map();    // view id -> {el, mod}
let current = null;

const inSnapshot = v => !SNAPSHOT || SNAPSHOT.views.includes(v.id);

// The nav: groups Monitor | Decide | Inspect from the registry (/api/status
// .nav_groups, each view's `group`), with a separator between groups; a view
// without a known group goes last.
function navigation(views, groups = []) {
  VIEWS.splice(0, VIEWS.length, ...views.filter(v => v.built || SHOW_ALL)
    .map(v => ({ ...v, module: v.built ? `bgrl-dash/views/${v.id}.js` : null })));
  const nav = document.getElementById("nav");
  // views with nav=false (the Run page) are routable but reached from links
  const link = v => h("a", {
    href: "#v=" + v.id, "data-view": v.id, class: v.module && inSnapshot(v) ? "" : "soon",
    title: !v.module ? `${v.label}: not built yet`
      : inSnapshot(v) ? v.label : `${v.label}: not in this snapshot`,
    onclick: ev => { ev.preventDefault(); writeState({ v: v.id }); },
  }, v.label);
  const shown = VIEWS.filter(v => v.nav !== false);
  const known = new Set(groups.map(g => g.id));
  const parts = [...groups.map(g => [g, shown.filter(v => v.group === g.id)]),
                 [null, shown.filter(v => !known.has(v.group))]].filter(([, vs]) => vs.length);
  const kids = [];
  parts.forEach(([g, vs], i) => {
    if (i) kids.push(h("span", { class: "nav-sep", "aria-hidden": "true" }));
    kids.push(h("span", { class: "nav-group", role: "group", "data-group": g ? g.id : "",
                          "aria-label": g ? g.label : "Other views" },
      ...[g ? h("span", { class: "nav-group-label", "aria-hidden": "true", text: g.label }) : null,
          ...vs.map(link)].filter(Boolean)));
  });
  nav.replaceChildren(...kids);
}

const notExported = {
  mount(el, state) {
    const v = VIEWS.find(x => x.id === state.v);
    el.replaceChildren(h("h1", { text: v.label }), emptyState({
      why: `The ${v.label} view is not in this snapshot.`,
      next: "Export it too, or open the live dashboard.",
      command: `bgrl-dash export --game ${SNAPSHOT.pkg} --view ${v.id}` }));
  },
};

const placeholder = {
  mount(el, state) {
    const v = VIEWS.find(x => x.id === state.v);
    el.replaceChildren(h("h1", { text: v ? v.label : state.v }), emptyState({
      why: `The ${v ? v.label : state.v} view is not built yet.`,
      next: "Pick a view from the bar above.",
    }));
  },
};

async function loadView(v) {
  if (!v || !v.module) return placeholder;
  if (!inSnapshot(v)) return notExported;
  try {
    return (await import(v.module)).default;
  } catch (e) {
    console.warn("view module failed", v.module, e);
    return { mount(el) { el.replaceChildren(errorBox(e)); } };
  }
}

async function route() {
  const state = readState();
  // #view=<name>: a saved view (user/dash.json) -> swap in its hash
  if (state.view !== undefined) {
    const sv = await savedViews();
    const hit = sv[state.view];
    if (hit) { history.replaceState(null, "", hit.hash); return route(); }
    toast(`No saved view named "${state.view}"`, 5000);
    writeState({ v: "runs", view: "" }, { replace: true });
    return route();
  }
  syncPoll();                 // ar= may have changed with the hash
  let v = VIEWS.find(x => x.id === state.v);
  if (!v) { writeState({ v: "runs" }, { replace: true }); v = VIEWS[0]; state.v = "runs"; }
  for (const a of document.querySelectorAll("#nav a")) {
    const on = a.dataset.view === v.id;
    a.classList.toggle("active", on);
    // the current page for assistive tech
    if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    // a nav that scrolls sideways (narrow screens) keeps the active link in view
    // (only the nav scrolls; the page never moves)
    const nav = a.closest("nav");
    if (on && nav && nav.scrollWidth > nav.clientWidth) {
      const l = a.offsetLeft - nav.offsetLeft, r = l + a.offsetWidth;
      if (l < nav.scrollLeft) nav.scrollLeft = l - 8;
      else if (r > nav.scrollLeft + nav.clientWidth) nav.scrollLeft = r - nav.clientWidth + 8;
    }
  }
  // the shared run bar: one selection for every view that takes runs; the
  // view's arity decides how the bar reads it
  const bar = document.getElementById("runbar");
  if (arityOf(v) && v.module) {
    normalizeSelection(state, shell);
    renderBar(bar, state, v).catch(e => console.warn("run bar", e));
  } else {
    bar.hidden = true;
  }
  const main = document.getElementById("main");
  let m = mounted.get(v.id);
  if (current && current !== v.id) mounted.get(current).el.hidden = true;
  if (!m) {
    const el = h("section", { class: "view", "data-view": v.id });
    main.append(el);
    m = { el, mod: await loadView(v) };
    mounted.set(v.id, m);
    current = v.id;
    try { await m.mod.mount(el, state, shell); } catch (e) { el.replaceChildren(errorBox(e)); }
  } else {
    const same = current === v.id;
    const y = window.scrollY;
    m.el.hidden = false;
    current = v.id;
    const fn = m.mod.update || m.mod.mount;
    try { await fn.call(m.mod, m.el, state, shell); } catch (e) { m.el.replaceChildren(errorBox(e)); }
    // An update inside the shown view keeps the reader's place.
    if (same && Math.abs(window.scrollY - y) > 1) window.scrollTo(0, y);
  }
}

// ---- header: data as of / refreshed / next cycle ----------------------------
function ago(s) {
  if (s === null || s === undefined || !isFinite(s)) return "?";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  if (s < 172800) return `${(s / 3600).toFixed(1)} h`;
  return `${Math.round(s / 86400)} d`;
}

function header() {
  const st = shell.status;
  if (st) {
    document.getElementById("game").textContent = st.display || st.game;
    document.getElementById("scope-detail").textContent = st.scope_detail || "";
    document.title = `${st.display || st.game} · training dashboard`;
    storeBanner();
  }
  const cards = (shell.runs && shell.runs.runs) || [];
  const ages = cards.map(c => c.activity && c.activity.age_s).filter(a => a !== null && a !== undefined);
  const parts = [];
  parts.push(ages.length ? `Data ${ago(Math.min(...ages))} old` : "No data yet");
  if (SNAPSHOT) {
    parts.push(`snapshot taken ${datetime(SNAPSHOT.taken)}`);
  }
  document.getElementById("asof").title = SNAPSHOT ? "" :
    `page refreshed ${datetime(Date.now() / 1000)}`;
  document.getElementById("asof").textContent = parts.join(" · ");
}

function remember(runs) {
  for (const c of (runs && runs.runs) || []) shell.versions[c.run_id] = c.version;
  fillIn(runs);
}

// On a cold start the server lists a run before it has read it (a
// "collecting" row); refresh quietly until every run is read.
const FILL_MS = 1500;
let fillTimer = null;
function fillIn(runs) {
  if (SNAPSHOT || fillTimer || !((runs && runs.runs) || []).some(c => c.collecting)) return;
  fillTimer = setTimeout(() => {
    fillTimer = null;
    if (busy) fillIn(shell.runs);
    else refresh({ quiet: true });
  }, FILL_MS);
}

async function loadBase() {
  shell.status = await api("/api/status");
  shell.runs = await api("/api/runs");
  try { setHelp(await api("/api/help")); } catch (e) { setHelp(null); }
  remember(shell.runs);
  header();
}

// ---- refresh + delta toast ----------------------------------------------------
let busy = false;
async function refresh({ quiet = false } = {}) {
  if (busy) return;
  busy = true;
  try {
    const since = Object.entries(shell.versions).map(([r, v]) => `${r}:${v}`).join(",");
    const d = await api("/api/refresh" + (since ? "?since=" + since : ""));
    const news = [];
    for (const [run, x] of Object.entries(d.runs || {})) {
      if (!x.known) continue;
      const bits = [];
      if (x.new_cycles) bits.push(`${x.new_cycles} cycle${x.new_cycles > 1 ? "s" : ""}`);
      if (x.new_ckpts) bits.push(`${x.new_ckpts} checkpoint${x.new_ckpts > 1 ? "s" : ""}`);
      if (x.new_episodes) bits.push(`${x.new_episodes} new alarm${x.new_episodes > 1 ? "s" : ""}`);
      if (bits.length) news.push(`${run}: +${bits.join(", +")}`);
    }
    shell.runs = await api("/api/runs");
    remember(shell.runs);
    header();
    if (news.length) toast(news.join(" · "));
    else if (!quiet) toast("No new data");
    const m = mounted.get(current);
    const cv = VIEWS.find(x => x.id === current);
    if (arityOf(cv)) {
      const st = readState();
      normalizeSelection(st, shell);
      renderBar(document.getElementById("runbar"), st, cv).catch(e => console.warn("run bar", e));
    }
    if (m) {
      if (m.mod.refresh) await m.mod.refresh(m.el, readState(), shell);
      else reloadCharts(m.el);
    }
  } catch (e) {
    if (!(e instanceof TypeError)) toast(String(e.message || e));
  } finally {
    busy = false;
  }
}

// ---- stale banner: keep the last data when the server is gone ----------------
function wireConnection() {
  const b = document.getElementById("banner");
  onConnection("down", () => {
    b.textContent = "The bgrl-dash server is unreachable; showing the last data. " +
                    "Restart `bgrl-dash serve` and press Refresh.";
    b.dataset.kind = "down";
    b.hidden = false;
  });
  onConnection("ok", () => { b.hidden = true; storeBanner(); });
}

// Another bgrl-dash on this store -> a standing warning.
function storeBanner() {
  const b = document.getElementById("banner");
  const text = shell.status && shell.status.banner;
  if (!text || (!b.hidden && b.dataset.kind !== "store")) return;   // "unreachable" wins
  b.textContent = text;
  b.dataset.kind = "store";
  b.hidden = false;
}

// Auto-refresh: ON by default; once the user changes it, their choice is kept
// in the hash (ar=1 / ar=0).
function autoRefreshWanted(state) { return state.ar !== "0"; }

let pollTimer = null;
let syncPoll = () => {};
function wirePoll() {
  const box = document.getElementById("autopoll");
  if (SNAPSHOT) { box.checked = false; serverOnly(box); return; }
  const tick = () => {
    if (box.checked && document.visibilityState === "visible") refresh({ quiet: true });
  };
  const arm = () => {
    clearInterval(pollTimer);
    pollTimer = box.checked ? setInterval(tick, POLL_MS) : null;
  };
  syncPoll = () => {
    const on = autoRefreshWanted(readState());
    if (on !== box.checked || (on && !pollTimer) || (!on && pollTimer)) { box.checked = on; arm(); }
  };
  box.addEventListener("change", () => { writeState({ ar: box.checked ? "1" : "0" }, { replace: true }); arm(); });
  document.addEventListener("visibilitychange", tick);
  syncPoll();
}

function wireButtons() {
  serverOnly(document.getElementById("refresh"));
  document.getElementById("refresh").addEventListener("click", () => refresh());
  document.getElementById("copylink").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(location.href); toast("Link copied", 2500); }
    catch { toast(location.href, 10000); }
  });
  wireSaveView();
  wireMenu();
}

// The "…" menu: below 1400 px the header's controls fold into it (style.css);
// above, the button is hidden and the controls show.
function wireMenu() {
  const btn = document.getElementById("more");
  const menu = document.getElementById("status-menu");
  const top = btn.closest("header");
  const set = open => { top.classList.toggle("menu-open", open);
                        btn.setAttribute("aria-expanded", String(open)); };
  btn.addEventListener("click", ev => {
    ev.stopPropagation();
    const open = !top.classList.contains("menu-open");
    set(open);
    if (open) { const f = menu.querySelector("button:not(:disabled), input:not(:disabled)"); if (f) f.focus(); }
  });
  menu.addEventListener("keydown", ev => {
    if (ev.key === "Escape" && top.classList.contains("menu-open")) { set(false); btn.focus(); }
  });
  document.addEventListener("click", ev => {
    if (top.classList.contains("menu-open") && !ev.target.closest("#status-menu, #more")) set(false);
  });
}

// ---- Save view: name the current hash; list, open and delete saved views ------
function linkFor(name) {
  return location.href.split("#")[0] + "#view=" + encodeURIComponent(name);
}

function wireSaveView() {
  const btn = document.getElementById("saveview");
  const pop = document.getElementById("saveview-pop");
  serverOnly(btn);
  const close = () => { pop.hidden = true; btn.setAttribute("aria-expanded", "false"); };
  const fill = async () => {
    const sv = await savedViews();
    const name = h("input", { type: "text", maxlength: 40, placeholder: "name, e.g. run health",
                              "aria-label": "View name" });
    const save = h("button", { type: "button", class: "small", text: "Save", onclick: async () => {
      try {
        await saveView(name.value.trim(), location.hash || "#v=runs");
        try { await navigator.clipboard.writeText(linkFor(name.value.trim())); } catch { /* shown below */ }
        toast(`Saved "${name.value.trim()}" · link copied`, 3000);
        fill();
      } catch (e) { toast(String(e.message || e)); }
    } });
    name.addEventListener("keydown", ev => { if (ev.key === "Enter") save.click();
                                             if (ev.key === "Escape") close(); });
    const names = Object.keys(sv);
    pop.replaceChildren(
      h("div", { class: "note-form" }, name, save),
      names.length ? h("ul", { class: "saved-list" }, ...names.map(n => h("li", {},
        h("a", { href: "#view=" + encodeURIComponent(n), text: n, onclick: close }),
        h("button", { type: "button", class: "small link", text: "Copy link",
                      onclick: async () => { try { await navigator.clipboard.writeText(linkFor(n)); toast("Link copied", 2000); }
                                             catch { toast(linkFor(n), 10000); } } }),
        h("button", { type: "button", class: "small link", text: "Delete",
                      onclick: async () => { try { await deleteView(n); fill(); } catch (e) { toast(String(e.message || e)); } } }))))
        : h("p", { class: "meta", text: "No saved views yet." }));
    name.focus();
  };
  btn.addEventListener("click", () => {
    if (!pop.hidden) { close(); return; }
    pop.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    fill();
  });
  document.addEventListener("click", ev => {
    if (!pop.hidden && !ev.target.closest(".saveview-wrap")) close();
  });
}

async function start() {
  if (SNAPSHOT && !location.hash) history.replaceState(null, "", SNAPSHOT.hash);
  wireConnection();
  wireButtons();
  wirePoll();
  try { await loadBase(); } catch (e) {
    document.getElementById("main").replaceChildren(errorBox(e));
    return;
  }
  navigation(shell.status.views || [], shell.status.nav_groups || []);
  window.addEventListener("hashchange", route);
  await route();
}

start();
