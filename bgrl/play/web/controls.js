// controls.js -- boot, the poll loop, actions (moves, clicks, selection,
// macros, undo, branch, save/load, playback) and the controls row.

import { Api } from "/web/api.js";
import * as store from "/web/store.js";
import { click as pathClick } from "/web/paths.js";
import { refreshLayers, renderBoard, runQuery } from "/web/board.js";
import { renderActionBar } from "/web/actionbar.js";
import { refreshDiagnostics, renderBanners, renderDiagnostics, renderInfo, renderLog,
  renderPrompt, renderStatus } from "/web/panels.js";
import { renderHistory } from "/web/history.js";
import { openSetup } from "/web/setup.js";
import { renderCurtain } from "/web/curtain.js";
import { memberForAnchor, renderSelect, selectionGroups, toggle } from "/web/select.js";

const $ = (id) => document.getElementById(id);
const api = new Api();
let stopPoll = null;

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 4000);
}

function fail(e) {
  if (e && e.code === "stale_version" && e.details && e.details.snapshot) {
    applySnapshot(e.details.snapshot);
    toast("the position changed; refreshed");
    return;
  }
  toast(e && e.message ? `${e.code || "error"}: ${e.message}` : String(e));
}

// ---------------------------------------------------------------- data flow
async function applySnapshot(snapshot) {
  const s = store.get();
  const patch = { live: snapshot, prefix: [], chooser: null, query: null };
  if (s.cursor === null) patch.snapshot = snapshot;
  if (!s.live || s.live.version !== snapshot.version || s.live.history_epoch !== snapshot.history_epoch) {
    patch.selection = null;
  }
  store.set(patch);
  await refreshSide();
}

async function refreshSide() {
  const s = store.get();
  try {
    const [log, history] = await Promise.all([api.log(), api.history()]);
    const patch = { log: log.events, history };
    if (!s.meta.render) {
      const obs = await api.state({ forms: "json,text",
        at_ply: s.cursor === null ? undefined : s.cursor });
      patch.text = obs.forms.text;
    }
    store.set(patch);
    await refreshLayers(api, store.get(), store.set);
    await refreshDiagnostics(api, store.get(), store.set);
  } catch (e) { fail(e); }
}

async function startSession(sid, token) {
  api.sid = sid;
  api.token = token;
  try { sessionStorage.setItem("bgrl:" + store.get().meta.game, JSON.stringify({ sid, token })); }
  catch { /* storage may be unavailable */ }
  store.set({ sid, token, cursor: null, layers: { key: null }, selection: null, log: [] });
  const obs = await api.state({ forms: "json" });
  await applySnapshot(obs.snapshot);
  if (stopPoll) stopPoll();
  stopPoll = api.poll(() => (store.get().live ? store.get().live.version : -1),
    async (o) => { await applySnapshot(o.snapshot); }, fail);
}

// ---------------------------------------------------------------- actions
const v = () => store.get().live.version;

async function post(tail, body) {
  store.set({ busy: true });
  try {
    const d = await api.post(tail, { version: v(), ...body });
    if (d && d.snapshot) await applySnapshot(d.snapshot);
    return d;
  } catch (e) { fail(e); return null; }
  finally { store.set({ busy: false }); }
}

const act = {
  move: (id) => post("/move", { move_ref: id }),
  async anchor(a) {
    const s = store.get();
    if (s.cursor !== null || !s.snapshot || s.snapshot.curtain) return;
    const legal = s.snapshot.legal;
    for (const info of selectionGroups(legal)) {
      const key = memberForAnchor(legal, info.group, a);
      if (key !== undefined) {
        const cur = s.selection && s.selection.group === info.group ? s.selection
          : { group: info.group, members: [] };
        store.set({ selection: toggle(cur, info, key) });
        return;
      }
    }
    const r = pathClick(legal, s.prefix, a);
    if (r.kind === "submit") return act.move(r.id);
    if (r.kind === "prefix") return store.set({ prefix: r.prefix, chooser: null });
    if (r.kind === "choose") {
      return store.set({ prefix: r.prefix, chooser: r.ids.map((id) => {
        const m = legal.find((x) => x.id === id);
        return { label: m.label, run: () => act.move(id) };
      }) });
    }
    try {                                     // no single-ply path: multi-ply macros
      const ms = (await api.macros(a)).macros;
      if (ms.length === 1) return act.macro(ms[0].id);
      if (ms.length) {
        store.set({ chooser: ms.map((m) => ({ label: m.label, run: () => act.macro(m.id) })) });
      }
    } catch (e) { fail(e); }
  },
  async macro(id) {
    const d = await post("/macro", { macro_id: id });
    if (d && d.stopped !== "complete") toast(`macro stopped after ${d.applied}/${d.total}: ${d.stopped}`);
  },
  setSelection: (sel) => store.set({ selection: sel }),
  confirmSelection: (sel) => post("/select", { group: sel.group, members: sel.members }),
  async cursor(ply) {
    const s = store.get();
    if (ply === null || (s.live && ply >= s.live.head_ply)) {
      store.set({ cursor: null, snapshot: s.live, prefix: [], chooser: null });
    } else {
      try {
        const obs = await api.state({ forms: "json", at_ply: ply });
        store.set({ cursor: ply, snapshot: obs.snapshot, prefix: [], chooser: null, query: null });
      } catch (e) { fail(e); return; }
    }
    await refreshSide();
  },
  async branch(ply) {
    store.set({ cursor: null });
    await post("/branch", { ply });
  },
  async variation(path) {
    store.set({ cursor: null });
    await post("/variation", { path });
  },
  confirmCurtain: (seat) => post("/settings", { curtain_confirm: seat }),
};

// ---------------------------------------------------------------- controls row
function button(label, title, fn, disabled = false) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  b.title = title;
  b.disabled = disabled || store.get().busy;
  b.addEventListener("click", fn);
  return b;
}

function lastFlagged(s) {
  const p = s.history && s.history.plies;
  return p && p.length ? p[p.length - 1].blocks_undo : false;
}

function renderControls(el, s) {
  const snapshot = s.live;
  if (!snapshot) { el.innerHTML = ""; return; }
  const over = !!snapshot.over;
  const manual = snapshot.playback.mode === "manual";
  const items = [
    button("Undo", snapshot.undo_depth ? "take back your last move" : "nothing you may undo"
      + (lastFlagged(s) ? " (the last ply revealed information)" : ""),
    () => post("/undo", {}), !snapshot.undo_depth),
    button("Step", "let the next agent move", () => post("/step", { n: 1 }),
      !(manual && snapshot.awaiting.kind === "agent")),
    button(manual ? "Auto" : "Manual", "agents move automatically / on Step",
      () => post("/settings", { playback: { mode: manual ? "auto" : "manual", delay_ms: snapshot.playback.delay_ms } })),
    button("Resign", "give up this game", () => { if (confirm("Resign this game?")) post("/resign", {}); }, over),
    button("Restart", "new game, same settings", () => post("/restart", { same_seed: false })),
    button(snapshot.play_mode === "diagnostic" ? "Normal" : "Diagnostic",
      "diagnostic mode undoes through anything",
      () => post("/settings", { play_mode: snapshot.play_mode === "diagnostic" ? "normal" : "diagnostic" })),
    button("Save", "save the game on the server", async () => {
      const name = prompt("save name ([A-Za-z0-9_.-])", "game");
      if (!name) return;
      try { await api.post("/save", { name }); toast("saved " + name); } catch (e) { fail(e); }
    }),
    button("Load", "load a saved game", async () => {
      try {
        const names = (await api.saves()).map((x) => x.name);
        const name = prompt("load which save?\n" + names.join("\n"), names[names.length - 1] || "");
        if (name) await post("/load", { name });
      } catch (e) { fail(e); }
    }),
  ];
  const orients = (s.meta && s.meta.orientations) || [];
  if (orients.length > 1) {
    items.push(button("Rotate", "change the board orientation", async () => {
      const i = orients.indexOf(s.settings.orientation);
      store.set({ settings: { ...s.settings, orientation: orients[(i + 1) % orients.length] } });
      await refreshLayers(api, store.get(), store.set);
    }));
  }
  const toggle = (key) => async () => {
    store.set({ settings: { ...store.get().settings, [key]: !store.get().settings[key] } });
    await refreshSide();
  };
  items.push(button(s.settings.diag ? "Hide diagnostics" : "Diagnostics",
    "the model's view of this decision (your own seat; other seats need a reveal)", toggle("diag")));
  if (s.meta && s.meta.render) {
    items.push(button(s.settings.heat ? "Heat off" : "Heat", "policy mass on the board", toggle("heat")));
    items.push(button(s.settings.sal ? "Saliency off" : "Saliency",
      "occlusion saliency of your value on the board (blue helps, orange hurts)", toggle("sal")));
  }
  if ((snapshot.submitted || []).length) {
    items.unshift(button("Withdraw", "take back your choice before the round commits",
      () => post("/withdraw", {})));
  }
  if (s.chooser) items.unshift(button("Esc", "clear the click path", store.clearGesture));
  el.replaceChildren(...items);
}

function renderChooser(el, s) {
  if (!s.chooser) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  el.innerHTML = "<span>choose: </span>";
  for (const c of s.chooser) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = c.label;
    b.addEventListener("click", () => { store.clearGesture(); c.run(); });
    el.appendChild(b);
  }
}

// ---------------------------------------------------------------- render + boot
function render(s) {
  $("game-title").textContent = s.meta ? s.meta.game : "bgrl";
  renderStatus($("status"), s);
  renderBanners($("banners"), s);
  renderBoard($("board"), s, {
    onAnchor: (a) => act.anchor(a),
    onHover: (a) => { if (store.get().hover !== a) store.set({ hover: a }); },
    onQuery: (a, on, mods) => runQuery(api, store.get, store.set, a, on, mods),
    describe: { version: () => (store.get().snapshot || {}).version,
      text: async (a) => (await api.describeAnchor(a, store.get().cursor)).text },
  });
  renderChooser($("chooser"), s);
  renderSelect($("selectbar"), s, act);
  renderActionBar($("actionbar"), s, act.move);
  renderControls($("controls"), s);
  renderHistory($("historybar"), s, act);
  renderPrompt($("prompt"), s);
  renderInfo($("info"), s);
  renderDiagnostics($("diag"), s);
  renderLog($("log"), s);
  renderCurtain($("curtain"), s, act.confirmCurtain);
}

async function newGame() {
  const d = await openSetup($("setup"), store.get().meta, api);
  if (d) await startSession(d.sid, d.tokens.host);
}

export async function boot() {
  store.subscribe(render);
  const meta = await api.meta();
  store.set({ meta });
  document.title = meta.game + " -- bgrl";
  $("btn-new").addEventListener("click", () => newGame().catch(fail));
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { store.clearGesture(); store.set({ selection: null, query: null }); }
  });
  const frag = new URLSearchParams(location.hash.slice(1));
  if (frag.get("sid")) {
    history.replaceState(null, "", location.pathname);
    return startSession(frag.get("sid"), frag.get("t"));
  }
  try {
    const saved = JSON.parse(sessionStorage.getItem("bgrl:" + meta.game) || "null");
    if (saved && saved.sid) {
      try { return await startSession(saved.sid, saved.token); } catch { /* gone: new game */ }
    }
  } catch { /* storage unavailable */ }
  return newGame();
}
