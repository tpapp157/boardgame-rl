// store.js -- the one store: everything the page
// shows is a pure function of it; set() merges a patch and notifies.

const state = {
  meta: null,          // GET /meta
  sid: null,
  token: null,
  snapshot: null,      // the principal's Snapshot (live or at the cursor)
  live: null,          // the latest live Snapshot (version tracking)
  log: [],             // filtered events
  history: null,       // GET /history
  cursor: null,        // null = live, else a ply being viewed
  prefix: [],          // click path so far
  selection: null,     // {group, members: [key...]} in set-selection mode
  chooser: null,       // [{label, run}] when a click is ambiguous
  layers: { key: null, static: null, dynamic: null },
  settings: { orientation: null, diag: false, heat: false, sal: false },
  diag: null,          // GET /diagnostics payload, or {error}
  hover: null,         // anchor id under the pointer
  query: null,         // QueryResult on the board (+ pinned)
  busy: false,
};
const subs = [];

export function get() { return state; }

export function set(patch) {
  Object.assign(state, patch);
  for (const fn of subs) fn(state);
}

export function subscribe(fn) { subs.push(fn); }

export function clearGesture() {
  set({ prefix: [], chooser: null });
}
