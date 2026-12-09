// panels.js -- info tables from the view_json conventions,
// the prompt, the log with seat chips and since-my-turn, the banners.

const SEAT = ["#0072b2", "#d55e00", "#000000", "#f0e442", "#56b4e9", "#009e73", "#cc79a7",
  "#e69f00"];
const SKIP = new Set(["players", "columns", "public", "private", "prompt", "_grid", "_table",
  "_cards", "_layout", "_revealed"]);

function esc(v) {
  return String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function fmt(v) {
  if (v === null || v === undefined) return "";
  if (Array.isArray(v)) {
    return v.some(Array.isArray) ? v.map((x) => `[${fmt(x)}]`).join(" ") : v.map(fmt).join(", ");
  }
  if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${k}: ${fmt(x)}`).join("; ");
  return String(v);
}

export function chip(seat) {
  if (seat === null || seat === undefined) return "";
  const c = SEAT[seat % SEAT.length];
  const fg = [3, 4].includes(seat % SEAT.length) ? "#1a1a1a" : "#fff";
  return `<span class="chip" style="background:${c};color:${fg}">P${seat}</span>`;
}

function kv(title, obj) {
  const rows = Object.entries(obj || {}).map(([k, v]) =>
    `<tr><th>${esc(k)}</th><td>${esc(fmt(v))}</td></tr>`).join("");
  return rows ? `<h4>${esc(title)}</h4><table>${rows}</table>` : "";
}

function table(cols, rows) {
  const head = cols.map((c) => `<th>${esc(c)}</th>`).join("");
  const body = rows.map((r) => `<tr>${r.map((x) => `<td>${esc(fmt(x))}</td>`).join("")}</tr>`).join("");
  return `<table><tr>${head}</tr>${body}</table>`;
}

export function renderInfo(el, s) {
  const snapshot = s.snapshot;
  if (!snapshot) { el.innerHTML = ""; return; }
  const view = snapshot.view || {};
  let html = "";
  if (Array.isArray(view.players) && view.players.length) {
    const cols = view.columns || Object.keys(view.players[0]);
    html += table(cols, view.players.map((p) => cols.map((c) => p[c])));
  }
  html += kv("public", view.public);
  html += kv("private", view.private);
  if (view._revealed) html += kv("revealed", view._revealed);
  if (view._table && view._table.columns) html += table(view._table.columns, view._table.rows || []);
  const rest = Object.fromEntries(Object.entries(view).filter(([k]) => !SKIP.has(k)));
  html += kv("more", rest);
  const slots = (snapshot.slots || []).map((sl) =>
    `<tr><td>${sl.seats.map(chip).join("")}</td><td>${esc(sl.label)}${sl.thinking ? " (thinking)" : ""}${sl.forfeited ? " (forfeited)" : ""}</td></tr>`).join("");
  html += `<h4>seats</h4><table>${slots}</table>`;
  if (snapshot.over) {
    html += kv("result", { reason: snapshot.over.reason, ranking: snapshot.over.ranking,
      ...Object.fromEntries(Object.entries(snapshot.over.returns || {})) });
  }
  el.innerHTML = html;
}

export function renderPrompt(el, s) {
  const snapshot = s.snapshot;
  if (!snapshot) { el.textContent = ""; return; }
  const aw = snapshot.awaiting;
  let who = "";
  if (snapshot.over) who = "Game over";
  else if (aw.kind === "external" && snapshot.legal.length) who = "Your move";
  else if (aw.kind === "agent") who = "Waiting for " + aw.seats.map((x) => "P" + x).join(", ") + (aw.thinking ? " (thinking)" : "");
  else if (aw.kind === "external") who = "Waiting for " + aw.seats.map((x) => "P" + x).join(", ");
  // simultaneous round: who has chosen (public) and my own choice
  const sim = (aw.simultaneous || []).length && !snapshot.over;
  const mine = (snapshot.submitted || []).map((x) => `P${x.seat}: ${x.label}`).join(", ");
  const simLine = sim ? `<div class="sim">simultaneous: ${esc((aw.submitted || []).map((x) => "P" + x).join(", ") || "nobody")} chose`
    + (mine ? `; yours ${esc(mine)} (withdraw or pick again until all have chosen)` : "") + "</div>" : "";
  el.innerHTML = `<div>${esc(who)}</div>${simLine}<div>${esc(snapshot.prompt || "")}</div>`;
}

export function renderLog(el, s) {
  const mine = new Set((s.snapshot ? s.snapshot.since_my_turn : []).map((e) => e.seq));
  el.innerHTML = s.log.map((e) => {
    const cls = [mine.has(e.seq) ? "mine-since" : "", e.redacted ? "redacted" : ""].join(" ").trim();
    return `<li class="${cls}" value="${e.ply + 1}">${chip(e.seat)}${esc(e.text)}</li>`;
  }).join("");
  el.scrollTop = el.scrollHeight;
}

export function renderBanners(el, s) {
  const snapshot = s.snapshot;
  if (!snapshot) { el.innerHTML = ""; return; }
  const b = [];
  if (s.cursor !== null) b.push(["past", `PAST (ply ${s.cursor})`]);
  if (snapshot.play_mode === "diagnostic") b.push(["diagnostic", "DIAGNOSTIC"]);
  if (snapshot.spoiled) b.push(["spoiled", "SPOILED"]);
  if (s.history && s.history.variations && s.history.variations.length) b.push(["branched", "BRANCHED"]);
  if (snapshot.curtain) b.push(["curtain", "CURTAIN"]);
  if (snapshot.over) b.push(["over", "OVER"]);
  el.innerHTML = b.map(([c, t]) => `<span class="banner ${c}">${esc(t)}</span>`).join("");
}

// ---- diagnostics: the Analyzer table; the heat toggle asks the server for
// the 'mass' overlay on the board.
export async function refreshDiagnostics(api, s, set) {
  if (!s.settings.diag || !s.snapshot) { if (s.diag) set({ diag: null }); return; }
  try {
    const d = await api.diagnostics({ at_ply: s.cursor === null ? undefined : s.cursor,
      saliency: s.settings.sal ? 1 : undefined });
    set({ diag: d });
  } catch (e) {
    set({ diag: { error: `${e.code || "error"}: ${e.message || e}` } });
  }
}

const pct = (p) => (p === null || p === undefined ? "--" : (100 * p).toFixed(1) + "%");

function valueRows(title, values) {
  const rows = Object.entries(values || {}).map(([stream, bySeat]) =>
    `<tr><th>${esc(stream)}</th><td>${Object.entries(bySeat).map(([seat, x]) =>
      `${chip(Number(seat))} ${esc(Number(x).toFixed(3))}`).join(" ")}</td></tr>`).join("");
  return rows ? `<h4>${esc(title)}</h4><table>${rows}</table>` : "";
}

export function renderDiagnostics(el, s) {
  const d = s.diag;
  if (!s.settings.diag || !d) { el.innerHTML = ""; return; }
  if (d.error) { el.innerHTML = `<h3>Diagnostics</h3><div class="diag-error">${esc(d.error)}</div>`; return; }
  const moves = [...(d.moves || [])].sort((a, b) => b.prob - a.prob);
  const list = moves.slice(0, 12).map((m) =>
    `<tr class="${m.id === d.chosen ? "chosen" : ""}"><td>${esc(m.label)}</td>`
    + `<td class="bar"><span style="width:${(100 * m.prob).toFixed(1)}%"></span></td>`
    + `<td>${pct(m.prob)}</td></tr>`).join("");
  const more = moves.length > 12 ? `<tr><td colspan="3">+ ${moves.length - 12} more</td></tr>` : "";
  const head = `${chip(d.for_seat)} ${d.is_hint ? "hint: what the model would play" : "analysis"}`
    + ` (${esc((d.models || []).join(", "))})`;
  const summary = d.moves && d.moves.length
    ? `<div class="diag-sum">${d.n_legal} legal, uniform ${pct(d.uniform_prob)}, top1 ${pct(d.top1_prob)}, entropy ${Number(d.entropy).toFixed(2)}</div>`
    : `<div class="diag-sum">not this seat's decision</div>`;
  const hist = (d.value_history || []).length;
  const extras = (d.extras || []).map((x) =>
    `<tr><th>${esc(x.label)}</th><td>${esc(x.text !== undefined ? x.text : x.value)}</td></tr>`).join("");
  const sal = d.saliency;            // top occlusion deltas (+ = supports the seat)
  const salRows = sal ? (sal.items || []).slice(0, 8).map((x) =>
    `<tr><th>${esc(x.anchor || `${x.tensor}[${x.row}]`)}</th><td>${esc(Number(x.delta).toFixed(3))}</td></tr>`).join("") : "";
  const salHtml = sal ? `<h4>saliency (${esc(sal.stream)}, ${esc(sal.units)}${sal.truncated ? `, ${sal.truncated} rows over budget` : ""})</h4>`
    + (salRows ? `<table>${salRows}</table>` : `<div class="diag-sum">${esc(sal.reason || "no entity rows")}</div>`) : "";
  el.innerHTML = `<h3>Diagnostics</h3><div>${head}</div>${summary}`
    + (list ? `<table class="diag-moves">${list}${more}</table>` : "")
    // every seat's value as THIS seat's information set sees it: a belief,
    // not the other seats' own estimates
    + valueRows(`value as seen by P${d.for_seat}`, d.values)
    + (d.heuristic ? valueRows("heuristic", d.heuristic) : "")
    + (extras ? `<h4>extras</h4><table>${extras}</table>` : "")
    + salHtml
    + `<div class="diag-sum">value history: ${hist} plies</div>`;
}

export function renderStatus(el, s) {
  const snapshot = s.snapshot;
  el.textContent = snapshot ? `${snapshot.spec_summary} | ${snapshot.turn_unit} ${snapshot.turn} | ply ${snapshot.ply}/${snapshot.head_ply} | ${snapshot.phase || ""} | ${snapshot.device}` : "";
}
