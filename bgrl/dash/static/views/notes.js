// Notes, saved views and replay links. Not a page of its own: the Run page
// and the header use these pieces. Every rule (validation, latest wins, what is replayable) lives in
// bgrl/dash/notes.py, replays.py and views/notes.py; this posts and draws.
// Notes are plain text: the dashboard monitors runs, it records no decisions.
import { api, h, qs, emptyState, titleRow, toast, serverOnly, SNAPSHOT } from "bgrl-dash/lib.js";

const JSON_HDR = { "Content-Type": "application/json" };

// POST /api/notes
export async function postNote(body) {
  return api("/api/notes", { method: "POST", body: JSON.stringify(body), headers: JSON_HDR });
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied", 2000); }
  catch { toast(text, 10000); }
}

function copyBtn(text, label = "Copy") {
  return h("button", { type: "button", class: "small", text: label, onclick: () => copy(text) });
}

// ---- the notes card ----------------------------------------------------------
function noteRow(n, run, data, done) {
  const edit = serverOnly(h("button", { type: "button", class: "small link", text: "Edit",
    onclick: ev => { ev.target.closest("li").replaceChildren(form(run, data, done, n)); } }));
  const del = serverOnly(h("button", { type: "button", class: "small link", text: "Delete",
    title: "Adds a tombstone; the file keeps the note",
    onclick: async () => {
      try { await postNote({ run, tombstone: n.id }); done(); }
      catch (e) { toast(String(e.message || e)); }
    } }));
  return h("li", { class: "note-item", "data-note": n.id },
    h("div", { class: "note-head" },
      h("span", { class: "meta", text: n.where }),
      h("span", { class: "meta", text: n.when + (n.edited ? " · edited" : "") }),
      n.view_url ? h("a", { href: n.view_url, class: "small", text: "Open the view",
                            title: "The page this note was written on" }) : null,
      edit, del),
    h("p", { class: "note-text", text: n.text }));
}

// A new note (or an edit of `old`: it supersedes it).
function form(run, data, done, old = null) {
  const ck = h("select", { "aria-label": "Checkpoint" },
    h("option", { value: "", text: "the run" }),
    ...(data.ckpts || []).map(c => h("option", { value: String(c.step),
      text: `checkpoint ${c.step_text}` + (c.cycle != null ? ` · c${c.cycle}` : ""),
      selected: old && old.step === c.step })));
  const text = h("textarea", { rows: 2, placeholder: "What and why", "aria-label": "Text" });
  text.value = old ? old.text || "" : "";
  const save = h("button", { type: "button", class: "small", text: old ? "Save edit" : "Add",
    onclick: async () => {
      const body = { run, text: text.value, view_url: location.hash || "#" };
      if (ck.value) {
        const c = data.ckpts.find(x => String(x.step) === ck.value);
        body.step = Number(ck.value);
        if (c && c.cycle != null) body.cycle = c.cycle;
      }
      if (old) body.supersedes = old.id;
      try { await postNote(body); done(); }
      catch (e) { toast(String(e.message || e)); }
    } });
  const cancel = old ? h("button", { type: "button", class: "small link", text: "Cancel",
                                     onclick: () => done() }) : null;
  return h("div", { class: "note-form" }, ck, text, serverOnly(save), cancel);
}

// The Run page card: the add form, then the live notes (newest first).
// compact: with no note yet the card is one line and an "Add a note" button
// that opens the form (no empty box on the Run page).
export async function notesCard(run, ckpts, done, { compact = false } = {}) {
  let d;
  try { d = await api("/api/view/notes/list?" + qs({ runs: [run] })); }
  catch (e) { return h("section", { class: "panel" }, titleRow("Notes", "@run.notes"),
                       h("p", { class: "meta", text: String(e.message || e) })); }
  const data = { ...d, ckpts };
  const list = d.runs[run] || [];
  if (compact && !list.length && !d.skipped) {
    const line = h("p", { class: "muted note-empty" }, "No notes on this run yet.",
      SNAPSHOT ? null : h("button", { type: "button", class: "small add-note", text: "Add a note",
        onclick: () => line.replaceWith(form(run, data, done)) }));
    return h("section", { class: "panel notes-card compact" }, titleRow("Notes", d.help), line);
  }
  return h("section", { class: "panel notes-card" },
    titleRow("Notes", d.help),
    SNAPSHOT ? null : form(run, data, done),
    list.length ? h("ul", { class: "note-list" }, ...list.map(n => noteRow(n, run, data, done)))
                : h("p", { class: "muted", text: "No notes on this run yet." }),
    d.skipped ? h("p", { class: "st warn", text: `${d.skipped} unreadable line(s) in the notes file were skipped` }) : null);
}

// ---- replay links --------------------------------------------------------------
function cmdRow(label, cmd, why) {
  return h("li", { class: cmd ? "replay-item" : "replay-item off", title: why || "" },
    h("span", { text: label }),
    cmd ? [" ", copyBtn(cmd, "Copy command"), h("pre", { class: "cmd", text: cmd })]
        : h("span", { class: "meta", text: " · " + why }));
}

export async function replaysCard(run) {
  let d;
  try { d = await api("/api/view/notes/replays?" + qs({ runs: [run] })); }
  catch (e) { return h("section", { class: "panel" }, titleRow("Replays", "@run.replays"),
                       h("p", { class: "meta", text: String(e.message || e) })); }
  const items = [];
  for (const c of d.crashes) {
    items.push(cmdRow(`Crash · round ${c.round ?? "?"} · game ${c.game_idx ?? "?"} · ` +
                      `${c.error_type}${c.error ? ": " + c.error : ""}`, c.command, c.why));
  }
  for (const m of d.abandoned_missing) {
    items.push(cmdRow(`${m.n} abandoned game${m.n > 1 ? "s" : ""} · round ${m.round}`, null, m.why));
  }
  for (const t of d.truncated) {
    const why = Object.entries(t.reasons).map(([k, v]) => `${v} ${k}`).join(", ");
    const label = `${t.n} truncated of ${t.games} · round ${t.round} (${why})`;
    if (!t.present) { items.push(cmdRow(label, null, t.why)); continue; }
    if (!t.scanned) {
      items.push(h("li", { class: "replay-item" }, h("span", { text: label }),
        h("span", { class: "meta", text: " · find the games once (reads the whole shard, CPU): " }),
        copyBtn(t.scan_command, "Copy scan command"), h("pre", { class: "cmd", text: t.scan_command })));
      continue;
    }
    items.push(h("li", { class: "replay-item" }, h("span", { text: label }),
      h("ul", {}, ...t.items.map(g => cmdRow(`game ${g.game_idx} · ${g.reason}`, g.command))),
      t.more ? h("p", { class: "meta", text: `and ${t.more} more` }) : null));
  }
  return h("section", { class: "panel replays-card" }, titleRow("Replays", d.help),
    items.length ? h("ul", { class: "replay-list" }, ...items)
                 : emptyState({ why: "No crashed, abandoned or truncated game in this run." }));
}

// ---- saved views (header) -------------------------------------------------------
export async function savedViews() {
  try { return (await api("/api/view/notes/views")).views || {}; } catch { return {}; }
}

export async function saveView(name, hash) {
  return api("/api/action/views/save", { method: "POST", headers: JSON_HDR,
                                         body: JSON.stringify({ name, hash }) });
}

export async function deleteView(name) {
  return api("/api/action/views/delete", { method: "POST", headers: JSON_HDR,
                                           body: JSON.stringify({ name }) });
}
