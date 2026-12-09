// history.js -- the history bar: per-client cursor (viewing the past),
// variations, branch from the cursor.

export function renderHistory(el, s, act) {
  const h = s.history;
  if (!h || !s.snapshot) { el.innerHTML = ""; return; }
  const box = document.createDocumentFragment();
  const live = document.createElement("button");
  live.type = "button";
  live.className = "ply" + (s.cursor === null ? " cursor" : "");
  live.textContent = "live";
  live.title = "back to the current position";
  live.addEventListener("click", () => act.cursor(null));
  for (const p of h.plies) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ply" + (s.cursor === p.ply ? " cursor" : "") + (p.blocks_undo ? " flag" : "");
    b.textContent = String(p.ply + 1);
    b.title = `ply ${p.ply}: ${p.seat === null ? "chance" : "P" + p.seat} ${p.label}`
      + (p.blocks_undo ? " (cannot be undone past here)" : "");
    b.addEventListener("click", () => act.cursor(p.ply));
    box.appendChild(b);
  }
  box.appendChild(live);
  if (s.cursor !== null && s.snapshot.undo_depth !== undefined) {
    const br = document.createElement("button");
    br.type = "button";
    br.textContent = "branch here";
    br.title = "continue from this position (the old line is kept as a variation)";
    br.addEventListener("click", () => act.branch(s.cursor));
    box.appendChild(br);
  }
  if (h.variations && h.variations.length) {
    // variation browsing: a button per kept line; clicking it makes
    // that line the main line and keeps the current one as a variation, so
    // the usual cursor browses it and switching back is one click.
    const v = document.createElement("span");
    v.className = "variations";
    v.textContent = "variations:";
    for (const x of h.variations) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ply var";
      const depth = (x.path || []).length;
      b.textContent = `${"›".repeat(Math.max(0, depth - 1))}@${x.at_ply + 1}+${x.length}`;
      b.title = `${x.length} plies diverging after ply ${x.at_ply}`
        + (depth > 1 ? " (nested)" : "") + ": switch to this line (the current line is kept)";
      b.addEventListener("click", () => act.variation(x.path));
      v.appendChild(b);
    }
    box.appendChild(v);
  }
  el.replaceChildren(box);
}
