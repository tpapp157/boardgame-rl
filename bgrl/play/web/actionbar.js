// actionbar.js -- every legal move, grouped, keyboard-focusable with
// type-to-filter (the accessible alternative to clicking the board).

let filter = "";

export function renderActionBar(el, s, onMove) {
  const snapshot = s.snapshot;
  const legal = (snapshot && s.cursor === null && !snapshot.curtain) ? snapshot.legal : [];
  if (!legal.length) {
    el.innerHTML = "";
    return;
  }
  const f = filter.trim().toLowerCase();
  const shown = legal.filter((v) => !f || v.label.toLowerCase().includes(f)
    || (v.notation || "").toLowerCase().includes(f));
  const groups = new Map();
  for (const v of shown) {
    if (!groups.has(v.group)) groups.set(v.group, []);
    groups.get(v.group).push(v);
  }
  const box = document.createElement("div");
  const input = document.createElement("input");
  input.placeholder = `filter ${legal.length} moves (Enter plays the first)`;
  input.setAttribute("aria-label", "filter legal moves");
  input.value = filter;
  input.addEventListener("input", () => { filter = input.value; renderActionBar(el, s, onMove); });
  input.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && shown.length) { filter = ""; onMove(shown[0].id); }
    if (ev.key === "Escape") { filter = ""; renderActionBar(el, s, onMove); }
  });
  box.appendChild(input);
  for (const [g, vs] of groups) {
    const row = document.createElement("div");
    row.className = "group";
    if (g) row.innerHTML = `<span class="group-name"></span>`;
    if (g) row.firstChild.textContent = g;
    for (const v of vs) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = v.label;
      b.title = v.notation && v.notation !== v.label ? `${v.label} (${v.notation})` : v.label;
      b.setAttribute("aria-label", v.label);
      if (v.hints && v.hints.blocks_undo) b.title += " -- cannot be undone";
      b.addEventListener("click", () => { filter = ""; onMove(v.id); });
      row.appendChild(b);
    }
    box.appendChild(row);
  }
  const had = document.activeElement && el.contains(document.activeElement)
    && document.activeElement.tagName === "INPUT";
  el.replaceChildren(box);
  if (had) { input.focus(); input.setSelectionRange(filter.length, filter.length); }
}
