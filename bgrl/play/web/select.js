// select.js -- set selection (hints.select = {group, key, min, max,
// multiset}) and the number widget (hints.widget = {kind: "number", value}).

export function selectionGroups(legal) {
  const g = new Map();
  for (const v of legal || []) {
    const sel = v.hints && v.hints.select;
    if (!sel || sel.done) continue;
    if (!g.has(sel.group)) g.set(sel.group, { group: sel.group, min: sel.min || 0,
      max: sel.max === undefined ? null : sel.max, multiset: !!sel.multiset, members: [] });
    g.get(sel.group).members.push({ key: sel.key, label: v.label });
  }
  return [...g.values()];
}

// Toggle a member (by key); multiset members count up to `max`.
export function toggle(selection, info, key) {
  const m = selection.members.slice();
  const i = m.indexOf(key);
  if (info.multiset) {
    if (info.max === null || m.length < info.max) m.push(key);
  } else if (i >= 0) m.splice(i, 1);
  else if (info.max === null || m.length < info.max) m.push(key);
  return { group: selection.group, members: m };
}

export function memberForAnchor(legal, group, anchor) {
  for (const v of legal || []) {
    const sel = v.hints && v.hints.select;
    if (sel && !sel.done && sel.group === group
        && (v.anchor_paths || []).some((p) => p[0] === anchor)) return sel.key;
  }
  return undefined;
}

export function renderSelect(el, s, act) {
  const legal = s.snapshot && s.cursor === null ? s.snapshot.legal : [];
  const groups = selectionGroups(legal);
  const nums = (legal || []).filter((v) => v.hints && v.hints.widget
    && v.hints.widget.kind === "number");
  if (!groups.length && !nums.length) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  el.innerHTML = "";
  for (const info of groups) {
    const cur = s.selection && s.selection.group === info.group ? s.selection
      : { group: info.group, members: [] };
    const head = document.createElement("div");
    head.textContent = `select ${info.group}: ${cur.members.length} chosen`
      + ` (${info.min}..${info.max === null ? "any" : info.max})`;
    el.appendChild(head);
    for (const m of info.members) {
      const b = document.createElement("button");
      b.type = "button";
      const n = cur.members.filter((k) => k === m.key).length;
      b.className = n ? "on" : "";
      b.textContent = m.label + (info.multiset && n ? ` x${n}` : "");
      b.addEventListener("click", () => act.setSelection(toggle(cur, info, m.key)));
      el.appendChild(b);
    }
    const ok = document.createElement("button");
    ok.type = "button";
    ok.className = "primary";
    ok.textContent = "Confirm";
    ok.disabled = cur.members.length < info.min
      || (info.max !== null && cur.members.length > info.max);
    ok.addEventListener("click", () => act.confirmSelection(cur));
    const clr = document.createElement("button");
    clr.type = "button";
    clr.textContent = "Clear";
    clr.addEventListener("click", () => act.setSelection(null));
    el.append(ok, clr);
  }
  if (nums.length) {
    const vals = nums.map((v) => Number(v.hints.widget.value));
    const inp = document.createElement("input");
    inp.type = "number";
    inp.min = Math.min(...vals);
    inp.max = Math.max(...vals);
    inp.value = inp.min;
    inp.setAttribute("aria-label", "number");
    const go = document.createElement("button");
    go.type = "button";
    go.textContent = "Play number";
    go.addEventListener("click", () => {
      const v = nums.find((x) => Number(x.hints.widget.value) === Number(inp.value));
      if (v) act.move(v.id);
    });
    el.append(inp, go);
  }
}
