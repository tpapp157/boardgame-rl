// paths.js -- click-path narrowing: each click keeps the moves whose
// anchor path continues the clicks so far. Pure functions over the legal
// list; selection members (hints.select) are left to select.js.

export function pathMoves(legal) {
  return (legal || []).filter((v) => v.anchor_paths && v.anchor_paths.length
    && !(v.hints && v.hints.select));
}

function continues(path, prefix) {
  if (path.length < prefix.length) return false;
  for (let i = 0; i < prefix.length; i++) if (path[i] !== prefix[i]) return false;
  return true;
}

// Anchors that may come next after `prefix` (the legal overlay).
export function nextAnchors(legal, prefix) {
  const out = new Set();
  for (const v of pathMoves(legal)) {
    for (const p of v.anchor_paths) {
      if (p.length > prefix.length && continues(p, prefix)) out.add(p[prefix.length]);
    }
  }
  return out;
}

// What a click on anchor `a` does:
//   {kind: "submit", id} | {kind: "prefix", prefix} | {kind: "choose", ids, prefix}
//   | {kind: "none"}
export function click(legal, prefix, a) {
  const moves = pathMoves(legal);
  const tryPrefix = (pre) => {
    const live = [];
    const done = [];
    for (const v of moves) {
      for (const p of v.anchor_paths) {
        if (!continues(p, pre)) continue;
        if (p.length === pre.length) { if (!done.includes(v.id)) done.push(v.id); }
        else live.push(v.id);
      }
    }
    return { live, done };
  };
  let pre = prefix.concat([a]);
  let r = tryPrefix(pre);
  if (!r.live.length && !r.done.length && prefix.length) {   // restart the gesture
    pre = [a];
    r = tryPrefix(pre);
  }
  if (!r.live.length && !r.done.length) return { kind: "none" };
  if (!r.live.length) {
    return r.done.length === 1 ? { kind: "submit", id: r.done[0] }
      : { kind: "choose", ids: r.done, prefix: pre };
  }
  if (r.done.length === 1 && r.live.every((id) => id === r.done[0])) {
    return { kind: "submit", id: r.done[0] };
  }
  return { kind: "prefix", prefix: pre, done: r.done };
}

// The primary anchor of a move = its first path's first anchor.
export function primaryAnchor(v) {
  return v.anchor_paths && v.anchor_paths.length ? v.anchor_paths[0][0] : null;
}
