// curtain.js -- hot-seat handoff: while
// snapshot.curtain is set nothing private is on the page; the next player
// confirms who they are, which POSTs settings {curtain_confirm: seat}.

export function renderCurtain(el, s, confirm) {
  const snapshot = s.snapshot;
  if (!snapshot || !snapshot.curtain) { el.hidden = true; el.innerHTML = ""; return; }
  const aw = snapshot.awaiting;
  const seat = aw.seats && aw.seats.length ? aw.seats[0] : null;
  el.hidden = false;
  el.innerHTML = "";
  const msg = document.createElement("div");
  msg.textContent = seat === null ? "Hidden information: pass the device"
    : `Pass the device to P${seat}`;
  const b = document.createElement("button");
  b.type = "button";
  b.className = "primary";
  b.textContent = seat === null ? "Continue" : `I am P${seat}: show my hand`;
  b.disabled = seat === null;
  b.addEventListener("click", () => confirm(seat));
  el.append(msg, b);
  b.focus();
}
