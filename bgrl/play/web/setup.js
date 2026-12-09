// setup.js -- the new-session dialog from GET /meta (spec presets and the
// server's controller listings; no paths are ever typed).

function opt(value, label, sel) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = label;
  if (sel) o.selected = true;
  return o;
}

function seatsOf(meta, preset) {
  const spec = ((meta.spec_options || {}).presets || {})[preset] || {};
  return spec.num_players || 2;
}

// Resolves to {sid, tokens, snapshot} or null when cancelled.
export function openSetup(dlg, meta, api) {
  return new Promise((resolve) => {
    const c = meta.controllers || {};
    const choices = [...(c.external || []), ...(c.bots || []),
      ...(c.agents || []).map((a) => (a.id.startsWith("agent:") ? a.id : "agent:" + a.id)),
      ...(c.py || [])];
    dlg.innerHTML = `<form method="dialog"><h3>New ${meta.game} game</h3>
      <label for="su-preset">variant</label><select id="su-preset"></select>
      <div id="su-seats"></div>
      <label for="su-seed">seed (blank = random)</label><input id="su-seed" inputmode="numeric">
      <label for="su-handoff">hot seat</label><select id="su-handoff"></select>
      <label for="su-playback">agents move</label><select id="su-playback"></select>
      <label for="su-mode">mode</label><select id="su-mode"></select>
      <div class="links" id="su-links"></div>
      <p><button value="cancel" type="button" id="su-cancel">Cancel</button>
      <button class="primary" type="submit" id="su-go">Start</button></p></form>`;
    const $ = (id) => dlg.querySelector("#" + id);
    const presets = meta.presets.length ? meta.presets : ["default"];
    presets.forEach((p, i) => $("su-preset").appendChild(opt(p, p, i === 0)));
    $("su-handoff").append(opt("none", "show all held hands"), opt("curtain", "curtain between seats"));
    $("su-playback").append(opt("auto", "automatically"), opt("manual", "when I press Step"));
    $("su-mode").append(opt("normal", "normal"), opt("diagnostic", "diagnostic (undo anything)"));
    const drawSeats = () => {
      const n = seatsOf(meta, $("su-preset").value);
      const box = $("su-seats");
      box.innerHTML = "";
      for (let i = 0; i < n; i++) {
        const lab = document.createElement("label");
        lab.textContent = `P${i}`;
        const sel = document.createElement("select");
        sel.dataset.seat = i;
        for (const ch of choices) {
          sel.appendChild(opt(ch, ch, i === 0 ? ch === "external:human"
            : ch === "bot:random"));
        }
        box.append(lab, sel);
      }
    };
    $("su-preset").addEventListener("change", drawSeats);
    drawSeats();
    $("su-cancel").addEventListener("click", () => { dlg.close(); resolve(null); });
    dlg.querySelector("form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const slots = [...dlg.querySelectorAll("#su-seats select")].map((x) => x.value);
      const seed = $("su-seed").value.trim();
      const settings = {
        preset: $("su-preset").value === "default" && !meta.presets.length ? null : $("su-preset").value,
        seed: seed ? Number(seed) : null, slots, handoff: $("su-handoff").value,
        play_mode: $("su-mode").value,
        playback: { mode: $("su-playback").value, delay_ms: 500 },
      };
      try {
        const d = await api.create(settings);
        const links = Object.entries(d.tokens.slots).filter(([i]) => slots[i].startsWith("external:")
          && slots.filter((x) => x.startsWith("external:")).length > 1)
          .map(([i, t]) => `P${i}: ${location.origin}/#sid=${d.sid}&t=${t}`);
        if (links.length && settings.handoff === "none") {
          $("su-links").textContent = "seat links (share on this machine): " + links.join("  |  ");
        }
        dlg.close();
        resolve(d);
      } catch (e) {
        $("su-links").textContent = "error: " + e.message;
      }
    });
    dlg.showModal();
  });
}
