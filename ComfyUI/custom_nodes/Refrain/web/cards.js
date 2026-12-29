// Weighted SnapRef references for Studio, Compare and saved RefrainCards graphs.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const letters="ABCDEFGH";
const MAX_REFERENCES=letters.length;
const connected = (node, slot) =>
  node.inputs?.some(i => i.name === ("image_"+letters[slot-1].toLowerCase()) && i.link != null);
// RefrainSetup keeps the full Python schema. Only its unwired IMAGE ports
// are trimmed, after LiteGraph has finished restoring links from a workflow.
const imageNames = Array.from(letters, letter => "image_" + letter.toLowerCase());
const pendingPorts = new WeakSet();

function schedulePorts(node) {
  if (pendingPorts.has(node)) return;
  pendingPorts.add(node);
  const refresh = () => {
    if (app.configuringGraph) {
      requestAnimationFrame(refresh);
      return;
    }
    try {
      const sockets = node.inputs.filter(port => port.type === "IMAGE" && imageNames.includes(port.name));
      if (!sockets.length) return;
      const used = new Set(sockets.filter(port => port.link != null).map(port => port.name));
      const next = imageNames.find(name => !used.has(name));
      // Keep each connected port's original letter, role and card. A gap
      // becomes the spare port, even when there are later connected cards.
      for (const port of sockets.reverse()) {
        if (port.link == null && port.name !== next) {
          const index = node.inputs.indexOf(port);
          if (index >= 0) node.removeInput(index);
        }
      }
      if (next && !node.inputs.some(p => p.name === next)) {
        node.addInput(next, "IMAGE", { shape: sockets[0].shape });
      }
      node.snaprefSync?.(false);
      node.setDirtyCanvas(true, true);
    } finally {
      pendingPorts.delete(node);
    }
  };
  setTimeout(refresh, 0);
}

const MIX_ROW = 34;      // extra height of a card row in Mix (the role switch)
const PANEL_MIN = 366;   // smallest panel height (px); the panel grows with the node
const HIDDEN = ["reference", "reference_2", "strength", "strength_2", "mode", "fidelity", "upload", "image_upload", "mix_roles", "two_characters", "layout", "divider", "scope"];
for (let i=3;i<=MAX_REFERENCES;i++)HIDDEN.push("reference_"+i,"strength_"+i);
async function uploadFile(file) {
  const body = new FormData();
  body.append("image", file);
  body.append("type", "input");
  const resp = await api.fetchApi("/upload/image", { method: "POST", body });
  if (resp.status !== 200) throw new Error(`SnapRef: upload failed (${resp.status})`);
  const data = await resp.json();
  return data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
}

// What a drop carries: a local image file, or an image dragged from ComfyUI itself (queue, assets panel,
// another node's preview), which arrives as a same-origin URL rather than a file. Synchronous: the DataTransfer
// is emptied once the event has been handled.
function transferSource(dt) {
  const file = Array.from(dt?.files || []).find((f) => f?.type?.startsWith("image/"));
  if (file) return { file };
  const uri = (dt?.getData?.("text/uri-list") || "").split(/\r?\n/).find((l) => l && !l.startsWith("#"));
  if (!uri) return null;
  let url;
  try { url = new URL(uri, location.href); } catch { return null; }
  return url.origin === location.origin ? { url } : null;
}

async function resolveImage(source) {
  if (!source) return null;
  if (source.file) return source.file;
  try {
    const resp = await fetch(source.url);
    if (!resp.ok) return null;
    const blob = await resp.blob();
    if (!blob.type.startsWith("image/")) return null;
    const name = source.url.searchParams.get("filename") || source.url.pathname.split("/").pop() || "image.png";
    return new File([blob], name, { type: blob.type });
  } catch { return null; }
}

// What the panel says in each mode (accent colour, card labels, empty cards, prompt line, Fidelity hint).
// Takes the mode name or its key; anything else gets the Character & Style copy.
function modeCopy(mode) {
  const keep = "1 keeps every detail of the picture · lower follows your prompt more freely";
  const all = [
    { name:"Text only", key:"text", accent:"#6acbbb", tag:"SAVED", empty1:"No reference", emptyN:"No reference",
      prompt:"Describe the subject, style and scene", fidelity:"Pictures are saved and ignored until you switch modes." },
    { name: "Character & Style", key: "cs", accent: "#ff6b35", tag: "REFERENCE", empty1: "Character picture",
      emptyN: "optional · same character", prompt: "Write only the scene", fidelity: keep },
    { name: "Character", key: "char", accent: "#5b9cf5", tag: "REFERENCE", empty1: "Character picture",
      emptyN: "optional · same character", prompt: "Write the scene · add artist tags for the style", fidelity: keep },
    { name: "Style", key: "style", accent: "#a98bf5", tag: "STYLE", empty1: "Artwork in the style you want",
      emptyN: "optional · same artist", prompt: "Write the character and the scene",
      fidelity: "1 follows the picture's look closely · lower follows your prompt more freely" },
    // Mix: the cards take their colour and wording from their own role (roleCopy), the prompt line from mixPrompt
    { name: "Mix", key: "mix", accent: "#3ecf8e", tag: "REFERENCE", empty1: "Character picture",
      emptyN: "optional", prompt: "Write only the scene", fidelity: keep },
  ];
  const { name, ...copy } = all.find((c) => c.name === mode || c.key === mode) || all[1];
  return copy;
}

// Mix: the mode of every picture slot from the mix_roles text ("char,style,cs", one entry per slot). A missing or
// unknown entry takes the slot's default: the first picture is the character, the others the style. The node uses the same defaults in references.mix_list().
function parseRoles(text, count) {
  const parts = String(text ?? "").split(",").map((part) => part.trim().toLowerCase());
  return Array.from({ length: count }, (_, i) => (["cs", "char", "style"].includes(parts[i]) ? parts[i] : i === 0 ? "char" : "style"));
}

// The number a Mix card shows: its place among the slots up to it of the same kind (C&S and Char are both
// character pictures), so the first style picture is STYLE, not STYLE 2.
function roleRank(roles, slot) {
  const kind = (role) => (role === "style" ? "style" : "character");
  return roles.slice(0, slot).filter((role) => kind(role) === kind(roles[slot - 1])).length;
}

// What a card says in Mix for its role: the colour of the mode of the same name, the switch label, the card labels.
function roleCopy(role, duo = false) {
  const same = duo ? "second character" : "optional · same character";
  const all = {
    cs: { key: "cs", short: "C&S", accent: "#ff6b35", tag: "CHARACTER", empty: "Character picture", more: same,
      title: "Character & Style: the character with this picture's own look" },
    char: { key: "char", short: "Char", accent: "#5b9cf5", tag: "CHARACTER", empty: "Character picture", more: same,
      title: "Character: only the character of this picture" },
    style: { key: "style", short: "Style", accent: "#a98bf5", tag: "STYLE", empty: "Artwork in the style you want",
      more: "optional · art style", title: "Style: only the art style of this picture" },
  };
  return Object.prototype.hasOwnProperty.call(all, role) ? all[role] : all.char;
}

// The prompt line in Mix, from the roles of the slots that hold a picture: a character picture needs only the
// scene; with style pictures alone the prompt names the character; a Character picture without any style source
// leaves the style to the prompt.
function mixPrompt(roles, filled) {
  const on = roles.filter((_, i) => filled[i]);
  const scene = "Write only the scene";
  if (!on.length) return scene;
  if (on.every((role) => role === "style")) return "Write the character and the scene";
  if (!on.includes("style") && !on.includes("cs")) return "Write the scene · add artist tags for the style";
  return scene;
}

// The built-in two-person branch is available for every character-bearing mode.
function duoCheck(mode, on) {
  const key = modeCopy(mode).key;
  const dis = key === "style" || key === "text";
  if (dis) return {on:false, dis, title:"Use a character mode to assign two people", note:"not used in " + mode};
  return {on:!!on, dis, title:"One active character picture per person. Add shared styles in Mix.", note:"one picture per person"};
}

// Group custom widgets into one undo step, including keyboard slider changes.
function change(update) {
  app.graph?.beforeChange?.();
  try { update(); } finally { app.graph?.afterChange?.(); }
}

// The check as a workflow saved it. A workflow saved before the check existed carries another widget's value in its
// place (the upload widget's "image"), which would read as on: only a saved true is on.
function savedDuo(value) {
  return value === true;
}

// Card labels with the check on: the pictures are two characters, not one.
function duoCopy(copy, on) {
  if (!on || (copy.key !== "cs" && copy.key !== "char")) return copy;
  return { ...copy, tag: "CHARACTER", emptyN: "second character",
    prompt: copy.key === "cs" ? "Write only the scene" : "Write the scene · add artist tags for the style" };
}

// The prompt line with the check on, from the number of character pictures: with one, the prompt describes the
// other character (as trained). null = the check changes nothing (no character picture).
function duoPrompt(characters, base) {
  if (characters < 1) return null;
  if (characters === 1) return "Add a second person or turn off Two characters";
  return `${base} · keep the people tag (e.g. 2girls)`;
}

function viewUrl(name) {
  if (typeof name !== "string" || !name || name === "none") return null;
  const parts = name.split("/");
  const filename = parts.pop();
  return api.apiURL(`/view?filename=${encodeURIComponent(filename)}&type=input&subfolder=${encodeURIComponent(parts.join("/"))}`);
}

function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  w.options = { ...(w.options || {}), hidden: true };
  w.computeSize = () => [0, -4];
  w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
  w.draw = () => {};
  w.drawWidget = () => {};
}

function css() {
  if (document.getElementById("refrain-cards-css")) return;
  const s = document.createElement("style");
  s.id = "refrain-cards-css";
  s.textContent = `
  .rfcard-panel { --rfcard-bg: #16171b; --rfcard-card: #1e2026; --rfcard-line: #2c2f37; --rfcard-text: #e8e9ec; --rfcard-dim: #8b909b;
    --rfcard-accent: #ff6b35; box-sizing: border-box; width: 100%; height: 100%; min-height: ${PANEL_MIN}px; overflow: hidden; padding: 10px; display: flex;
    flex-direction: column; gap: 10px; background: var(--rfcard-bg); border-radius: 12px; color: var(--rfcard-text);
    font: 500 12px/1.3 Inter, "Segoe UI", system-ui, sans-serif; user-select: none; }
  .rfcard-modebar { display: flex; gap: 8px; height: 38px; flex: 0 0 38px; }
  .rfcard-add { flex: 0 0 38px; width: 38px; height: 38px; padding: 0; border: 1px solid #4a4f5c; border-radius: 9px;
    background: var(--rfcard-card); color: var(--rfcard-text); font: 24px/1 system-ui; cursor: pointer; }
  .rfcard-add[hidden], .rfcard-card[hidden] { display: none; }
  .rfcard-add:disabled { opacity: .35; cursor: default; }
  .rfcard-seg { display: grid; flex: 1; min-width: 0; grid-auto-flow: column; grid-auto-columns: minmax(0, auto); background: var(--rfcard-card);
    border: 1px solid var(--rfcard-line); border-radius: 9px; padding: 3px; gap: 3px; }
  .rfcard-seg button { border: 0; border-radius: 7px; padding: 7px 6px; background: transparent; color: var(--rfcard-dim);
    font: inherit; font-weight: 600; cursor: pointer; transition: background .15s, color .15s;
    min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rfcard-seg button:hover { color: var(--rfcard-text); }
  .rfcard-seg button.on { background: #2a2d35; color: var(--rfcard-text); box-shadow: inset 0 0 0 1px #3a3e48, inset 0 -2px 0 var(--rfcard-accent); }
  .rfcard-seg button.dis { opacity: .4; cursor: not-allowed; }
  .rfcard-seg button.dis:hover { color: var(--rfcard-dim); }
  .rfcard-seg button.on.dis { opacity: .6; }
  .rfcard-cards { overflow-y:auto;overscroll-behavior:contain;scrollbar-color:#656b77 transparent;scrollbar-width:thin;
    align-content:stretch;display:grid; grid-template-columns: repeat(2,minmax(0,1fr)); grid-auto-rows: minmax(160px,1fr); gap: 10px; flex: 1 1 auto; min-height: 0; }
  .rfcard-card { min-height: 0; }
  .rfcard-card { display: flex; flex-direction: column; gap: 8px; min-width: 0; min-height: 0; }
  .rfcard-pic { position: relative; flex: 1 1 auto; min-height: 118px; border-radius: 10px; overflow: hidden;
    background: var(--rfcard-card); border: 1px dashed var(--rfcard-line); cursor: pointer; display: grid; place-items: center;
    transition: border-color .15s, transform .15s; }
  .rfcard-pic:hover { border-color: #4a4f5c; }
  .rfcard-pic.drag { border-color: var(--rfcard-accent); border-style: solid; }
  .rfcard-pic.has { border-style: solid; }
  .rfcard-pic img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; object-position: center; }
  .rfcard-empty { text-align: center; color: var(--rfcard-dim); padding: 10px; pointer-events: none; }
  .rfcard-empty .rfcard-plus { display: block; width: 28px; height: 28px; margin: 0 auto 6px; border-radius: 50%;
    border: 1.5px solid #4a4f5c; line-height: 25px; font-size: 18px; color: #c9ccd3; }
  .rfcard-empty b { display: block; color: #c9ccd3; font-weight: 600; margin-bottom: 2px; }
  .rfcard-label { position: absolute; left: 7px; bottom: 7px; padding: 3px 8px; border-radius: 6px; font-size: 10px;
    font-weight: 700; letter-spacing: .06em; background: rgba(12,13,16,.68); backdrop-filter: blur(6px); color: #fff; }
  .rfcard-label::before { content: ""; display: inline-block; width: 6px; height: 6px; margin-right: 5px; border-radius: 50%;
    background: var(--rfcard-accent); vertical-align: 1px; }
  .rfcard-x { position: absolute; right: 7px; top: 7px; width: 24px; height: 24px; border-radius: 7px; border: 0;
    background: rgba(12,13,16,.68); backdrop-filter: blur(6px); color: #e9eaee; font-size: 14px; line-height: 24px;
    cursor: pointer; opacity: 1; transition: background .15s; }
  .rfcard-pic.has:hover .rfcard-x { opacity: 1; }
  .rfcard-x:hover { background: var(--rfcard-accent); }
  .rfcard-slider { display: grid; grid-template-columns: auto 1fr 34px; align-items: center; gap: 8px; }
  .rfcard-slider label { color: var(--rfcard-dim); font-weight: 600; }
  .rfcard-slider output { text-align: right; font-variant-numeric: tabular-nums; color: var(--rfcard-text); font-weight: 600; }
  .rfcard-slider input[type=range] { -webkit-appearance: none; appearance: none; width: 100%; height: 4px; border-radius: 4px;
    background: linear-gradient(90deg, var(--rfcard-accent) var(--p, 50%), #33363f var(--p, 50%)); outline: none; }
  .rfcard-slider input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%;
    background: #fff; border: 0; box-shadow: 0 1px 3px rgba(0,0,0,.5); cursor: pointer; }
  .rfcard-slider input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; background: #fff; border: 0; }
  .rfcard-card.off .rfcard-slider { opacity: .35; pointer-events: none; }
  .rfcard-foot { border-top: 1px solid var(--rfcard-line); padding-top: 10px; margin-top: auto; }
  .rfcard-hint { color: var(--rfcard-dim); font-size: 11px; font-weight: 500; margin-top: 4px; }
  .rfcard-prompt { color: #c9ccd3; font-size: 11px; font-weight: 500; margin-top: 8px; }
  .rfcard-prompt b { color: var(--rfcard-accent); font-weight: 700; margin-right: 6px; }
  .rfcard-warn { color: #ffb454; font-size: 11px; font-weight: 600; margin-top: 4px; }
  .rfcard-warn[hidden] { display: none; }
  .rfcard-duo { display: flex; align-items: center; gap: 8px; width: 100%; margin: 0 0 10px; padding: 0; border: 0;
    background: none; color: #c9ccd3; font: inherit; font-size: 12px; font-weight: 600; text-align: left; cursor: pointer; }
  .rfcard-duo i { flex: 0 0 16px; width: 16px; height: 16px; border: 1px solid #4a4f5c; border-radius: 4px; box-sizing: border-box; }
  .rfcard-duo.on i { background: var(--rfcard-accent); border-color: var(--rfcard-accent); box-shadow: inset 0 0 0 3px #1d1f25; }
  .rfcard-duo span { color: var(--rfcard-dim); font-weight: 500; }
  .rfcard-duo.dis { cursor: default; }
  .rfcard-duo.dis i, .rfcard-duo.dis b { opacity: .4; }
  .rfcard-duo.dis span { color: #ffb454; }
  .rfcard-role { display: grid; flex: 0 0 auto; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); gap: 3px; padding: 3px;
    background: var(--rfcard-card); border: 1px solid var(--rfcard-line); border-radius: 8px; }
  .rfcard-role[hidden] { display: none; }
  .rfcard-role button { border: 0; border-radius: 6px; padding: 4px 2px; min-width: 0; background: transparent; color: var(--rfcard-dim);
    font: inherit; font-size: 11px; font-weight: 600; white-space: nowrap; cursor: pointer; transition: background .15s, color .15s; }
  .rfcard-role button:hover { color: var(--rfcard-text); }
  .rfcard-role button.on { background: #2a2d35; color: var(--rfcard-text); box-shadow: inset 0 0 0 1px #3a3e48, inset 0 -2px 0 var(--rfcard-accent); }
  .rfcard-panel[data-mode="mix"] .rfcard-cards { grid-auto-rows: minmax(${160 + MIX_ROW}px, 1fr); }
  .rfcard-panel .rfcard-add{flex:0 0 62px;display:flex;align-items:center;justify-content:center;gap:5px;
    border-radius:8px;border:1px solid #48505c;background:#20232a;color:#e4eaf0;padding:4px;cursor:pointer}
  .rfcard-add strong{font:20px/1 system-ui}
  .rfcard-add span{font:600 11px/1 system-ui;font-variant-numeric:tabular-nums}
  .rfcard-panel .rfcard-add:hover:not(:disabled){border-color:var(--rfcard-accent)}
  .rfcard-panel .rfcard-add:disabled{color:#9098a6;cursor:default;background:transparent}
  .rfcard-panel .rfcard-add:focus-visible,.rfcard-pic:focus-visible,.rfcard-panel button:focus-visible{outline:2px solid var(--rfcard-accent);outline-offset:-2px}
  .rfcard-pic:not(.has) .rfcard-x[hidden]{display:none}
  .rfcard-panel[data-mode="text"] .rfcard-cards { opacity: .36; pointer-events:none; }
  .rfcard-panel[data-mode="text"] .rfcard-duo, .rfcard-panel[data-mode="text"] .rfcard-foot .rfcard-slider,
  .rfcard-card.wired .rfcard-x {display:none}
  .rfcard-card.wired .rfcard-pic {cursor:default;pointer-events:none}
  .rfcard-settings {display:grid;grid-template-columns:auto 1fr 1fr;gap:8px;align-items:center;margin:0 0 10px}
  .rfcard-settings[hidden], .rfcard-settings .rfcard-slider[hidden]{display:none}
  .rfcard-settings select {background:#1e2026;color:#ebedf1;border:1px solid #414551;padding:5px;
      border-radius:5px;min-width:0;font-size:12px;font-weight:500;}
  .rfcard-settings .rfcard-slider {grid-column:1/4}
  .rfcard-seg button {white-space:nowrap; font-size:12px}
  .rfcard-mixbar { box-sizing: border-box; width: 100%; height: 100%; overflow: hidden; padding: 9px 11px; display: flex; flex-direction: column; gap: 7px;
    background: #16171b; border-radius: 10px; color: #e8e9ec; font: 500 11px/1.3 Inter, "Segoe UI", system-ui, sans-serif;
    user-select: none; --rfcard-accent: #5b9cf5; }
  .rfcard-chips { display: flex; flex-wrap: wrap; gap: 4px 16px; }
  .rfcard-chip { display: flex; align-items: center; gap: 6px; font-size: 10px; font-weight: 700; letter-spacing: .06em; }
  .rfcard-chip i { width: 7px; height: 7px; border-radius: 50%; background: var(--c); }
  .rfcard-chip span { color: #8b909b; font-size: 11px; font-weight: 500; letter-spacing: 0; }
  .rfcard-chip.off { opacity: .45; }
  .rfcard-mixbar .rfcard-prompt { margin-top: 0; }
  `;
  document.head.appendChild(s);
}

function slider(label, min, max, step, get, set) {
  const el = document.createElement("div");
  el.className = "rfcard-slider";
  el.innerHTML = `<label>${label}</label><input type="range" min="${min}" max="${max}" step="${step}"><output></output>`;
  const r = el.querySelector("input");
  const o = el.querySelector("output");
  const paint = () => {
    o.textContent = Number(r.value).toFixed(2);
    r.style.setProperty("--p", `${((r.value - min) / (max - min)) * 100}%`);
  };
  r.setAttribute("aria-label", label);
  let sliding=false;
  const finish=()=>{
    if (!sliding) return;
    sliding=false;
    app.graph?.afterChange?.();
  };
  r.addEventListener("input", () => {
    if(!sliding) { app.graph?.beforeChange?.(); sliding=true; }
    set(Number(r.value));
    paint();
  });
  for (const type of ["change","blur","pointercancel"]) r.addEventListener(type,finish);
  r.addEventListener("pointerdown", (e) => e.stopPropagation());
  return { el, sync: () => { r.value = get(); paint(); } };
}

function picture(node, slot, w, remove, copy, mix) {
  const card = document.createElement("div");
  card.className = "rfcard-card";
  const pic = document.createElement("div");
  pic.className = "rfcard-pic";
  const label = document.createElement("div");
  label.className = "rfcard-label";
  const x = document.createElement("button");
  x.className = "rfcard-x";
  x.title = "Remove picture";
  x.textContent = "×";
  x.setAttribute("aria-label", `Remove reference ${slot}`);
  pic.setAttribute("role", "button");
  pic.tabIndex = 0;
  pic.setAttribute("aria-label", `Choose reference ${slot}`);
  const file = document.createElement("input");
  file.type = "file";
  file.multiple=true;
  file.accept = "image/png,image/jpeg,image/webp,image/avif,image/bmp,image/tiff";
  file.style.display = "none";
  const strength = slider("Strength", 0, 2, 0.05, () => w.strength?.value ?? 1, (v) => { w.strength.value = v; node.refrainMode?.(); node.setDirtyCanvas(true, true); });
  strength.el.title = "Linear: 1 = as trained, 0 = off, 2 = twice. (SnapRef (Advanced) strength is log scale: 0 = as trained.)";
  const roleBar = document.createElement("div");
  roleBar.className = "rfcard-role";
  roleBar.hidden = true;
  roleBar.setAttribute("role", "group");
  roleBar.setAttribute("aria-label", `Mode of reference ${slot}`);
  const roleButtons = ["cs","char", "style"].map((key) => {
    const b = document.createElement("button");
    const c = roleCopy(key);
    b.textContent = c.short;
    b.title = c.title;
    b.dataset.role = key;
    b.addEventListener("click", (e) => { e.stopPropagation(); mix?.setRole(slot, key); });
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    roleBar.appendChild(b);
    return b;
  });

  strength.el.querySelector("input").setAttribute("aria-label", "Strength " + letters[slot-1]);
  const render = () => {
    const wired = connected(node,slot);
    const url = wired ? null : viewUrl(w.name?.value);
    card.classList.toggle("wired",wired);
    pic.inert = wired;
    pic.setAttribute("aria-label",wired ? "External reference " + slot : "Choose reference " + slot);
    const role = mix?.on() ? roleCopy(mix.role(slot), mix.duo?.()) : null;   // Mix: the card has its own mode, colour and labels
    const c = role ? { tag: role.tag, empty1: role.empty, emptyN: role.more } : copy();
    const n = role ? mix.rank(slot) : slot;   // the number on the card
    if (role) card.style.setProperty("--rfcard-accent", role.accent);
    else card.style.removeProperty("--rfcard-accent");
    roleBar.hidden = !role;
    roleButtons.forEach((b) => {
      const on = !!role && b.dataset.role === role.key;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    });
    label.textContent = letters[slot-1]+" · "+(n===1 ? c.tag : c.tag+" "+n);
    x.hidden = wired || (!url && node.properties.snapref_slots<=2);
    x.title=url?"Remove picture":"Remove slot";
    const previous=pic.querySelector("img");
    if(previous && url && previous.getAttribute("src")===url){
      strength.sync();
      return;
    }
    pic.querySelectorAll("img,.rfcard-empty").forEach(e=>e.remove());
    if (url) {
      const img = document.createElement("img");
      img.alt="Reference "+letters[slot-1];
      img.src = url;
      img.draggable = false;
      pic.prepend(img);
    } else {
      const e = document.createElement("div");
      e.className = "rfcard-empty";
      const plus = document.createElement("span");
      plus.className = "rfcard-plus";
      plus.textContent = wired ? "↳" : "+";
      const head = document.createElement("b");
      head.textContent = n === 1 ? c.empty1 : `${c.tag === "STYLE" ? "Artwork" : "Reference"} ${n}`;
      if(wired) head.textContent = "Image " + letters[slot-1] + " connected";
      e.append(plus, head, wired ? "Disconnect to use this card" : slot === 1 ? "click or drop" : c.emptyN);
      pic.prepend(e);
    }
    pic.classList.toggle("has", !!url);
    card.classList.toggle("off", !url && !wired);
    strength.sync();
  };

  pic.addEventListener("click", () => file.click());
  pic.addEventListener("keydown", (e) => { if (e.target === pic && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); file.click(); } });
  pic.addEventListener("pointerdown", (e) => e.stopPropagation());
  file.addEventListener("change", () => {
    node.refrainPutFiles(Array.from(file.files||[]),slot-1);
    file.value="";
  });
  pic.addEventListener("dragover", (e) => { e.preventDefault(); e.stopPropagation(); pic.classList.add("drag"); });
  pic.addEventListener("dragleave", () => pic.classList.remove("drag"));
  pic.addEventListener("drop", async (e) => {
    e.preventDefault(); e.stopPropagation(); pic.classList.remove("drag");
    const files=Array.from(e.dataTransfer?.files||[]).filter(f=>f?.type?.startsWith("image/"));
    if (files.length) await node.refrainPutFiles(files,slot-1);
    else await node.refrainPutFiles([await resolveImage(transferSource(e.dataTransfer))],slot-1);
  });
  x.addEventListener("click", (e) => {
    e.stopPropagation();
    remove(slot);
  });
  pic.append(label, x, file);
  card.append(pic, roleBar, strength.el);
  return { el: card, render };
}

app.registerExtension({
  name: "Refrain.NativeCards",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!["RefrainCards","RefrainSetup"].includes(nodeData.name)) return;
    css();
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      const node = this;
      const W = (n) => node.widgets?.find((w) => w.name === n);
      for (const w of node.widgets || []) {
        if (HIDDEN.includes(w.name) || (w.type === "button" && /upload/i.test(w.name || w.label || ""))) hideWidget(w);
      }
      const panel = document.createElement("div");
      panel.className = "rfcard-panel";

      const seg = document.createElement("div");
      seg.className = "rfcard-seg";
      const modeW = W("mode");
      const modes = modeW?.options?.values || ["Character & Style", "Character"];
      const segButtons = modes.map((m) => {
        const b = document.createElement("button");
        b.textContent = m;
        b.addEventListener("click", (e) => {
          e.stopPropagation();
          const next = m;
          notice="";
          if (next !== modeW.value) change(() => {
            if (duoW && ["Style", "Text only", "Mix"].includes(next)) duoW.value=false;
            modeW.value=next;
            modeW.callback?.(next);
          });
          syncPanel();
          node.setDirtyCanvas(true, true);
        });
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        seg.appendChild(b);
        return b;
      });

      const cards = document.createElement("div");
      cards.className = "rfcard-cards";
      node.properties ??= {};
      const refWidgets = Array.from({ length: MAX_REFERENCES }, (_, i) => ({
        name: W(i ? `reference_${i + 1}` : "reference"), strength: W(i ? `strength_${i + 1}` : "strength"),
      }));
      const rolesW = W("mix_roles");   // "char,style,...": the mode of every slot in Mix
      const roles = () => parseRoles(rolesW?.value, MAX_REFERENCES);
      const duoW = W("two_characters");   // the Two characters check (absent on an older node)
      const duoState = () => duoCheck(modeW?.value, duoW?.value);
      const duoOn = () => { const state = duoState(); return state.on && !state.dis; };
      const mix = {
        duo: duoOn,
        on: () => !!rolesW && modeW?.value === "Mix",
        role: (slot) => roles()[slot - 1],
        rank: (slot) => roleRank(roles(), slot),
        setRole: (slot, key) => {
          const next = roles();
          notice="";
          if (next[slot-1]===key) return;
          next[slot-1]=key;
          change(() => saveRoles(next));
          syncPanel(false);
          node.setDirtyCanvas(true, true);
        },
      };
      // The graph keeps stable A-H socket names, even when cards are hidden.
      const filled = (i) => connected(node,i+1) || !!viewUrl(refWidgets[i].name.value);
      const shown = () => Math.min(MAX_REFERENCES,Math.max(2,Number(node.properties.snapref_slots)||2));
      let uploading=false, uploadId=0, notice="";
      const setCount = count => { node.properties.snapref_slots = Math.min(MAX_REFERENCES, Math.max(2,count)); };
      const reveal = index => requestAnimationFrame(() => {
        const el = pictures[index]?.el;
        if (!el || el.hidden) return;
        const r=el.getBoundingClientRect(), b=cards.getBoundingClientRect();
        const scale=cards.offsetHeight ? b.height/cards.offsetHeight : 1;
        if(r.bottom>b.bottom) cards.scrollTop += Math.ceil((r.bottom-b.bottom)/(scale||1));
        if(r.top<b.top) cards.scrollTop -= Math.ceil((b.top-r.top)/(scale||1));
      });
      const saveRoles = v => { rolesW.value = v.slice(0,shown()).join(","); };
      const remove = slot => {
        if (uploading || connected(node,slot)) return;
        app.graph?.beforeChange?.();
        notice="";
        const count=shown(), index=slot-1;
        const list=roles(), removedPerson=filled(index) && +refWidgets[index].strength.value>0 &&
          (!mix.on() || list[index]!=="style");
        // Never slide a stored picture into a connected slot. Its cable
        // must reveal the original picture when disconnected.
        const canShift=count>2 && !refWidgets.some((w,i)=>i>=index && connected(node,i+1));
        let clear=index;
        if (canShift) {
          for (let i=index;i<count-1;i++){
            refWidgets[i].name.value=refWidgets[i+1].name.value;
            refWidgets[i].strength.value=refWidgets[i+1].strength.value;
            list[i]=list[i+1];
          }
          clear=count-1;
          setCount(count-1);
        }
        refWidgets[clear].name.value="none";
        refWidgets[clear].strength.value=1;
        list[clear]=clear===0?"char":"style";
        saveRoles(list);
        if (duoOn() && removedPerson) {
          const left=refWidgets.filter((w,i)=>filled(i)&&+w.strength.value>0&&(!mix.on()||list[i]!=="style")).length;
          if (left < 2) duoW.value=false;
        }
        syncPanel();
        node.setDirtyCanvas(true,true);
        app.graph?.afterChange?.();
      };
      const pictures = refWidgets.map((w,i)=>picture(node,i+1,w,remove,()=>duoCopy(modeCopy(modeW?.value),duoOn()),mix));
      node.snaprefCancelUploads=()=>{uploadId++;uploading=false;notice="";};
      cards.append(...pictures.map(p=>p.el));
      cards.addEventListener("wheel",e=>{
        if(cards.scrollHeight>cards.clientHeight+1)e.stopPropagation();
      },{passive:true});
      const modebar=document.createElement("div");
      modebar.className="rfcard-modebar";
      const add=document.createElement("button");
      add.className="rfcard-add";
      add.type="button";
      add.setAttribute("aria-label","Add reference");
      add.innerHTML='<strong>+</strong><span></span>';
      add.addEventListener("pointerdown",e=>e.stopPropagation());
      add.addEventListener("click",e=>{
        e.stopPropagation();
        if (shown()>=MAX_REFERENCES || uploading)return;
        app.graph?.beforeChange?.();
        notice="";
        setCount(shown()+1);
        syncPanel();
        reveal(shown()-1);
        node.setDirtyCanvas(true,true);
        app.graph?.afterChange?.();
      });
      modebar.append(seg,add);
      const foot = document.createElement("div");
      foot.className = "rfcard-foot";
      const duo = document.createElement("button");
      duo.className = "rfcard-duo";
      duo.setAttribute("role", "checkbox");
      const duoLabel = document.createElement("span");
      const duoName = document.createElement("b");
      duoName.textContent = "Two characters";
      duo.append(document.createElement("i"), duoName, duoLabel);
      duo.hidden = !duoW;
      duo.addEventListener("pointerdown", (e) => e.stopPropagation());
      duo.addEventListener("click", (e) => {
        e.stopPropagation();
        if (!duoW) return;
        notice="";
        if (duoState().dis) return;
        const next = !duoW.value;
        change(() => { duoW.value = next; duoW.callback?.(next); });
        syncPanel(false);
        node.setDirtyCanvas(true, true);
      });
      const fidW = W("fidelity");
      const fid = slider("Fidelity", 0, 1, 0.05, () => fidW?.value ?? 1, (v) => { fidW.value = v; node.setDirtyCanvas(true, true); });
      const hint = document.createElement("div");
      hint.className = "rfcard-hint";
      const promptLine = document.createElement("div");
      promptLine.className = "rfcard-prompt";
      const promptTag = document.createElement("b");
      promptTag.textContent = "Prompt";
      const promptText = document.createElement("span");
      promptLine.append(promptTag, promptText);
      const warn = document.createElement("div");
      warn.className = "rfcard-warn";
      warn.setAttribute("role", "status");
      warn.hidden = true;
      const settings = document.createElement("div");
      settings.className = "rfcard-settings";
      settings.append("Placement");
      const sides = ["layout","scope"].map((name) => {
        const widget = W(name);
        if(!widget) return;
        const select = document.createElement("select");
        select.setAttribute("aria-label",name==="scope" ? "Placement blocks" : "Character placement");
        select.title = name==="scope" ? "Refrain blocks that separate the two people" : "Assign a side to the first character";
        for(const value of widget.options.values) select.add(new Option(value,value));
        select.addEventListener("pointerdown",e=>e.stopPropagation());
        select.onchange = () => {
          app.graph?.beforeChange?.();
          widget.value = select.value;
          widget.callback?.(select.value);
          syncPanel();
          node.setDirtyCanvas(true,true);
          app.graph?.afterChange?.();
        };
        settings.append(select);
        return select;
      });
      const split = slider("Divider", .25, .75, .05, () => W("divider")?.value ?? .5, v => {
        W("divider").value=v;
        node.setDirtyCanvas(true,true);
      });
      settings.append(split.el);
      foot.append(duo, settings, fid.el, hint, promptLine, warn);

      panel.append(modebar, cards, foot);
      // Scroll only the card grid, keeping controls and following nodes stationary.
      const minHeight=()=>PANEL_MIN+(mix.on()?MIX_ROW:0)+(W("layout")&&duoOn()?65:0);
      const dom = node.addDOMWidget("snapref_panel", "SNAPREF_PANEL", panel, {
        serialize: false, hideOnZoom: false, getMinHeight: minHeight,
      });
      // no maxHeight: the frontend gives the panel all the height the node has left, so resizing the node resizes it
      dom.computeLayoutSize = () => ({ minHeight: minHeight(), minWidth: 440 });

      const syncAll = () => {
        const last=refWidgets.reduce((last,w,i)=>filled(i)?i+1:last,0);
        setCount(Math.max(shown(),last));
        pictures.forEach((p,i)=>{
          p.el.hidden=i>=shown();
          if(!p.el.hidden)p.render();
        });
        fid.sync();
      };
      // mode colour and copy, the Style button and the warning (the cards read the copy when they render)
      const syncMode = () => {
        const mode = modeW?.value;
        const copy = modeCopy(mode);
        panel.style.setProperty("--rfcard-accent", copy.accent);
        panel.dataset.mode = copy.key;
        cards.inert = copy.key==="text" || uploading;
        add.querySelector("span").textContent=shown()+"/"+MAX_REFERENCES;
        add.disabled=copy.key==="text" || uploading || shown()>=MAX_REFERENCES;
        add.title=shown()===MAX_REFERENCES?"All eight slots shown":"Add a reference card";
        add.setAttribute("aria-disabled",String(add.disabled));
        settings.hidden = !W("layout") || !duoOn();
        if(!settings.hidden) {
          sides[0].value = W("layout").value;
          sides[1].value = W("scope").value;
          sides[1].disabled = split.el.hidden = sides[0].value === "Free";
          split.sync();
        }
        const need = `${minHeight()}px`;   // Mix rows are taller (the role switch)
        if (panel.style.minHeight !== need) {
          panel.style.minHeight = need;
          node.setSize([node.size[0], Math.max(node.computeSize()[1], node.size[1])]);
        }
        segButtons.forEach((b) => {
          const state = {dis:false, on:b.textContent===mode, title:b.textContent};
          b.classList.toggle("dis", state.dis);
          b.setAttribute("aria-disabled", String(state.dis));
          b.setAttribute("aria-pressed", String(state.on));
          b.title = state.title;
        });
        hint.textContent = copy.fidelity;
        const activeSlots=refWidgets.map((w,i)=>filled(i)&&Number(w.strength.value)>0);
        const base = mix.on() ? mixPrompt(roles(), activeSlots) : copy.prompt;
        // character pictures: every picture, in Mix those whose role is not style
        const characters = activeSlots.filter((f, i) => f && (!mix.on() || roles()[i] !== "style")).length;
        const state = duoState();
        duo.classList.toggle("on", state.on);
        duo.classList.toggle("dis", state.dis);
        duo.setAttribute("aria-checked", String(state.on));
        duo.setAttribute("aria-disabled", String(state.dis));
        duo.title = state.title;
        duoLabel.textContent = state.note;   // dimmed: the reason, in the warning colour
        promptText.textContent = (duoOn() && duoPrompt(characters, base)) || base;
        const active=activeSlots.filter(Boolean).length;
        const wired=refWidgets.some((_,i)=>connected(node,i+1));
        if(duoOn())duoLabel.textContent=mix.on()?"two character cards · shared styles":"one picture per person";
        if(wired && copy.key!=="text")hint.textContent="Cables replace their cards. Each batch image counts toward the limit of 8.";
        warn.textContent = notice || (copy.key==="text" ? "" :
          !active ? "No reference active · text only" :
          duoOn() && characters>2 ? "Max 2 people. Turn off Two characters for more views, or use Style for extra Mix cards." :
          duoOn() && characters<2 && !wired ? "Two characters needs two active character pictures." : "");
        warn.hidden = !warn.textContent;
      };
      const syncPanel = () => { syncAll(); syncMode(); };
      node.snaprefSync = syncPanel; node.refrainMode = syncMode;
      // Click/drop on a card replaces the selected range. Pasting on the
      // node fills free slots and never overwrites a reference at capacity.
      const putFiles=async(files,start=null)=>{
        const batch=Array.from(files||[]).filter(f=>f?.type?.startsWith("image/"));
        if (!batch.length) return false;
        if (uploading) return true;
        const available=refWidgets.map((_,i)=>i).filter(i=>
          !connected(node,i+1) && (start==null?!filled(i):i>=start));
        if(batch.length>available.length){
          notice="Up to 8 pictures. Clear a card or choose fewer files.";
          syncMode();
          return true;
        }
        const id=++uploadId;
        uploading=true;
        notice="Uploading "+batch.length+(batch.length===1?" picture…":" pictures…");
        syncMode();
        try {
          const names=await Promise.all(batch.map(uploadFile));
          if (id!==uploadId) return true;
          if (names.some((_,i)=>connected(node,available[i]+1))) {
            notice="Image inputs changed during upload. Choose the pictures again.";
            return true;
          }
          app.graph?.beforeChange?.();
          const last=available[names.length-1];
          setCount(Math.max(shown(),last+1));
          names.forEach((name,i)=>{
            const w=refWidgets[available[i]].name;
            const values=w.options?.values;
            if(Array.isArray(values) && !values.includes(name))values.push(name);
            w.value=name;
          });
          notice="";
          syncPanel();
          node.setDirtyCanvas(true,true);
          app.graph?.afterChange?.();
          reveal(last);
        }catch(error){
          notice="Upload failed. No cards were replaced.";
          console.error("Refrain reference upload",error);
        }finally{
          if (id===uploadId){uploading=false;syncMode();}
        }
        return true;
      };
      node.refrainPutFiles=putFiles;
      const pasteFiles=node.pasteFiles;
      node.pasteFiles=function(files){
        const images=Array.from(files||[]).filter(f=>f?.type?.startsWith("image/"));
        if (!images.length)return pasteFiles?.apply(this,arguments)??false;
        putFiles(images);
        return true;
      };
      const onDragDrop=node.onDragDrop;
      node.onDragDrop=function(e){
        const files=Array.from(e?.dataTransfer?.files||[]).filter(f=>f?.type?.startsWith("image/"));
        if(files.length)return putFiles(files);
        const source=transferSource(e?.dataTransfer);
        if(!source)return onDragDrop?.apply(this,arguments)??false;
        return resolveImage(source).then(f=>putFiles([f]));
      };
      for (const name of HIDDEN) {
        const w = W(name);
        if (!w) continue;
        const cb = w.callback;
        w.callback = function () { const v = cb?.apply(this, arguments); setTimeout(syncPanel, 0); return v; };
      }
      setTimeout(syncPanel, 0);
      if (nodeData.name==="RefrainSetup") schedulePorts(node);

      const want = node.computeSize();
      node.setSize([Math.max(want[0], 518), Math.max(want[1], nodeData.name==="RefrainSetup"?650:550)]);
      return r;
    };
    const removed=nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved=function(...args){
      this.snaprefCancelUploads?.();
      return removed?.apply(this,args);
    };
    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function(...args) {
      const result=onConnectionsChange?.apply(this,args);
      if(nodeData.name==="RefrainSetup") schedulePorts(this);
      else queueMicrotask(()=>this.snaprefSync?.(false));
      return result;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      this.snaprefCancelUploads?.();
      const r = onConfigure?.apply(this, arguments);
      const rolesW = this.widgets?.find(w => w.name === "mix_roles");
      // The old file upload button serialized "image" at the new slot 3.
      // Do not shift any existing strengths, roles, placement or connections.
      for(let i=3;i<=MAX_REFERENCES;i++){
        const name=this.widgets?.find(w=>w.name==="reference_"+i);
        const strength=this.widgets?.find(w=>w.name==="strength_"+i);
        if(name && (typeof name.value!=="string" || !name.value || name.value==="image" || name.value==="upload"))name.value="none";
        if(strength && typeof strength.value!=="number")strength.value=1;
      }
      if(rolesW){
        const count=Math.min(MAX_REFERENCES,Math.max(2,String(rolesW.value||"").split(",").length));
        rolesW.value=parseRoles(rolesW.value,count).join(",");
      }
      // and a workflow saved before the Two characters check carries the upload widget's value there
      const duoW = this.widgets?.find(w => w.name === "two_characters");
      if (duoW) duoW.value = savedDuo(duoW.value);
      this.snaprefSync?.(false);
      if(nodeData.name==="RefrainSetup") schedulePorts(this);
      return r;
    };
    // the panel shows the pictures; skip the default image preview the upload widget would draw
    const onDraw = nodeType.prototype.onDrawBackground;
    nodeType.prototype.onDrawBackground = function () { this.imgs = undefined; return onDraw?.apply(this, arguments); };
  },
});
