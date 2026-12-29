import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPE = "RefrainLoopPreview";
const MIN_HEIGHT = 369;
const LIMIT = 1800; // Retain a full 28-step run even at 52 calls, subject to the byte limit.
const MODES = {
  none: "Text only", cs: "Character & outfit", char: "Character",
  style: "Style", duo: "Two characters", mix: "Character + style",
};
const pad = n => String(n).padStart(2, "0");
const icons = {
  play: "M7 4l13 8-13 8z", pause: "M8 5v14M16 5v14",
  back: "M6 5v14M18 5L8 12l10 7z", next: "M18 5v14M6 5l10 7-10 7z",
  replay: "M3 10a9 9 0 1 1 2 8M3 4v6h6",
  idle: "M5 16a7 7 0 1 1 12-7l3 3M20 6v6h-6M19 16a7 7 0 0 1-12 0",
};
const icon = name => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[name]}"/></svg>`;

const CSS = `
  :host { display:block; height:100%; width:100%; box-sizing:border-box; color-scheme:dark }
  * { box-sizing:border-box }
  .monitor {
    --first:#60decd; --repeat:#ffb477; --muted:#a3b0c2; --bg:#111821; --ink:#f1f6fc;
    font:12px/1.25 system-ui, sans-serif; font-variant-numeric:tabular-nums;
    color:var(--ink); background:var(--bg); border:1px solid #344051; border-radius:10px;
    display:flex; flex-direction:column; gap:10px; padding:12px; height:100%;
    min-height:${MIN_HEIGHT}px; min-width:0; overflow:hidden; user-select:none;
  }
  .line, .tools, .legend, .step, .caption {display:flex; align-items:center; gap:7px}
  .line, .caption {justify-content:space-between}
  .eyebrow {font-size:10px; letter-spacing:1.15px; color:var(--muted); font-weight:650}
  .status {display:flex;align-items:center; gap:6px; color:var(--muted)}
  .status::before {content:""; width:7px; height:7px; background:currentColor; border-radius:50%}
  .status[data-state="live"] {color:var(--first)}
  .status[data-state="pause"] {color:var(--repeat)}
  .step b {font-size:15px; line-height:18px; font-weight:600}
  .step span {color:var(--muted)}
  .stage {display:grid; grid-template-columns:minmax(0,1fr) 102px; gap:12px; min-height:154px; flex:1}
  .screen { border-radius:7px; contain:strict; overflow:hidden; position:relative;
    border:1px solid #293749; background-color:#0a1018;
    background-image:radial-gradient(#243142 0.75px,transparent 0.75px); background-size:12px 12px;
    display:grid; place-items:center; min-width:0; }
  .screen canvas { width:100%; height:100%; position:absolute; inset:0; object-fit:contain }
  .empty {color:var(--muted);text-align:center; display:flex; align-items:center; flex-direction:column;gap:5px}
  .empty[hidden] {display:none}
  .empty svg {width:28px;height:28px;color:var(--first);stroke-width:1.5}
  .readout {display:flex;flex-direction:column;justify-content:center;gap:10px;min-width:0}
  .readout strong {font-size:34px; font-weight:550; letter-spacing:-1px; line-height:1.1}
  .readout .pass {font-size:12px; font-weight:600; color:var(--active,var(--muted))}
  .readout .mode {padding-top:8px;border-top:1px solid #34404c}
  .mode div,.topology {overflow-wrap:anywhere}
  .mode div, .mode b {font-size:11px}
  .mode b {font-weight:600;display:block;margin-top:3px;color:var(--muted)}
  .caption {font-size:11px;color:var(--muted);margin-top:-4px}
  .topology {font-weight:600;color:#dae5ef}
  .legend {font-size:11px;color:var(--muted);gap:10px}
  .legend span::before {content:"";display:inline-block;width:7px;height:7px;border-radius:2px;margin-right:4px;background:var(--first)}
  .legend span:last-child::before {background:var(--repeat)}
  .tracks {display:grid;grid-template-columns:54px minmax(0,1fr) 50px;gap:7px 8px;align-items:center}
  .track {display:flex;gap:2px;height:12px}
  .track i {flex:1;min-width:1px;background:#2c5360;border-radius:2px}
  .track i.repeat {background:#624736}
  .track i.done {background:var(--first)}
  .track i.done.repeat {background:var(--repeat)}
  .track i.current {outline:1px solid white;outline-offset:1px;transform:scaleY(1.12)}
  .pos {text-align:right;color:#dce8f5;font:11px/1.1 ui-monospace,monospace}
  .tools {gap:5px;padding-top:9px;border-top:1px solid #2a3542}
  button {background:#202c39;border:1px solid #344357;color:#e5eef8;display:inline-grid;
    place-items:center;cursor:pointer;min-width:26px;height:27px;border-radius:5px;padding:4px}
  button:disabled,input:disabled {opacity:.4;cursor:default}
  button:not(:disabled):hover {background:#374958; color:white}
  button:focus-visible,input:focus-visible {outline:2px solid var(--first); outline-offset:2px}
  button.sync {width:auto; font:600 11px system-ui; padding:0 8px;}
  button.sync[aria-pressed="true"] {color:var(--first);background:#14322f;border-color:#2c746f}
  svg {width:15px;height:15px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
  input[type=range] {flex:1; min-width:38px; margin:0 3px; accent-color:var(--first); cursor:pointer;height:18px}
`;

function template() {
  return `<style>${CSS}</style>
    <section class="monitor" aria-label="Refrain loop monitor">
      <header class="line">
        <div class="status eyebrow" id="state">Ready</div>
        <div class="step"><span class="eyebrow">Denoise</span><b id="step">—</b><span id="steps"></span></div>
      </header>
      <div class="stage">
        <div class="screen">
          <canvas width="1" height="1" aria-label="Approximate latent RGB at current block"></canvas>
          <div class="empty" id="idle">${icon("idle")}<span id="hint">Queue a Refrain image</span></div>
        </div>
        <div class="readout">
          <div><div class="eyebrow">Block</div><strong id="number">—</strong><div class="pass" id="pass">Waiting</div></div>
          <div class="mode"><div id="mode">Positive target</div><b id="ref">First image</b></div>
        </div>
      </div>
      <div class="caption">
        <span title="The output head estimates x₀ from intermediate features. This is a low-resolution latent RGB projection, not a VAE decode.">Approx. x₀ · latent RGB</span>
        <span id="speed"></span>
      </div>
      <div class="line">
        <span class="topology" id="route">28 shared blocks</span>
        <div class="legend"><span>First</span><span>Repeat</span></div>
      </div>
      <div class="tracks">
        <span class="eyebrow">Calls</span><div class="track" id="calls"></div><span class="pos" id="callPos">— / —</span>
        <span class="eyebrow">Blocks</span><div class="track" id="blocks"></div><span class="pos" id="blockPos">— / 28</span>
      </div>
      <div class="tools">
        <button id="back" aria-label="Previous block" title="Previous captured block">${icon("back")}</button>
        <button id="play" aria-label="Pause playback" title="Pause playback">${icon("pause")}</button>
        <button id="next" aria-label="Next block" title="Next captured block">${icon("next")}</button>
        <input type="range" id="seek" min="0" max="0" value="0" aria-label="Scrub through captured blocks">
        <button id="replay" aria-label="Replay buffered blocks" title="Play every buffered frame in order">${icon("replay")}</button>
        <button id="live" class="sync" aria-pressed="true" title="Follow sampling at the selected playback rate">Live</button>
      </div>
    </section>`;
}

function mount(node) {
  const host = document.createElement("div");
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = template();
  const $ = id => root.getElementById(id);
  const control = name => node.widgets?.find(w => w.name === name);
  const canvas = root.querySelector("canvas");
  const context = canvas.getContext("2d");
  const panel = root.querySelector(".monitor");
  const dom = node.addDOMWidget("refrain_monitor", "REFRAIN_MONITOR", host, {
    serialize: false, hideOnZoom: false, getMinHeight: () => MIN_HEIGHT,
  });
  dom.computeLayoutSize = () => ({ minHeight: MIN_HEIGHT, minWidth: 355 });
  const frames = [];
  // Positions are absolute within the sampling schedule. Receiving another
  // strip must not move a displayed (or paused) frame to the left.
  const slider = $("seek");
  let lastPosition = 0;
  function locate(pos) {
    let lo = 0, hi = frames.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (frames[mid].position < pos) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && pos - frames[lo-1].position < frames[lo].position - pos) lo--;
    return lo;
  }
  const cache = new Map();
  let prompt, latest, index = -1, lastPaint = 0, animation, dead = false;
  let paused = false, follow = true, lastArrival = 0, wake, byteCount = 0;
  const fps = () => Math.max(4, Math.min(60, Number(control("fps")?.value || latest?.fps || 24)));
  const cells = (id, n) => Array.from({length:n}, () => $(id).appendChild(document.createElement("i")));
  let calls = [];
  const blocks = cells("blocks", 28);
  const tracks = (packet, call) => {
    if (calls.length !== packet.order.length) {
      $("calls").replaceChildren();
      calls = cells("calls", packet.order.length);
    }
    const visited = Array(28).fill(0);
    const total = Array(28).fill(0);
    packet.order.forEach((block, i) => {
      total[block]++;
      if (i <= call) visited[block]++;
      calls[i].className = [
        packet.repeat.includes(i) ? "repeat" : "", i <= call ? "done" : "", i === call ? "current" : "",
      ].join(" ");
      calls[i].title = `Call ${i + 1} · Block ${block + 1}`;
    });
    visited.forEach((count, i) => {
      blocks[i].className = [
        count > 1 ? "repeat" : "", count ? "done" : "", i === packet.order[call] ? "current" : "",
      ].join(" ");
      blocks[i].title = `Block ${i + 1} · ${count} of ${total[i]} calls`;
    });
  };

  function clear() {
    if (animation != null) cancelAnimationFrame(animation);
    animation = null;
    clearTimeout(wake);
    for (const image of cache.values()) image.onload = null;
    cache.clear();
    frames.length = 0;
    prompt = latest = undefined;
    byteCount = lastPosition = lastArrival = lastPaint = 0;
    index = -1;
    follow = true;
    paused = false;
    slider.value = 0;
    slider.removeAttribute("aria-valuetext");
    context.clearRect(0,0,canvas.width,canvas.height);
    $("idle").hidden = false;
    $("number").textContent = $("step").textContent = "—";
    $("steps").textContent = "";
    $("mode").textContent = "Positive target";
    $("ref").textContent = "First image";
    $("pass").textContent = "Waiting";
    $("route").textContent = "28 shared blocks";
    $("callPos").textContent = "— / —";
    $("blockPos").textContent = "— / 28";
    $("calls").replaceChildren();
    calls = [];
    for (const e of blocks) { e.className = ""; e.removeAttribute("title"); }
  }

  function state() {
    const off = control("capture")?.value === "Off";
    if (off && (latest || frames.length)) clear();
    const empty = !frames.length;
    const end = index === frames.length - 1;
    const active = !end || performance.now() - lastArrival < 1200;
    $("state").textContent = off ? "Capture off" : empty ? "Ready" : paused ? "Paused" :
      !active ? "Complete" : follow ? "Live" : "Playback";
    $("state").dataset.state = paused ? "pause" : !empty && active && !off ? "live" : "";
    $("hint").textContent = off ? "Enable capture to preview" : "Queue a Refrain image";
    $("speed").textContent = fps() + " fps";
    $("live").setAttribute("aria-pressed", String(follow && !paused));
    const play = paused || !active;
    $("play").innerHTML = icon(play ? "play" : "pause");
    $("play").title = play ? "Play buffered frames" : "Pause playback";
    $("play").setAttribute("aria-label", $("play").title);
    for (const el of root.querySelectorAll("button,input")) el.disabled = empty;
    $("back").disabled = index <= 0;
    $("next").disabled = empty || end;
  }

  function preload(packet) {
    if (cache.has(packet)) return cache.get(packet);
    const image = new Image();
    image.onload = () => {
      if (!dead && frames[index]?.packet === packet) paint();
    };
    image.src = "data:image/jpeg;base64," + packet.jpeg;
    cache.set(packet, image);
    if (cache.size > 4) {
      const old = cache.keys().next().value;
      cache.get(old).onload = null;
      cache.delete(old);
    }
    return image;
  }

  function paint() {
    const frame = frames[index];
    if (!frame) return;
    const { packet:p, ix } = frame;
    const image = preload(p);
    if (!image.complete || !image.naturalWidth) return;
    if (canvas.width !== p.width || canvas.height !== p.height) {
      canvas.width = p.width; canvas.height = p.height;
    }
    context.drawImage(image, ix * p.width, 0, p.width, p.height, 0, 0, p.width, p.height);
    const [call, ref] = p.blocks[ix];
    const block = p.order[call], repeat = p.repeat.includes(call);
    $("idle").hidden = true;
    $("step").textContent = p.step ? pad(p.step) : "—";
    $("steps").textContent = p.steps ? "/ " + p.steps : "";
    $("mode").textContent = MODES[p.mode] ?? "Refrain";
    $("ref").textContent = ref ? "Reference K/V" : "No reference";
    const visit = p.order.slice(0,call+1).filter(id => id === block).length;
    $("pass").textContent = ["","First pass","Repeat · 2nd","Repeat · 3rd"][visit];
    const depth=1+p.repeat.length/12;
    $("number").textContent = pad(block + 1);
    panel.style.setProperty("--active", repeat ? "var(--repeat)" : "var(--first)");
    $("route").textContent = depth===1 ? "Single pass · 28 blocks" : p.mode === "duo" ? "Central · 8 + 12 × " + depth + " + 8" : "Distributed · " + p.repeat.length + " revisits";
    $("callPos").textContent = pad(call + 1) + " / " + p.order.length;
    $("blockPos").textContent = pad(block + 1) + " / 28";
    slider.value = frame.position;
    $("seek").setAttribute("aria-valuetext", `Step ${p.step || "?"}, call ${call+1}, block ${block+1}`);
    $("back").disabled = index <= 0;
    $("next").disabled = index >= frames.length - 1;
    tracks(p, call);
    const next = frames[index + p.blocks.length - ix];
    if (next) preload(next.packet);
  }

  function tick(now) {
    animation = null;
    if (dead || paused || index + 1 >= frames.length) return;
    const interval = 1000 / fps();
    if (now - lastPaint >= interval - .5) {
      let next = index + 1;
      // Live gradually closes the gap instead of jumping several whole
      // denoising steps on every 40th call. Replay visits every stored frame.
      if (follow && index >= 0) {
        const gap = frames.length - 1 - index;
        next = index + Math.min(Math.ceil(gap / 5), Math.ceil(Number(slider.max) / 50));
      }
      const source = preload(frames[next].packet);
      if (source.complete) {
        index = next;
        lastPaint = Math.max(lastPaint + interval, now - interval / 2);
        paint();
      }
    }
    if (index + 1 < frames.length) schedule();
    else state();
  }
  function schedule() {
    if (!dead && !paused && animation == null) animation = requestAnimationFrame(tick);
  }
  function seek(i, pause = true, live = false) {
    if (!frames.length) return;
    index = Math.max(0, Math.min(i, frames.length - 1));
    paused = pause; follow = live;
    lastPaint = performance.now();
    paint(); state(); schedule();
  }
  $("back").onclick = () => seek(index - 1);
  $("next").onclick = () => seek(index + 1);
  $("play").onclick = () => {
    if (paused) seek(index === frames.length - 1 ? 0 : index, false);
    else if (index === frames.length - 1 && performance.now() - lastArrival > 1200) seek(0, false);
    else seek(index);
  };
  slider.oninput = () => {
    if (!frames.length) return;
    seek(locate(slider.valueAsNumber));
    slider.value = frames[index].position;
  };
  $("live").onclick = () => seek(frames.length - 1, false, true);
  $("replay").onclick = () => seek(0, false);
  for (const key of ["pointerdown", "mousedown", "click", "keydown", "wheel"]) {
    host.addEventListener(key, e => e.stopPropagation());
  }
  const receive = e => {
    const p = e.detail;
    if (dead || control("capture")?.value === "Off" ||
        String(p?.node) !== String(node.id) || node.graph !== app.graph) return;
    if (!Array.isArray(p.blocks) || !p.blocks.length || ![28,40,52].includes(p.order?.length) ||
        p.repeat?.length !== p.order.length - 28 || !p.jpeg || p.width > 256 || p.height > 256) return;
    const slots = p.repeats_only ? p.repeat.length : p.order.length;
    if (!slots || !Array.isArray(p.repeat) || !Array.isArray(p.order) ||
        !p.blocks.every(pair => Array.isArray(pair) && Number.isInteger(pair[0]) &&
          pair[0] >= 0 && pair[0] < p.order.length && (!p.repeats_only || p.repeat.includes(pair[0])))) return;
    if (latest && prompt === p.prompt_id &&
        (p.call < latest.call || (p.call === latest.call && p.blocks[0][0] <= latest.blocks.at(-1)[0]))) return;
    if (!latest || prompt !== p.prompt_id || latest.order.length !== p.order.length ||
        latest.repeats_only !== p.repeats_only || latest.mode !== p.mode) {
      clear();
      prompt = p.prompt_id;
      slider.max = Math.max(1, (p.steps > 0 ? p.steps * slots : LIMIT) - 1);
      slider.value = 0;
    }
    latest = p;
    lastArrival = performance.now();
    p.blocks.forEach(([call], ix) => {
      const slot = p.repeats_only ? p.repeat.indexOf(call) : call;
      if (slot < 0 || slot >= slots) return;
      const pos = p.step > 0 ? (p.step - 1) * slots + slot : lastPosition + Number(frames.length > 0);
      lastPosition = Math.min(Number(slider.max), Math.max(lastPosition, pos));
      frames.push({packet:p, ix, position:lastPosition});
    });
    byteCount += p.jpeg.length;
    while (frames.length > LIMIT || (byteCount > 24 * 1024 * 1024 && frames.length > p.blocks.length)) {
      const first = frames[0].packet;
      frames.splice(0, first.blocks.length);
      byteCount -= first.jpeg.length;
      index = Math.max(-1, index - first.blocks.length);
    }
    state();
    if (index < 0 && paused) seek(0);
    schedule();
    clearTimeout(wake);
    wake = setTimeout(state, 1300);
  };
  api.addEventListener("refrain.loop", receive);
  const refresh = () => state();
  for (const name of ["fps", "capture"]) {
    const widget = control(name);
    if (!widget) continue;
    const previous = widget.callback;
    widget.callback = function(...args) {
      const r = previous?.apply(this, args);
      state();
      return r;
    };
  }
  state();
  return {
    refresh,
    dispose() {
      dead = true;
      api.removeEventListener("refrain.loop", receive);
      clear();
    },
  };
}

app.registerExtension({
  name: "Refrain.LoopMonitor",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== TYPE) return;
    const created = nodeType.prototype.onNodeCreated;
    const removed = nodeType.prototype.onRemoved;
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onNodeCreated = function(...args) {
      const result = created?.apply(this,args);
      this.refrainMonitor = mount(this);
      const [w,h] = this.computeSize();
      this.setSize([Math.max(454,w), Math.max(606,h)]);
      return result;
    };
    nodeType.prototype.onConfigure = function(...args) {
      const result = configured?.apply(this,args);
      this.refrainMonitor?.refresh();
      return result;
    };
    nodeType.prototype.onRemoved = function(...args) {
      this.refrainMonitor?.dispose();
      return removed?.apply(this,args);
    };
  },
});
