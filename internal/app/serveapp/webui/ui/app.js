"use strict";
const $ = id => document.getElementById(id);

// --- theme (W15) --------------------------------------------------------------------------
// System (the default: follows prefers-color-scheme), Light or Dark. A choice is a data-theme attribute on
// <html>; the stylesheet does the rest. Applied first thing, so a page reloaded in Dark does not repaint.
const THEME_STORE = "goinfer.theme.v1";
function applyTheme(t) {
  if (t !== "light" && t !== "dark") t = "system";
  if (t === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.dataset.theme = t;
  $("theme").value = t;
}
function loadTheme() {
  let t = "system";
  try { t = localStorage.getItem(THEME_STORE) || "system"; } catch { /* blocked */ }
  applyTheme(t);
}
loadTheme();
$("theme").addEventListener("change", () => {
  applyTheme($("theme").value);
  try {
    if ($("theme").value === "system") localStorage.removeItem(THEME_STORE);
    else localStorage.setItem(THEME_STORE, $("theme").value);
  } catch { /* the choice still applies to this page */ }
});
addEventListener("storage", e => { if (e.key === THEME_STORE || e.key === null) loadTheme(); });
const KEY = "goinfer.apikey";

// --- auth -------------------------------------------------------------------
$("key").value = sessionStorage.getItem(KEY) || "";
$("key").addEventListener("change", () => sessionStorage.setItem(KEY, $("key").value));
function headers(extra) {
  const h = Object.assign({"Content-Type": "application/json"}, extra || {});
  const k = ($("key").value || "").trim();
  if (k) h["Authorization"] = "Bearer " + k;
  return h;
}

// --- tabs -------------------------------------------------------------------
const TABS = ["chat", "models", "batch"];
function tab(name) {
  for (const n of TABS) {
    const active = n === name;
    const btn = $("tab-" + n);
    btn.setAttribute("aria-selected", String(active));
    btn.tabIndex = active ? 0 : -1;
    $("pane-" + n).hidden = !active;
  }
}
$("tab-chat").onclick = () => tab("chat");
$("tab-models").onclick = () => { tab("models"); loadDisk(); };
$("tab-batch").onclick = () => tab("batch");
for (let i = 0; i < TABS.length; i++) {
  $("tab-" + TABS[i]).addEventListener("keydown", e => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const next = TABS[(i + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
    $("tab-" + next).click();
    $("tab-" + next).focus();
  });
}

// --- models -----------------------------------------------------------------
// Runtime stats as first-class chrome (decision 4): model, and whatever the
// server's own decode_path names, in the header — not buried in a status line.
// models is the last /v1/models list; the header stats follow whichever one is selected.
let models = [];
let modelsFetched = false;
function showStats() {
  const stats = $("stats");
  stats.textContent = "";
  const cur = models.find(m => m.id === $("model").value) || models[0];
  if (!cur) { stats.textContent = "no model loaded"; return; }
  const add = (label, val) => {
    const s = document.createElement("span");
    const b = document.createElement("b"); b.textContent = val;
    s.appendChild(document.createTextNode(label + " ")); s.appendChild(b);
    stats.appendChild(s);
  };
  add("model", cur.id);
  if (cur.decode_path) add("path", cur.decode_path);
  showContext();
  showAttach();
}

// --- context meter (W8) -------------------------------------------------------------
// How full the conversation is, against the context window the server enforces (/v1/models publishes
// context_window from the same function that rejects an oversized prompt). "Used" is the token usage
// the server reported for the latest reply — prompt plus completion, i.e. what the conversation
// occupied when that reply finished — so it is approximate by design: the next request also carries
// your new message, and sends earlier replies without their thinking (W6). It is shown as "about".
const CTX_WARN = 0.8, CTX_FULL = 0.95;
function contextUsed() {
  for (let i = transcript.length - 1; i >= 0; i--) {
    const u = transcript[i].usage;
    if (transcript[i].role === "assistant" && u) return u.prompt_tokens + u.completion_tokens;
  }
  return 0;
}
function showContext() {
  const cur = models.find(m => m.id === $("model").value);
  const win = cur && Number.isFinite(cur.context_window) && cur.context_window > 0 ? cur.context_window : 0;
  const used = contextUsed();
  const box = $("ctx");
  if (!win || !used) { box.hidden = true; return; }
  const frac = used / win;
  const pct = Math.min(100, Math.round(frac * 100));
  box.hidden = false;
  box.classList.toggle("warn", frac >= CTX_WARN && frac < CTX_FULL);
  box.classList.toggle("full", frac >= CTX_FULL);
  $("ctx-fill").style.width = pct + "%";
  $("ctx-bar").setAttribute("aria-valuenow", String(pct));
  let text = "about " + used.toLocaleString("en-US") + " of " + win.toLocaleString("en-US") + " tokens used (" + pct + "%)";
  if (frac >= CTX_FULL) text += " — the next message will likely not fit. Start a new chat, or delete earlier exchanges.";
  else if (frac >= CTX_WARN) text += " — nearing this model's context limit.";
  $("ctx-text").textContent = text;
}
// loadModels refreshes the model list. The current choice survives a refresh; pick, when given and
// listed, replaces it (W5 selects the model it just loaded).
// --- errors that say what to do (W13) ------------------------------------------------------
// The server's failures are typed — a status, and a JSON body — and each one has a different remedy, so
// they are explained, not pasted: a bad key, a full queue and a halted server used to read alike as a
// red box of JSON. problemFor turns one into {title, detail, actions}; the server's own message stays in
// the detail. Shapes, from internal/serveapp: writeErr's {"error":{"message","type"}}; the halt gate's
// {"error":"halted","reason"}; 429 carries Retry-After.
function serverMessage(text) {
  try {
    const j = JSON.parse(text);
    if (j && j.error && typeof j.error === "object" && typeof j.error.message === "string") return {message: j.error.message};
    if (j && j.error === "halted") return {halted: true, message: typeof j.reason === "string" ? j.reason : ""};
  } catch { /* not JSON */ }
  return {message: String(text || "").slice(0, 400)};
}

// problemFor describes a failed request. status 0 means no HTTP answer at all (the network failed).
function problemFor(status, bodyText, {model = "", retryAfter = ""} = {}) {
  const m = serverMessage(bodyText);
  const retry = "retry", key = "key", models = "models", fresh = "newchat";
  if (status === 0) return {title: "Can't reach the server.", detail: "The request got no answer. Check that goinfer serve is still running, then retry.", actions: [retry]};
  if (status === 401) return {title: "The server needs an API key.", detail: "Enter it in the Server API key field on the Models tab, then retry.", actions: [key, retry]};
  if (status === 404) return {title: "The model " + JSON.stringify(model) + " isn't loaded.", detail: m.message, actions: [models, retry]};
  if (status === 413) return {title: "This request is larger than the server accepts.", detail: m.message + (m.message ? " " : "") + "Remove an image, or start a new chat.", actions: [fresh]};
  // W28: the server's message names its queue depth ("queue full (max N queued)") when it has one to give;
  // shown as "(max N)" rather than parroting "queued" twice next to "queue is full".
  if (status === 429) {
    const depth = /queue full \(max (\d+) queued\)/.exec(m.message);
    return {title: "The model is busy: its request queue is full" + (depth ? " (max " + depth[1] + ")" : "") + ".", detail: "Try again in a moment" + (retryAfter ? " (the server suggests " + retryAfter + " s)" : "") + ".", actions: [retry]};
  }
  if (status === 503 && m.halted) return {title: "The server has halted new generations.", detail: (m.message ? "Reason: " + m.message + ". " : "") + "Someone with admin access has to resume it before anything can be generated.", actions: [retry]};
  if (status === 503) return {title: "The server is at capacity.", detail: (m.message ? m.message + ". " : "") + "Try again in a moment" + (retryAfter ? " (the server suggests " + retryAfter + " s)" : "") + ".", actions: [retry]};
  if (status === 400 && /context_length_exceeded/.test(bodyText)) {
    return {title: "This conversation no longer fits in " + model + "'s context window. Start a new chat, or delete earlier exchanges to make room.", detail: m.message, actions: [fresh]};   // W8
  }
  if (status >= 400 && status < 500) return {title: "The server rejected the request.", detail: m.message, actions: []};
  if (status >= 500) return {title: "The server hit an error.", detail: m.message, actions: [retry]};
  return {title: "The request failed (HTTP " + status + ").", detail: m.message, actions: []};
}

// showProblem renders a problem into a message bubble: title, the detail as text, and a button per remedy.
// retryFn is what Retry does; the bubble removes itself first, since it is not part of the conversation.
function showProblem(content, p, retryFn) {
  const msg = content.parentElement;
  msg.classList.add("err");
  const t = document.createElement("p"); t.className = "err-title"; t.textContent = p.title;
  const parts = [t];
  if (p.detail) { const d = document.createElement("p"); d.className = "err-detail"; d.textContent = p.detail; parts.push(d); }
  const labels = {retry: "Retry", key: "Enter API key", models: "Refresh models", newchat: "New chat"};
  if (p.actions.length) {
    const row = document.createElement("div"); row.className = "err-actions";
    for (const a of p.actions) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "err-" + a; b.textContent = labels[a];
      b.onclick = () => {
        // the key field lives on the Models tab, hidden while chatting — show it, then focus it
        if (a === "key") { tab("models"); $("key").scrollIntoView({block: "center"}); $("key").focus(); return; }
        if (a === "models") { loadModels(); return; }
        if (a === "newchat") { msg.remove(); $("newchat").click(); return; }
        if (ac || editing) return;
        msg.remove();
        retryFn();
      };
      row.appendChild(b);
    }
    parts.push(row);
  }
  content.replaceChildren(...parts);
}

// A reply that was cut off keeps what arrived; this says why, and that Regenerate is the retry.
class StreamProblem extends Error {}

async function loadModels(pick) {
  try {
    let r;
    try { r = await fetch("/v1/models", {headers: headers()}); }
    catch { throw new Error("can't reach the server — is goinfer serve running?"); }
    if (r.status === 401) throw new Error("API key needed — enter it on the Models tab");   // W13
    if (!r.ok) throw new Error(problemFor(r.status, await r.text()).title);
    const j = await r.json();
    models = Array.isArray(j.data) ? j.data : [];
    modelsFetched = true;
    const sel = $("model");
    const keep = pick || sel.value;
    sel.textContent = "";
    for (const m of models) {
      const o = document.createElement("option");
      o.value = m.id; o.textContent = m.id;
      sel.appendChild(o);
    }
    if (models.some(m => m.id === keep)) sel.value = keep;
    showStats();
    renderResidentModels();   // W32
    syncEmptyState();
    loadDisk();               // P8: which on-disk entries are loaded changes with every load and unload
  } catch (e) {
    $("stats").textContent = e.message;
  }
}
$("model").addEventListener("change", () => { showStats(); renderResidentModels(); });

// --- resident models + unload (W32) -----------------------------------------------------------
// "The Models tab lists what is resident" — the same /v1/models the dropdown already reads, filtered
// to entries with a decoder (an embedding-only entry has no decode_path and nothing to unload). Each
// row gets an Unload button naming the size it would free, so the load-until-the-machine-is-full
// dead end (W5 shipped only the loading half) has a way back.
function humanGB(bytes) {
  return Number.isFinite(bytes) && bytes > 0 ? (bytes / (1 << 30)).toFixed(1) + " GB" : "";
}
function renderResidentModels() {
  const ul = $("resident-list");
  ul.textContent = "";
  const real = models.filter(m => typeof m.decode_path === "string");
  $("resident-card").hidden = real.length === 0;
  const current = $("model").value;
  for (const m of real) {
    const li = document.createElement("li");
    li.className = "resident-item";
    const name = document.createElement("span");
    name.className = "resident-name";
    name.textContent = m.id + (m.id === current ? " — in Chat" : "");
    li.appendChild(name);
    if (m.dormant === true) {
      const badge = document.createElement("span");
      badge.className = "resident-dormant";
      badge.textContent = "dormant";
      li.appendChild(badge);
    }
    const meta = document.createElement("span");
    meta.className = "note";
    const size = humanGB(m.resident_bytes);
    meta.textContent = [m.quant, m.decode_path, size].filter(x => typeof x === "string" && x).join(" · ");
    const btn = document.createElement("button");
    btn.type = "button"; btn.className = "ambient amb-surface amb-rounded resident-unload";
    btn.textContent = size ? "Unload (" + size + ")" : "Unload";
    btn.onclick = () => unloadModel(m.id, li, btn);
    li.append(meta, btn);
    ul.appendChild(li);
  }
}
async function unloadModel(name, li, btn) {
  // Mid-generation is only knowable for THIS tab's own request; another client's in-flight turn on
  // the same model is invisible here, so the generic wording states the guarantee rather than
  // claiming to know what is running elsewhere.
  const msg = generating && generating.model === name
    ? "Unload " + name + "? Your current reply will finish first; nothing new will be sent to it after that."
    : "Unload " + name + "? A request already in flight elsewhere will finish; nothing new will route to it until it is loaded again.";
  if (!confirm(msg)) return;
  btn.disabled = true;
  const note = document.createElement("span"); note.className = "note resident-note";
  li.appendChild(note);
  note.textContent = "unloading…";
  try {
    const r = await fetch("/web/models/unload", {method: "POST", headers: headers(), body: JSON.stringify({name})});
    const j = await r.json().catch(() => null);
    if (!r.ok) throw new Error((j && j.error && j.error.message) || "HTTP " + r.status);
    // A spinner that resolved here on a 202 would be lying: the model is
    // already unroutable either way, but native memory is only DEFINITELY freed on freed:true.
    note.textContent = j.status === "unloading" ? "unloading — finishing an in-flight request; its memory frees as that completes"
      : j.freed ? "unloaded — memory freed" : "unloaded — its memory is shared with another loaded entry, so it was not freed";
  } catch (e) {
    note.textContent = String(e.message || e);
    btn.disabled = false;
    return;
  }
  // No explicit pick: if this was the selected model, it is no longer in the fresh list, so
  // loadModels's own "keep the current selection only if it still exists" guard falls through to
  // whatever the rebuilt <select> defaults to — there is nothing sensible to ask it to keep instead.
  await loadModels();
}

// --- on disk (P8, task-checkpoint-fetch-2026-09.md) ----------------------------------------------
// What the pull cache holds, from /web/models/cache: a model pulled in an earlier session, or by the CLI, is loadable from
// here without pulling it again. On disk and loaded are different questions; the Resident card above answers the other.
// An entry already loaded says under which name; an interrupted pull says to re-run it. Load goes through loadPulled, the
// same confined route the pull flow's own Load button uses.
async function loadDisk() {
  let j;
  try {
    const r = await fetch("/web/models/cache", {headers: headers()});
    if (!r.ok) return;   // web routes off, or an auth problem the Models tab already reports
    j = await r.json();
  } catch { return; }
  const entries = Array.isArray(j.entries) ? j.entries : [];
  const ul = $("disk-list");
  ul.textContent = "";
  $("disk-card").hidden = entries.length === 0;
  let total = 0;
  for (const e of entries) {
    total += e.size || 0;
    const li = document.createElement("li");
    li.className = "resident-item";
    const name = document.createElement("span");
    name.className = "resident-name";
    name.textContent = e.repo;
    const meta = document.createElement("span");
    meta.className = "note";
    const what = e.kind === "split" ? "split, " + e.shards + " shards" : e.kind;
    meta.textContent = [what, e.human, e.sidecars_human ? "+ " + e.sidecars_human + " sidecar" : ""].filter(Boolean).join(" · ");
    li.append(name, meta);
    if (e.loaded) {
      const s = document.createElement("span"); s.className = "note ok"; s.textContent = "loaded as " + e.loaded;
      li.appendChild(s);
    } else if (!e.complete) {
      const s = document.createElement("span"); s.className = "note warn"; s.textContent = "incomplete: pull it again to resume";
      li.appendChild(s);
    } else {
      const msg = document.createElement("span"); msg.className = "note";
      const btn = document.createElement("button");
      btn.type = "button"; btn.className = "ambient amb-surface amb-rounded resident-unload";
      btn.textContent = "Load";
      btn.onclick = () => loadPulled(e.path, btn, msg);
      li.append(btn, msg);
    }
    ul.appendChild(li);
  }
  $("disk-total").textContent = entries.length ? entries.length + " model(s), " + humanGB(total) + " in " + j.root : "";
}

// --- images (W11) -------------------------------------------------------------------------
// Attach one image to the next message — Attach button, drop, or paste — on a model whose /v1/models
// entry says vision: true; the control is hidden otherwise. The server decodes PNG and JPEG only, and a
// photo straight off a phone would fill browser storage in a few messages, so anything that is not
// already a small PNG/JPEG is drawn onto a canvas, scaled to IMAGE_MAX_SIDE on its longest side, and
// re-encoded as JPEG (transparency flattened onto white). Vision towers resize to their own input
// size anyway (SigLIP: 896 px), so this loses nothing the model would have used.
const IMAGE_MAX_SIDE = 1344, IMAGE_KEEP_BYTES = 1_500_000, IMAGE_MAX_INPUT = 25_000_000;
// A stored or pending image is rendered, so it must be exactly this: a PNG/JPEG base64 data URI. Never a
// remote URL (a stored conversation must not be able to make the page fetch anything) or a script scheme.
const IMAGE_OK = /^data:image\/(png|jpeg);base64,[A-Za-z0-9+/]+={0,2}$/;
const IMAGE_MAX_URI = 12_000_000;
const imageOK = u => typeof u === "string" && u.length <= IMAGE_MAX_URI && IMAGE_OK.test(u);
let pendingImage = null;   // {url, info}

const visionOK = () => models.find(m => m.id === $("model").value)?.vision === true;

function showAttach() {
  const ok = visionOK();
  $("attach").hidden = !ok;
  // The thumbnail exists only while an image is pending: the page carries no <img> the user did not add.
  const box = $("attach-preview");
  box.hidden = !pendingImage;
  box.querySelector("img")?.remove();
  if (pendingImage) {
    const img = document.createElement("img");
    img.alt = "Image to send"; img.src = pendingImage.url;
    box.prepend(img);
    $("attach-info").textContent = pendingImage.info;
  }
  const note = $("attach-note");
  let text = "";
  if (pendingImage && !ok) text = "The selected model can't see images — remove the image, or choose a model that can.";
  else if (!ok && transcript.some(m => m.image)) text = "This model can't see images, so the images in this conversation won't be sent to it.";
  else if (ok && pendingImage && transcript.some(m => m.image)) text = "The model sees one image per request: this one replaces the earlier image in what is sent.";
  note.textContent = text;
  note.hidden = !text;
}

function imageNote(text) {
  $("attach-note").textContent = text;
  $("attach-note").hidden = !text;
}

// loadImage decodes a File in an <img> (the browser's own decoder, so anything it can show works), then
// keeps it as-is or re-encodes it. Resolves to {url, info} or throws a message a user can act on.
function loadImage(file) {
  return new Promise((resolve, reject) => {
    if (!file || !/^image\//.test(file.type)) return reject(new Error("That isn't an image file."));
    if (file.size > IMAGE_MAX_INPUT) return reject(new Error("That image is too large (over 25 MB)."));
    const src = URL.createObjectURL(file);
    const img = new Image();
    img.onerror = () => { URL.revokeObjectURL(src); reject(new Error("That file couldn't be read as an image.")); };
    img.onload = () => {
      const w = img.naturalWidth, h = img.naturalHeight;
      const keep = (file.type === "image/png" || file.type === "image/jpeg") && Math.max(w, h) <= IMAGE_MAX_SIDE && file.size <= IMAGE_KEEP_BYTES;
      if (keep) {
        const fr = new FileReader();
        fr.onload = () => { URL.revokeObjectURL(src); imageOK(fr.result) ? resolve({url: fr.result, info: w + "×" + h}) : reject(new Error("That image couldn't be prepared.")); };
        fr.onerror = () => { URL.revokeObjectURL(src); reject(new Error("That file couldn't be read.")); };
        fr.readAsDataURL(file);
        return;
      }
      const scale = Math.min(1, IMAGE_MAX_SIDE / Math.max(w, h));
      const cw = Math.max(1, Math.round(w * scale)), ch = Math.max(1, Math.round(h * scale));
      const c = document.createElement("canvas");
      c.width = cw; c.height = ch;
      const g = c.getContext("2d");
      g.fillStyle = "#fff"; g.fillRect(0, 0, cw, ch);
      g.drawImage(img, 0, 0, cw, ch);
      URL.revokeObjectURL(src);
      const url = c.toDataURL("image/jpeg", 0.9);
      imageOK(url) ? resolve({url, info: cw + "×" + ch + (scale < 1 ? " (scaled from " + w + "×" + h + ")" : " (converted to JPEG)")}) : reject(new Error("That image couldn't be prepared."));
    };
    img.src = src;
  });
}

async function attachFile(file) {
  if (ac || editing) return;
  if (!visionOK()) { imageNote("The selected model can't see images."); return; }
  try {
    pendingImage = await loadImage(file);
    showAttach();
  } catch (e) {
    imageNote(String(e.message || e));
  }
}

$("attach").onclick = () => $("attach-file").click();
$("attach-file").addEventListener("change", () => { const f = $("attach-file").files[0]; $("attach-file").value = ""; if (f) attachFile(f); });
$("attach-remove").onclick = () => { pendingImage = null; showAttach(); };
$("prompt").addEventListener("paste", e => {
  const f = [...(e.clipboardData?.files || [])].find(f => f.type.startsWith("image/"));
  if (f) { e.preventDefault(); attachFile(f); }
});
// Drop anywhere on the chat pane. dragover must be cancelled for drop to fire at all.
$("pane-chat").addEventListener("dragover", e => { if ([...(e.dataTransfer?.types || [])].includes("Files")) e.preventDefault(); });
$("pane-chat").addEventListener("drop", e => {
  const f = [...(e.dataTransfer?.files || [])].find(f => f.type.startsWith("image/"));
  if (!f) return;
  e.preventDefault();
  attachFile(f);
});

// --- text/source file attach (W20) ---------------------------------------------------------
// One or more text files, read and fenced CLIENT-SIDE, then prepended to the message text — never a
// server-side content part the way images are, so there is nothing for the server to do
// differently and no new route. A file that doesn't decode as text (a binary, a PDF, a picture) is
// refused, not silently mangled with replacement characters. PDF extraction is its own, much larger
// decision (a parser, in pure Go with no new root dependency, or in the browser with no external
// script) and is out of scope here.
const DOC_MAX_BYTES = 262_144, DOC_MAX_FILES = 5;
let pendingDocs = [];   // [{name, content}], most recently attached last
const LANG_BY_EXT = {
  go: "go", py: "python", js: "javascript", mjs: "javascript", cjs: "javascript", ts: "typescript",
  tsx: "tsx", jsx: "jsx", rs: "rust", c: "c", h: "c", cc: "cpp", cpp: "cpp", hpp: "cpp", java: "java",
  kt: "kotlin", swift: "swift", rb: "ruby", php: "php", sh: "bash", bash: "bash", zsh: "bash",
  sql: "sql", json: "json", yaml: "yaml", yml: "yaml", toml: "toml", css: "css", html: "html",
  xml: "xml", md: "markdown",
};
function langFor(name) {
  const ext = name.slice(name.lastIndexOf(".") + 1).toLowerCase();
  return LANG_BY_EXT[ext] || "";
}
function docNote(text) {
  $("doc-note").textContent = text;
  $("doc-note").hidden = !text;
}
function showDocs() {
  const ul = $("doc-preview");
  ul.textContent = "";
  ul.hidden = pendingDocs.length === 0;
  pendingDocs.forEach((d, i) => {
    const li = document.createElement("li");
    li.className = "doc-chip";
    const name = document.createElement("span");
    name.className = "doc-name";
    name.textContent = d.name + " (" + d.content.length.toLocaleString() + " chars)";
    const rm = document.createElement("button");
    rm.type = "button"; rm.textContent = "×"; rm.setAttribute("aria-label", "Remove " + d.name);
    rm.onclick = () => { pendingDocs.splice(i, 1); showDocs(); };
    li.append(name, rm);
    ul.appendChild(li);
  });
}
// readDocFile: a NUL byte or an invalid UTF-8 sequence means "not text" — refused rather than
// silently decoded with replacement characters, which would send the model mangled garbage.
function readDocFile(file) {
  return new Promise((resolve, reject) => {
    if (file.size > DOC_MAX_BYTES) return reject(new Error(file.name + " is larger than " + Math.round(DOC_MAX_BYTES / 1024) + " KB — trim it or paste an excerpt."));
    const fr = new FileReader();
    fr.onerror = () => reject(new Error("couldn't read " + file.name));
    fr.onload = () => {
      const bytes = new Uint8Array(fr.result);
      if (bytes.includes(0)) return reject(new Error(file.name + " looks like a binary file, not text."));
      let content;
      try { content = new TextDecoder("utf-8", {fatal: true}).decode(bytes); }
      catch { return reject(new Error(file.name + " isn't valid UTF-8 text.")); }
      resolve({name: file.name, content});
    };
    fr.readAsArrayBuffer(file);
  });
}
async function attachDocs(files) {
  if (ac || editing) return;
  for (const file of files) {
    if (pendingDocs.length >= DOC_MAX_FILES) { docNote("Up to " + DOC_MAX_FILES + " files per message."); break; }
    try { pendingDocs.push(await readDocFile(file)); docNote(""); }
    catch (e) { docNote(String(e.message || e)); }
  }
  showDocs();
}
$("attach-doc").onclick = () => $("doc-file").click();
$("doc-file").addEventListener("change", () => { const files = [...$("doc-file").files]; $("doc-file").value = ""; if (files.length) attachDocs(files); });
$("pane-chat").addEventListener("drop", e => {
  const files = [...(e.dataTransfer?.files || [])].filter(f => !f.type.startsWith("image/"));
  if (!files.length) return;
  e.preventDefault();
  attachDocs(files);
});
// fenceDocs is what actually gets prepended to the message: the user's own text, not a hidden
// system aside, so what they typed/sent/saved and what the model read can never drift apart (W7's
// edit and regenerate then apply to it exactly as sent, same as any other part of the message).
function fenceDocs(docs) {
  return docs.map(d => "`" + d.name + "`:\n```" + langFor(d.name) + "\n" + d.content.replace(/\n?$/, "\n") + "```\n\n").join("");
}

loadModels();

// --- chat -------------------------------------------------------------------
// transcript is the conversation — one entry per turn: {role, content, model?, meta?, state?}, where
// state is "generating" (streaming now), "stopped" (Stop pressed) or "interrupted" (the page was
// reloaded mid-stream). What the API is sent is DERIVED from it (apiMessages), so the log on screen,
// what is saved, and what the model sees cannot drift apart.
const transcript = [];
let ac = null;
let generating = null;   // the in-progress assistant entry
const apiMessages = () => {
  // A past reply goes back WITHOUT its thinking (W6) — what Qwen3's own template does with history, and
  // it keeps a long reasoning trace from eating the context window on every later turn.
  // W11: the server takes ONE image per request, so only the most recent image in the conversation is
  // sent, as an image_url part on the message it came with — and none at all to a model that cannot see.
  const list = transcript.filter(m => m !== generating);
  const lastImage = visionOK() ? list.findLastIndex(m => m.role === "user" && m.image) : -1;
  const msgs = list.map((m, i) => {
    if (m.role === "assistant") return {role: "assistant", content: answerOf(m.content)};
    if (i !== lastImage) return {role: "user", content: m.content};
    const parts = [];
    if (m.content) parts.push({type: "text", text: m.content});
    parts.push({type: "image_url", image_url: {url: m.image}});
    return {role: "user", content: parts};
  });
  const sys = systemText();
  return sys ? [{role: "system", content: sys}, ...msgs] : msgs;   // W4
};

// --- thinking (W6) --------------------------------------------------------------
// Reasoning models put their thinking in the SAME content stream as the answer — the server does not
// split it — so the page folds it. Two shapes are recognised, both measured from real serve output:
//
//   Qwen3 and kin   "<think>\n…</think>\n\nanswer". The opening tag counts only as the very first thing
//                   in the reply, so an answer that merely mentions the tag is not folded. A "</think>" with
//                   NO opening tag also folds everything before it: some templates open the thinking in
//                   the prompt, so the model's output starts inside it.
//   gpt-oss         "<|channel|>analysis<|message|>…<|end|><|start|>assistant<|channel|>final<|message|>answer".
//
// splitThinking returns null for a reply with no thinking, else {thinking, answer, open}, where open means
// the model is still thinking. live says the reply is still streaming: only then is a half-arrived tag
// held back instead of shown, since after the stream "<thi" is just what the model said.
const THINK_OPEN = "<think>", THINK_CLOSE = "</think>";
const H_ANALYSIS = "<|channel|>analysis<|message|>", H_FINAL = "<|channel|>final<|message|>";
const H_END = "<|end|>", H_START = "<|start|>assistant";
const H_TAIL = /(<\|return\|>|<\|end\|>)\s*$/;

// heldBack is how many trailing characters of s could be the start of tag — hidden while live, so a
// closing tag split across two chunks never flashes on screen.
function heldBack(s, tag) {
  for (let n = Math.min(tag.length - 1, s.length); n > 0; n--) if (tag.startsWith(s.slice(-n))) return n;
  return 0;
}
const trimLive = (s, tag, live) => live ? s.slice(0, s.length - heldBack(s, tag)) : s;

function splitThinking(text, live) {
  const t = text.trimStart();
  if (live && t && t.length < H_ANALYSIS.length && (THINK_OPEN.startsWith(t) || H_ANALYSIS.startsWith(t) || H_FINAL.startsWith(t))) {
    return {thinking: "", answer: "", open: true, pending: true};   // could still be a tag, or not: show nothing yet
  }
  if (t.startsWith(THINK_OPEN)) {
    const body = t.slice(THINK_OPEN.length), i = body.indexOf(THINK_CLOSE);
    if (i < 0) return {thinking: trimLive(body, THINK_CLOSE, live), answer: "", open: live};
    return {thinking: body.slice(0, i), answer: body.slice(i + THINK_CLOSE.length).trimStart(), open: false};
  }
  if (t.startsWith(H_ANALYSIS)) {
    const body = t.slice(H_ANALYSIS.length), i = body.indexOf(H_END);
    if (i < 0) return {thinking: trimLive(body, H_END, live), answer: "", open: live};
    const rest = body.slice(i + H_END.length), f = rest.indexOf(H_FINAL);
    // between the two channels the model is still, as far as the reader can tell, thinking
    if (f < 0) return {thinking: body.slice(0, i), answer: "", open: live && H_START.startsWith(rest.trim().slice(0, H_START.length)) };
    return {thinking: body.slice(0, i), answer: trimLive(rest.slice(f + H_FINAL.length).replace(H_TAIL, ""), H_END, live), open: false};
  }
  if (t.startsWith(H_FINAL)) return {thinking: "", answer: trimLive(t.slice(H_FINAL.length).replace(H_TAIL, ""), H_END, live), open: false};
  const c = text.indexOf(THINK_CLOSE);
  if (c >= 0) return {thinking: text.slice(0, c), answer: text.slice(c + THINK_CLOSE.length).trimStart(), open: false};
  return null;
}

// answerOf is a reply without its thinking: what later turns send back. copyOf is what Copy copies —
// the answer, or the whole reply when there is no answer to copy (stopped mid-thought).
function answerOf(text) {
  const p = splitThinking(text, false);
  return p ? p.answer : text;
}
const copyOf = text => answerOf(text) || text;

// renderReply draws a model reply into out: straight through Markdown.render when there is no
// thinking, otherwise a folded <details> (collapsed by default) above the answer. The <details> is
// built once and then UPDATED, so a reader who opens it mid-stream keeps it open while tokens arrive.
// Both parts go through Markdown.render — thinking is model output too, and gets no more trust.
// e is the transcript entry: its thought (seconds) labels the fold, and a finished reply with no state
// that thought but never answered says so rather than showing an empty bubble.
// jsonBlock shows a structured reply (one generated under a response schema) as a JSON code block, so its
// indentation survives Markdown and Copy on the block copies the JSON. The fence is longer than any run of
// backticks inside the reply, so a value that contains a fence cannot close it early.
function jsonBlock(text) {
  let n = 3;
  for (const m of text.matchAll(/`+/g)) n = Math.max(n, m[0].length + 1);
  const fence = "`".repeat(n);
  return fence + "json\n" + text + "\n" + fence;
}
function renderReply(out, text, live, e) {
  const shown = t => (e && e.structured && t) ? jsonBlock(t) : t;
  const p = splitThinking(text, live);
  let box = out.firstElementChild;
  const folded = box && box.classList.contains("think");
  if (!p) {
    if (folded) out.replaceChildren();
    text = shown(text);   // a structured reply is wrapped as a JSON block BEFORE the one Markdown.render call
    Markdown.render(out, text);
    hidePreviewsWhileLive(out, live);
    return;
  }
  if (p.pending) {
    out.replaceChildren();
    return;
  }
  if (!folded) {
    box = document.createElement("details");
    box.className = "think";
    const sum = document.createElement("summary");
    const body = document.createElement("div");
    body.className = "think-body md";
    box.appendChild(sum); box.appendChild(body);
    const ans = document.createElement("div");
    ans.className = "think-answer";
    out.replaceChildren(box, ans);
  }
  const [sum, body] = box.children, ans = out.children[1];
  sum.textContent = p.open ? "Thinking…" : (e && Number.isFinite(e.thought) ? "Thought for " + e.thought.toFixed(e.thought < 10 ? 1 : 0) + "s" : "Thinking");
  box.classList.toggle("live", p.open);
  Markdown.render(body, p.thinking);
  if (p.answer || live || !p.thinking || (e && e.state)) {
    Markdown.render(ans, shown(p.answer));
  } else {
    ans.replaceChildren();
    const n = document.createElement("p");
    n.className = "note";
    n.textContent = "No answer after the thinking — the model stopped before it answered.";
    ans.appendChild(n);
  }
  hidePreviewsWhileLive(out, live);
}

// hidePreviewsWhileLive (W25): a code block is rebuilt from scratch on every streamed frame
// (Markdown.render replaces the whole container), so an open preview would just flicker away on
// the next token — the Preview button is hidden until the reply is no longer live, rather than
// offering something that immediately breaks.
function hidePreviewsWhileLive(out, live) {
  out.querySelectorAll(".md-preview").forEach(b => { b.hidden = live; });
}

// --- copy (W2) ----------------------------------------------------------------
// The raw text each message was rendered from. A message's Copy button copies THIS — the Markdown
// source — not the rendered text, so pasting it elsewhere keeps its formatting.
const sources = new WeakMap();

// copySafe is the text a Copy button puts on the clipboard: what the reader saw, without the characters that are
// invisible on the page and act when pasted, most of all into a terminal. It drops control characters other than tab
// and newline, the bidirectional embeddings, overrides and isolates that reorder displayed text, and zero-width and
// invisible format characters. A line ending of any kind becomes a newline, as the page shows it. A joiner or a
// direction mark is kept only where it has a job: alone, between two non-ASCII characters (an emoji sequence, Persian
// or Indic text). Tag characters are kept only after the black flag, where they spell a flag.
const isNonASCII = c => c !== undefined && c > "\x7F";
function copySafe(s) {
  return String(s).replace(/\r\n?|[\u2028\u2029]/g, "\n")
    .replace(/[\u0000-\u0008\u000B-\u001F\u007F-\u009F\u00AD\u180E\u200B\u202A-\u202E\u2060-\u206F\uFEFF]/g, "")
    .replace(/(\u{1F3F4}?)[\u{E0000}-\u{E007F}]+/gu, (m, flag) => flag ? m : "")
    .replace(/[\u061C\u200C-\u200F]+/g, (m, at, all) => m.length === 1 && isNonASCII(all[at - 1]) && isNonASCII(all[at + 1]) ? m : "");
}

// copyText tries the async clipboard API, then falls back to a selected textarea. The fallback is not
// an edge case: the async API only exists in a SECURE context, and the page opened from another
// machine at a plain-http LAN address (a phone on the LAN, W16) is not one.
async function copyText(s) {
  s = copySafe(s);
  if (navigator.clipboard && window.isSecureContext) {
    try { await navigator.clipboard.writeText(s); return; } catch { /* fall through */ }
  }
  const ta = document.createElement("textarea");
  ta.value = s;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed"; ta.style.top = "0"; ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } catch { ok = false; }
  ta.remove();
  if (!ok) throw new Error("copy refused");
}

function flash(btn, label) {
  if (!btn.dataset.label) btn.dataset.label = btn.textContent;
  btn.textContent = label;
  clearTimeout(btn.flashTimer);
  btn.flashTimer = setTimeout(() => { btn.textContent = btn.dataset.label; }, 1500);
}

// One delegated handler for every Copy button in the log. Code-block buttons are rebuilt on each
// streamed frame by Markdown.render, so binding them individually would drop handlers mid-stream.
$("log").addEventListener("click", async e => {
  const btn = e.target.closest("button.md-copy, button.msg-copy");
  if (!btn) return;
  const text = btn.classList.contains("md-copy")
    ? btn.closest(".md-code")?.querySelector("pre code")?.textContent
    : sources.get(btn.closest(".msg")?.children[1]);
  if (text == null) return;
  try { await copyText(text); flash(btn, "Copied"); }
  catch { flash(btn, "Copy failed"); }
});

// --- rendered code preview (W25) --------------------------------------------------------------
// A sandboxed iframe, or not at all. sandbox="" (every restriction on, NO allow-scripts, NO allow-same-origin) gives the document
// a unique, opaque origin and runs no script in it: it cannot read this page's cookies, storage or API key, cannot navigate this
// page, and cannot compute a destination from anything it knows, so a previewed page is a static render. The CSP baked into the
// document blocks every subresource request (images, fonts, frames, forms, base). A meta refresh is an automatic feature the
// sandbox turns off with scripts (the browser gate previews a page that tries each of these and counts what reaches a listener).
// What is left is a link the reader clicks: a preview shows what the model wrote, and that includes a link the model chose. An earlier version ran scripts here, and a script could redirect the frame with data it had been handed, so the
// preview no longer runs them. Loaded via iframe.src on a data: URI — never .srcdoc, which
// TestWebUI_noHTMLStringSinks bans outright as an HTML-string sink.
function previewDoc(html) {
  const csp = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; form-action 'none'; base-uri 'none';";
  const doc = '<meta http-equiv="Content-Security-Policy" content="' + csp.replace(/"/g, "&quot;") + '">' + html;
  return "data:text/html;charset=utf-8;base64," + btoa(unescape(encodeURIComponent(doc)));
}
$("log").addEventListener("click", e => {
  const btn = e.target.closest("button.md-preview");
  if (!btn || btn.disabled) return;
  const wrap = btn.closest(".md-code");
  let frame = wrap?.nextElementSibling;
  if (!(frame && frame.classList.contains("md-preview-frame"))) {
    const code = wrap?.querySelector("pre code")?.textContent;
    if (code == null) return;
    frame = document.createElement("iframe");
    frame.className = "md-preview-frame";
    frame.setAttribute("sandbox", ""); // no allow-scripts: see previewDoc
    frame.setAttribute("title", "Preview");
    frame.src = previewDoc(code);
    frame.hidden = true; // the toggle below shows it
    wrap.after(frame);
  }
  frame.hidden = !frame.hidden;
  btn.textContent = frame.hidden ? "Preview" : "Hide preview";
});

// --- persistence (W3) and conversations (W9) -------------------------------------------
// Every conversation survives a reload, in localStorage, ONE KEY PER CONVERSATION (CHAT_PREFIX + id):
// {v: 2, id, title, titled, updated, messages}. One key each, rather than one key for all, so the
// once-a-second save while a reply streams rewrites only the conversation being written, and so a
// conversation that cannot be read costs only itself. There is no separate index to fall out of step:
// the list is read from the keys. Every failure mode is non-fatal — storage blocked, quota exceeded,
// or a value this page cannot read (set aside under its key + ".unreadable", never destroyed).
//
// Which conversation a tab shows is per TAB (sessionStorage), so two tabs can have different chats
// open; a new tab opens the most recently updated one. W3's single conversation (LEGACY_STORE) is
// migrated into a conversation of its own, once, and opened.
const CHAT_PREFIX = "goinfer.chat.v2.";
const LEGACY_STORE = "goinfer.chat.v1";
const CURRENT_CHAT = "goinfer.chat.current";
const CHAT_ID_OK = /^[a-z0-9]{1,32}$/;
// titled says where the title came from: "first" = provisional, from the first message, model not yet
// asked; "tried" = provisional, and the model's attempt gave nothing usable; "model"; "user" (renamed).
const TITLED = new Set(["first", "tried", "model", "user"]);

const newChatId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
const freshChat = () => ({id: newChatId(), title: "", titled: "", updated: 0, stored: false});
let currentChat = freshChat();

// provisionalTitle is the instant title: the first message, one line, cut to fit the list.
function provisionalTitle(text) {
  const t = text.replace(/\s+/g, " ").trim();
  return t.length > 48 ? t.slice(0, 47) + "…" : t;
}

function storeFailed() {
  $("store-note").textContent = "This conversation can't be kept across a reload (browser storage is full or blocked) — " +
    "it stays on screen until you close or reload the page.";
  $("store-note").hidden = false;
}

function rememberCurrent() {
  try { sessionStorage.setItem(CURRENT_CHAT, currentChat.id); } catch { /* blocked */ }
}

// save writes the current conversation. An empty new chat is not written — it is not a conversation
// until something is said in it. bump=false keeps its place in the list (a rename is not activity).
function save(bump = true) {
  if (!transcript.length && !currentChat.stored) return;
  if (!currentChat.title) {
    const first = transcript.find(m => m.role === "user");
    if (first) { currentChat.title = provisionalTitle(first.content); currentChat.titled = "first"; }
  }
  if (bump || !currentChat.updated) currentChat.updated = Date.now();
  const c = currentChat;
  try {
    const last = transcript[transcript.length - 1];
    const running = !!(last && last.role === "assistant" && last.job && (last.state === "generating" || last.state === "interrupted"));   // W29: for the list
    // W31: the running job's id, cheaply available to the list without a full message parse — what
    // lets a background reply be cancelled from there directly, without switching to it first.
    const job = running ? last.job : undefined;
    localStorage.setItem(CHAT_PREFIX + c.id, JSON.stringify({v: 2, id: c.id, title: c.title, titled: c.titled, updated: c.updated, running, job, messages: transcript}));
    $("store-note").hidden = true;
    if (!c.stored) { c.stored = true; renderChatList(); }
  } catch {
    storeFailed();
  }
  rememberCurrent();
}

// parseMessages validates stored messages field by field: this is data, and it is rendered.
// hadGenerating reports a reply that was streaming when the page went away.
function parseMessages(list) {
  const out = [];
  let hadGenerating = false;
  for (const m of list) {
    if (!m || (m.role !== "user" && m.role !== "assistant") || typeof m.content !== "string") continue;
    const e = { role: m.role, content: m.content };
    if (m.role === "user" && imageOK(m.image)) e.image = m.image;   // W11: anything else is dropped, not rendered
    if (m.role === "assistant" && typeof m.job === "string" && JOB_ID_OK.test(m.job)) e.job = m.job;   // W27
    if (typeof m.model === "string") e.model = m.model;
    if (m.role === "assistant" && typeof m.path === "string" && m.path.length <= 200) e.path = m.path;   // W18
    if (m.role === "assistant" && m.structured === true) e.structured = true;   // generated under a response schema
    if (typeof m.meta === "string") e.meta = m.meta;
    if (m.state === "stopped" || m.state === "interrupted" || m.state === "failed" || m.state === "cancelled") e.state = m.state;
    if (typeof m.note === "string" && m.note.length <= 500) e.note = m.note;   // W13
    if (m.state === "generating") { e.state = "interrupted"; hadGenerating = true; }   // it was streaming when the page went away
    if (typeof m.thought === "number" && Number.isFinite(m.thought) && m.thought >= 0) e.thought = m.thought;   // W6
    const u = m.usage, tok = x => Number.isSafeInteger(x) && x >= 0;
    if (u && tok(u.prompt_tokens) && tok(u.completion_tokens)) e.usage = {prompt_tokens: u.prompt_tokens, completion_tokens: u.completion_tokens};   // W8
    out.push(e);
  }
  return {messages: out, hadGenerating};
}

// setAside moves an unreadable value out of the live key, keeping it.
function setAside(key, raw) {
  try { localStorage.setItem(key + ".unreadable", raw); localStorage.removeItem(key); } catch { /* leave it */ }
}

// readChat returns a stored conversation, or null when there is none (or it could not be read, in
// which case it has been set aside). withMessages=false skips message validation, for the list.
function readChat(id, withMessages = true) {
  if (!CHAT_ID_OK.test(id)) return null;
  const key = CHAT_PREFIX + id;
  let raw;
  try { raw = localStorage.getItem(key); } catch { return null; }
  if (!raw) return null;
  let d = null;
  try { d = JSON.parse(raw); } catch { /* unreadable */ }
  if (!d || d.v !== 2 || d.id !== id || !Array.isArray(d.messages)) { setAside(key, raw); return null; }
  const c = {
    id, stored: true,
    title: typeof d.title === "string" ? d.title.slice(0, 200) : "",
    titled: TITLED.has(d.titled) ? d.titled : "user",
    updated: Number.isFinite(d.updated) ? d.updated : 0,
    running: d.running === true,   // W29
    job: typeof d.job === "string" && JOB_ID_OK.test(d.job) ? d.job : "",   // W31
  };
  if (withMessages) Object.assign(c, parseMessages(d.messages));
  return c;
}

// listChats reads every stored conversation's metadata, most recently updated first.
function listChats() {
  const ids = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k && k.startsWith(CHAT_PREFIX) && CHAT_ID_OK.test(k.slice(CHAT_PREFIX.length))) ids.push(k.slice(CHAT_PREFIX.length));
    }
  } catch { return []; }
  return ids.map(id => readChat(id, false)).filter(Boolean).sort((a, b) => b.updated - a.updated);
}

// migrateLegacy turns W3's single conversation into a W9 conversation, once. Returns its id, or null.
function migrateLegacy() {
  let raw;
  try { raw = localStorage.getItem(LEGACY_STORE); } catch { return null; }
  if (!raw) return null;
  let d = null;
  try { d = JSON.parse(raw); } catch { /* unreadable */ }
  if (!d || d.v !== 1 || !Array.isArray(d.messages)) { setAside(LEGACY_STORE, raw); return null; }
  const {messages} = parseMessages(d.messages);
  const c = freshChat();
  const first = messages.find(m => m.role === "user");
  const value = {v: 2, id: c.id, title: first ? provisionalTitle(first.content) : "", titled: "first", updated: Date.now(), messages};
  try {
    if (messages.length) localStorage.setItem(CHAT_PREFIX + c.id, JSON.stringify(value));
    localStorage.removeItem(LEGACY_STORE);
  } catch { return null; }   // quota: leave the legacy value where it is, try again next load
  return messages.length ? c.id : null;
}

// --- system prompt (W4) -----------------------------------------------------------
// A SETTING, not part of a conversation: it has its own key, survives New chat and reloads, and is
// prepended to every request (apiMessages) when non-blank, trimmed. The route accepts a system message
// for every family — templates without a system role fold it into a user turn server-side. It is not
// written into the transcript, because it is applied per request, not said once. W9 (separate
// conversations) may make it per-conversation.
const SYSTEM_STORE = "goinfer.system.v1";
const systemText = () => $("system").value.trim();
function showSystemState() { $("system-state").textContent = systemText() ? "· active" : ""; }
function saveSystem() {
  try {
    if (systemText()) localStorage.setItem(SYSTEM_STORE, $("system").value);
    else localStorage.removeItem(SYSTEM_STORE);
  } catch {
    storeFailed();
  }
}
// --- sampling controls (W10) ---------------------------------------------------------
// Every sampling field /v1/chat/completions accepts, as a SETTING like the system prompt: kept in its own
// key, across reloads and new chats, followed across tabs. A blank optional field is not sent, so the
// server's default applies (a blank seed means a fresh random one — M-03). Ranges are OpenAI's documented
// ones; the server rejects some of them itself (temperature < 0, top_p outside [0,1]) and accepts the
// rest unchecked, so the page checks them all and REFUSES to send an out-of-range value rather than
// clamping it into one the user did not choose.
const SAMPLING_STORE = "goinfer.sampling.v1";
function rangeField(lo, hi, integer, label) {
  return t => {
    const v = Number(t);
    if (t.trim() === "" || !Number.isFinite(v) || (integer && !Number.isInteger(v)) || v < lo || v > hi) {
      return {error: label + " must be " + (integer ? "a whole number" : "a number") + " from " + lo + " to " + hi};
    }
    return {value: v};
  };
}
// stopField reads one stop sequence per line; "\n" and "\t" stand for a newline and a tab.
function stopField(t) {
  const list = t.split("\n").map(l => l.replace(/\r$/, "")).filter(l => l !== "")
    .map(l => l.replace(/\\(\\|n|t)/g, (_, c) => c === "n" ? "\n" : c === "t" ? "\t" : "\\"));
  return list.length ? {value: list} : {};
}
// schemaField reads the response schema: a JSON Schema, or a whole response_format object pasted from an API call
// ({"type":"json_schema","json_schema":{"name":…,"schema":{…}}}). Either becomes the request's response_format. The
// server compiles the schema and refuses one it cannot enforce, with the reason; this only checks it is a JSON object.
function schemaField(t) {
  let v;
  try { v = JSON.parse(t); } catch (err) { return {error: "Response schema is not valid JSON (" + String(err.message).slice(0, 120) + ")"}; }
  if (v === null || typeof v !== "object" || Array.isArray(v)) return {error: "Response schema must be a JSON object"};
  const wrapped = v.type === "json_schema" && v.json_schema && typeof v.json_schema === "object" && !Array.isArray(v.json_schema);
  if (wrapped) {
    const inner = v.json_schema.schema;
    if (inner === null || typeof inner !== "object" || Array.isArray(inner)) return {error: "Response schema: json_schema.schema must be a JSON object"};
    const name = typeof v.json_schema.name === "string" && v.json_schema.name.trim() ? v.json_schema.name.trim() : "response";
    return {value: {type: "json_schema", json_schema: {name, schema: inner}}};
  }
  return {value: {type: "json_schema", json_schema: {name: "response", schema: v}}};
}
const SAMPLING = [
  {id: "temp", key: "temperature", def: "", required: false, parse: rangeField(0, 2, false, "Temperature")},
  {id: "max", key: "max_tokens", def: "2048", required: true, parse: rangeField(1, 131072, true, "Max tokens")},
  {id: "top-p", key: "top_p", def: "", parse: rangeField(0, 1, false, "top_p")},
  {id: "top-k", key: "top_k", def: "", parse: rangeField(0, 1000000, true, "top_k")},
  {id: "seed", key: "seed", def: "", parse: rangeField(-Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER, true, "Seed")},
  {id: "freq-pen", key: "frequency_penalty", def: "", parse: rangeField(-2, 2, false, "Frequency penalty")},
  {id: "pres-pen", key: "presence_penalty", def: "", parse: rangeField(-2, 2, false, "Presence penalty")},
  {id: "stop", key: "stop", def: "", parse: stopField},
  {id: "schema", key: "response_format", def: "", max: 65536, parse: schemaField},   // structured output: not a sampling knob, but kept and sent like one
];

// readSampling returns {params} to merge into a request, or {error, field} for the first bad field. It also
// marks every field valid or invalid, so the reason is visible where it is.
function readSampling() {
  const params = {};
  let first = null;
  for (const f of SAMPLING) {
    const el = $(f.id), t = el.value;
    const badInput = !!(el.validity && el.validity.badInput);
    const r = (!badInput && t.trim() === "" && !f.required) ? {} : f.parse(badInput ? "NaN" : t);
    el.setAttribute("aria-invalid", String(!!r.error));
    el.classList.toggle("invalid", !!r.error);
    if (r.error && !first) first = {error: r.error, field: el};
    if (r.value !== undefined) params[f.key] = r.value;
  }
  $("sampling-error").hidden = !first;
  $("sampling-error").textContent = first ? first.error : "";
  return first || {params};
}

// samplingOK is the guard every action that asks for a reply runs FIRST, before it changes the
// conversation: a regenerate that removed the old reply and then could not send would lose it.
function samplingOK() {
  const r = readSampling();
  if (!r.error) return true;
  if (!r.field.closest("details") || r.field.closest("details").open === false) $("sampling-box").open = true;
  r.field.focus();
  $("chat-status").textContent = "Fix the settings first: " + r.error + ".";
  return false;
}

function showSamplingState() {
  const custom = SAMPLING.filter(f => f.id !== "schema" && $(f.id).value !== f.def).length;
  const schemaOn = $("schema").value.trim() !== "";   // visible while the box is closed: a schema changes the shape of EVERY reply
  $("sampling-state").textContent = (custom ? "· " + custom + " changed" : "") + (schemaOn ? (custom ? " " : "") + "· schema on" : "");
  readSampling();
}
function saveSampling() {
  const v = {};
  for (const f of SAMPLING) v[f.id] = $(f.id).value;
  try {
    if (SAMPLING.every(f => v[f.id] === f.def)) localStorage.removeItem(SAMPLING_STORE);
    else localStorage.setItem(SAMPLING_STORE, JSON.stringify({v: 1, fields: v}));
  } catch {
    storeFailed();
  }
}
function loadSampling() {
  let stored = null;
  try { stored = JSON.parse(localStorage.getItem(SAMPLING_STORE) || "null"); } catch { /* unreadable: defaults */ }
  const fields = stored && stored.v === 1 && stored.fields && typeof stored.fields === "object" ? stored.fields : {};
  for (const f of SAMPLING) {
    const t = fields[f.id];
    $(f.id).value = typeof t === "string" && t.length <= (f.max || 4000) ? t : f.def;   // data, and shown: strings only
  }
  showSamplingState();
}

function loadSystem() {
  try { $("system").value = localStorage.getItem(SYSTEM_STORE) || ""; } catch { /* blocked */ }
  showSystemState();
}

// fillUserBubble shows a message the user sent: its text as text, and its image (W11), if any.
function fillUserBubble(b, e) {
  b.textContent = e.content;
  if (e.image) {
    const img = document.createElement("img");
    img.className = "uimg";
    img.alt = "Attached image";
    img.src = e.image;   // imageOK-validated: a PNG/JPEG data URI, never a URL that fetches
    b.appendChild(img);
  }
}

function metaText(e) {
  if (e.state === "interrupted" && e.job) return (e.meta ? e.meta + " · " : "") + "not finished here — " + (e.note || "the job may still be running on the server") + ".";   // W27
  if (e.state === "interrupted") return (e.meta ? e.meta + " · " : "") + "interrupted — the page was reloaded while this was generating";
  if (e.state === "stopped") return "stopped" + (e.meta ? " · " + e.meta : "");
  // W13: why a reply is incomplete, and what to do — kept with the reply, not in a status line
  if (e.state === "failed") return (e.meta ? e.meta + " · " : "") + "incomplete — " + (e.note || "the reply did not finish") + ". Regenerate to try again.";
  if (e.state === "cancelled") return (e.meta ? e.meta + " · " : "") + "cancelled by the server" + (e.note ? " (" + e.note + ")" : "") + ".";
  return (e.meta || "") + (e.note ? " · " + e.note : "");
}

function addMeta(content, text) {
  if (!text) return;
  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = text;
  content.parentElement.appendChild(meta);
}

// renderEntry draws one finished turn exactly as a live one is drawn: the user's text as text, the
// model's through Markdown.render. Restored content gets no more trust than fresh model output.
function renderEntry(e) {
  if (e.role === "user") {
    const b = bubble("you", "you amb-surface");
    fillUserBubble(b, e);
    addActions(b, e.content, e);
    return;
  }
  const out = bubble(e.model || "assistant", "bot amb-surface-convex amb-elevation-1");
  labelReply(out, e);   // W18
  out.classList.add("md");
  renderReply(out, e.content, false, e);
  addMeta(out, metaText(e));
  addActions(out, e.content ? copyOf(e.content) : "", e);
}

function showTranscript(list) {
  transcript.length = 0;
  transcript.push(...list);
  $("log").replaceChildren();
  transcript.forEach((e, i) => {
    const from = modelChangeBefore(i);   // W18
    if (from) modelDivider(from, e.model);
    renderEntry(e);
  });
  // Each bubble() call above already scrolled once, but it does so right after creating the
  // bubble's empty shell — before its own content is filled in (renderEntry fills content AFTER
  // bubble() returns). So the scroll position after the loop reflects everything up through the
  // SECOND-to-last bubble's content plus only the last bubble's empty header, short by exactly
  // the last message's own height. One more call here, once everything is actually in the DOM,
  // corrects it — found live by testing that reopening a conversation lands at its true bottom.
  scrollLogToEnd();
  showContext();
  showAttach();
  syncEmptyState();
}

function syncEmptyState() {
  const log = $("log");
  log.querySelector(".empty-state")?.remove();
  if (!modelsFetched || models.length !== 0 || $("model").value || ac) return;
  const card = document.createElement("div");
  card.className = "empty-state card ambient amb-surface amb-chamfer amb-elevation-1 amb-rounded";
  const title = document.createElement("p");
  title.className = "empty-title";
  title.textContent = "No model loaded yet.";
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = "Pull a model from HuggingFace or load one already in this server's cache on the Models tab.";
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "ambient amb-surface-convex amb-elevation-1 amb-rounded go empty-action";
  btn.textContent = "Get or load a model →";
  btn.onclick = () => { tab("models"); loadDisk(); $("repo").focus(); };
  card.append(title, note, btn);
  log.appendChild(card);
}

// addActions records a finished message's source and adds its action row: Copy (W2), and W7's Edit on
// the user's messages, Regenerate on the last reply, and Delete on both. entry is the message's
// transcript entry — the row acts on the conversation through it, never through the DOM.
const entries = new WeakMap();   // .msg element -> its transcript entry
function addActions(content, src, entry) {
  sources.set(content, src);
  const msg = content.parentElement;
  entries.set(msg, entry);
  const row = document.createElement("div");
  row.className = "actions";
  const button = (cls, label, aria) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.textContent = label;
    b.setAttribute("aria-label", aria);
    row.appendChild(b);
  };
  if (entry.role === "user") button("msg-edit", "Edit", "Edit message");
  else button("msg-regen", "Regenerate", "Regenerate reply");
  if (entry.role === "assistant" && entry.job && entry.state === "interrupted") button("msg-resume", "Resume", "Re-attach to this reply's job");   // W27
  if (src) button("msg-copy", "Copy", "Copy message");
  button("msg-delete", "Delete", "Delete this exchange");
  msg.appendChild(row);
  syncActions();
}

// syncActions keeps every row truthful: Regenerate only on the reply that is LAST in the conversation
// (regenerating an earlier one would silently discard everything after it — that is what Edit is
// for), and nothing that changes the conversation while a reply is generating or a message is being
// edited.
function syncActions() {
  const last = transcript[transcript.length - 1];
  const busy = !!ac || !!editing;
  for (const msg of document.querySelectorAll("#log .msg")) {
    const e = entries.get(msg);
    if (!e) continue;
    const regen = msg.querySelector(".msg-regen");
    if (regen) regen.hidden = e !== last;
    for (const b of msg.querySelectorAll(".msg-edit, .msg-regen, .msg-delete, .msg-resume")) b.disabled = busy;
  }
  // W9; W29: while a JOB-backed reply runs, the list stays usable — opening another conversation detaches it
  const jobRunning = !!ac && !!(generating && generating.job);
  const listBusy = (!!ac && !jobRunning) || !!editing;
  for (const b of $("chat-list").querySelectorAll("button")) {
    const onCurrent = b.closest("li")?.classList.contains("current") && !b.classList.contains("chat-open");
    b.disabled = listBusy || (jobRunning && onCurrent);   // no renaming/deleting the conversation being written
  }
  $("newchat").disabled = !!ac && !jobRunning;   // W29: New chat still cancels an open edit (W7), so editing does not disable it
  showExport();   // W14
}

// --- regenerate, edit, delete (W7) ------------------------------------------------
// History is addressable now: each action edits the transcript, re-renders the log from it, saves, and
// (for Regenerate and Edit) asks for a new reply to the conversation as it now stands.
let editing = null;   // {entry, msg} while a message is open for editing

function rerender() {
  showTranscript(transcript.slice());
  save();
}

function regenerate(entry) {
  if (ac || editing || entry !== transcript[transcript.length - 1] || entry.role !== "assistant") return;
  if (!samplingOK()) return;   // W10: before the reply is removed
  transcript.pop();
  rerender();
  generate();
}

// deleteExchange removes a user message together with its reply — deleting half an exchange would
// leave two user turns in a row, which some chat templates refuse. No undo exists, so it asks first.
function deleteExchange(entry) {
  if (ac || editing) return;
  const i = transcript.indexOf(entry);
  if (i < 0) return;
  const start = entry.role === "assistant" && transcript[i - 1]?.role === "user" ? i - 1 : i;
  const end = transcript[start].role === "user" && transcript[start + 1]?.role === "assistant" ? start + 2 : start + 1;
  if (!confirm(end - start > 1 ? "Delete this message and its reply?" : "Delete this message?")) return;
  transcript.splice(start, end - start);
  rerender();
}

function startEdit(entry, msg) {
  if (ac || editing) return;
  const box = msg.children[1];
  const ta = document.createElement("textarea");
  ta.className = "edit-box";
  ta.value = entry.content;
  ta.setAttribute("aria-label", "Edit message");
  const row = document.createElement("div");
  row.className = "edit-row";
  const saveBtn = document.createElement("button");
  saveBtn.type = "button"; saveBtn.className = "edit-save"; saveBtn.textContent = "Save & send";
  const cancel = document.createElement("button");
  cancel.type = "button"; cancel.className = "edit-cancel"; cancel.textContent = "Cancel";
  row.appendChild(cancel); row.appendChild(saveBtn);
  box.replaceChildren(ta, row);
  msg.querySelector(".actions").hidden = true;
  editing = {entry, msg};
  syncActions();
  $("send").disabled = true;
  ta.focus();
  ta.setSelectionRange(ta.value.length, ta.value.length);
  saveBtn.onclick = () => finishEdit(ta.value);
  cancel.onclick = () => finishEdit(null);
  ta.addEventListener("keydown", e => {
    if (isSubmit(e)) { e.preventDefault(); finishEdit(ta.value); }   // W17: the same setting as the message box
    if (e.key === "Escape" && !e.isComposing) { e.preventDefault(); finishEdit(null); }
  });
}

// finishEdit(null) cancels. Saving replaces the message, drops everything after it — asking first when
// that is more than the one reply the edit is about to replace — and generates a new reply.
function finishEdit(value) {
  if (!editing) return;
  const {entry} = editing;
  if (value === null) {
    editing = null;
    $("send").disabled = false;
    showTranscript(transcript.slice());
    return;
  }
  const text = value.trim();
  if (!text && !entry.image) return;   // an empty message is not a message (unless it carries an image, W11)
  const i = transcript.indexOf(entry);
  const later = transcript.length - i - 1;
  if (!samplingOK()) return;   // W10: before anything is dropped
  if (later > 1 && !confirm("Saving will remove the " + later + " messages after this one. Continue?")) return;
  editing = null;
  $("send").disabled = false;
  entry.content = text;
  transcript.length = i + 1;
  rerender();
  generate();
}

$("log").addEventListener("click", e => {
  const btn = e.target.closest("button.msg-regen, button.msg-edit, button.msg-delete, button.msg-resume");
  if (!btn || btn.disabled) return;
  const msg = btn.closest(".msg"), entry = entries.get(msg);
  if (!entry) return;
  if (btn.classList.contains("msg-resume")) resumeJob(entry);   // W27
  else if (btn.classList.contains("msg-regen")) regenerate(entry);
  else if (btn.classList.contains("msg-edit")) startEdit(entry, msg);
  else deleteExchange(entry);
});

// #log is a bounded, internally-scrolling panel (app.css) — scrollIntoView on a bubble inside it
// would walk every scrollable ancestor including the page itself, which is the "jumps around,
// loses the footer" behaviour found live: the whole window kept re-scrolling to chase a growing
// reply. Scrolling #log's own scrollTop instead touches nothing outside the panel.
//
// Forced INSTANT here (overriding app.css's scroll-behavior:smooth on #log), found live testing
// this fix: this function runs on every streamed token and on every message of a reopened
// conversation, both of which reassign the target many times a second — a smooth animation
// restarted that often never catches up to the true bottom, it visibly trails behind the growing
// reply and settles well short of it once the stream stops. CSS's smooth default stays on #log
// for anything that scrolls it once (a manual scroll, a future scrollIntoView) — it is only this
// keep-pace-with-new-content case that needs to be a snap, not a chase.
function scrollLogToEnd() {
  const log = $("log");
  const prevBehavior = log.style.scrollBehavior;
  log.style.scrollBehavior = "auto";
  log.scrollTop = log.scrollHeight;
  log.style.scrollBehavior = prevBehavior;
}

function isLogNearEnd(px = 48) {
  const log = $("log");
  return log.scrollHeight - log.scrollTop - log.clientHeight <= px;
}

function bubble(who, cls) {
  $("log").querySelector(".empty-state")?.remove();
  const d = document.createElement("div");
  d.className = "msg ambient amb-rounded " + cls;
  const h = document.createElement("div");
  h.className = "who"; h.textContent = who;
  const b = document.createElement("div");
  d.appendChild(h); d.appendChild(b);
  $("log").appendChild(d);
  scrollLogToEnd();
  // Content goes in via textContent (the user's own text, errors) or Markdown.render (model
  // output, W1) — never innerHTML. TestWebUI_noHTMLStringSinks enforces that for the whole page.
  return b;
}

// --- which model answered (W18) ------------------------------------------------------------------
// Every reply is labelled with the model that wrote it AND the compute path that model was on when it did
// (/v1/models' decode_path, recorded at send time — a model can be reloaded onto another backend later).
// The per-reply stats are where a comparison between models means something, and tok/s is meaningless
// without the path. Where consecutive replies came from different models, a divider says so. Both are
// derived from the transcript, so they follow Regenerate, Edit and Delete without being stored twice.
function labelReply(content, e) {
  const who = content.parentElement.querySelector(".who");
  who.textContent = e.model || "assistant";
  if (e.path) {
    const p = document.createElement("span");
    p.className = "who-path";
    p.textContent = e.path;
    who.appendChild(p);
  }
}

// modelChangeBefore returns the previous reply's model when the reply at index i came from a different
// one, else "" — the divider is drawn only where the model actually changed.
function modelChangeBefore(i) {
  const e = transcript[i];
  if (!e || e.role !== "assistant" || !e.model) return "";
  for (let j = i - 1; j >= 0; j--) {
    const p = transcript[j];
    if (p.role === "assistant") return p.model && p.model !== e.model ? p.model : "";
  }
  return "";
}

function modelDivider(from, to) {
  const d = document.createElement("div");
  d.className = "model-switch";
  d.setAttribute("role", "separator");
  d.textContent = "Model changed: " + from + " → " + to;
  $("log").appendChild(d);
  return d;
}

async function send() {
  const typed = $("prompt").value.trim();
  if ((!typed && !pendingImage && !pendingDocs.length) || ac || editing) return;
  if (!$("model").value) { $("chat-status").textContent = "no model loaded"; return; }
  if (!samplingOK()) return;   // W10: before the message is added, so a bad setting loses nothing
  if (pendingImage && !visionOK()) { showAttach(); $("chat-status").textContent = "The selected model can't see images."; return; }   // W11
  const text = fenceDocs(pendingDocs) + typed;   // W20: attachments first, fenced, then what was typed

  // What you type is recessed (amb-surface-concave, decision 3); the echo of
  // it in the log is a quieter flat surface — neither is the "product".
  const mine = bubble("you", "you amb-surface");
  const u = {role: "user", content: text};
  if (pendingImage) u.image = pendingImage.url;
  fillUserBubble(mine, u);
  transcript.push(u);
  addActions(mine, text, u);
  $("prompt").value = "";
  pendingImage = null;
  pendingDocs = [];
  showAttach();
  showDocs();
  await generate();
}

// generate asks for a reply to the conversation as it stands: after send(), and after W7's Regenerate
// and Edit, which change the transcript first.
// --- sending, and jobs that outlive the page (W27, W28, W29) -------------------------------------------
// A text reply is a server-side JOB (POST /v1/jobs), streamed through GET /v1/jobs/{id}/events. The job id is
// saved with the reply, so the reply no longer belongs to the tab. Reload mid-reply and the page re-attaches;
// the stream replays from the start (W27). Open another conversation, or close the tab, and the job keeps
// running — come back and the answer is there (W29). While a job waits for its turn, the reply shows its
// place in line (W28). Stop cancels the job itself (DELETE), not just this page's copy of the stream. A reply
// carrying an image still uses /v1/chat/completions — jobs take text only — so it stays tied to the tab.
const JOB_ID_OK = /^job_[0-9a-f]{8,64}$/;
let detaching = false;   // the in-flight stream is being let go on purpose (switching chats), not stopped

const ordinal = n => n + (n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th");

async function generate() {
  if (ac || editing) return;
  if (titleAC) titleAC.abort();   // W9: a title is never worth making someone wait for their reply
  const model = $("model").value;
  if (!model) { $("chat-status").textContent = "no model loaded"; return; }
  if (!samplingOK()) return;
  const {params: sampling} = readSampling();
  const messages = apiMessages();          // taken BEFORE the assistant entry exists
  save();
  const cur = models.find(m => m.id === model);
  const path = cur && typeof cur.decode_path === "string" && cur.decode_path.length <= 200 ? cur.decode_path : "";
  const prev = [...transcript].reverse().find(m => m.role === "assistant");
  const divider = prev && prev.model && prev.model !== model ? modelDivider(prev.model, model) : null;   // W18
  // What the engine produces sits proud (amb-surface-convex, decision 3).
  const out = bubble(model, "bot amb-surface-convex amb-elevation-1");
  out.classList.add("md");
  const entry = {role: "assistant", content: "", model, state: "generating"};
  if (sampling.response_format) entry.structured = true;   // generated under a response schema: shown as a JSON block, and restored that way
  if (path) entry.path = path;   // W18: the compute path this reply was generated on
  labelReply(out, entry);
  transcript.push(entry);
  const body = JSON.stringify({
    model, messages, stream: true,
    stream_options: {include_usage: true},   // W8: real token counts, for the meter and the stats
    ...sampling,                              // W10: temperature, max_tokens and whatever else is set
  });
  const asJob = !messages.some(m => Array.isArray(m.content));   // W27: jobs take text only (no image parts)
  await runReply(out, entry, divider, async signal => {
    if (!asJob) return fetch("/v1/chat/completions", {method: "POST", headers: headers(), signal, body});
    const r = await fetch("/v1/jobs", {method: "POST", headers: headers(), signal, body});
    if (!r.ok) return r;
    let id = "";
    try { id = (await r.json()).id; } catch { /* checked below */ }
    if (!JOB_ID_OK.test(id || "")) throw new StreamProblem("the server did not return a job id");
    entry.job = id;
    save();   // the id is what makes this reply outlive the tab — store it before anything else can go wrong
    syncActions();   // W29: now that it is a job, the list and New chat become usable (they detach, not stop)
    return fetch("/v1/jobs/" + id + "/events", {headers: headers(), signal});
  });
}

// runReply delivers a reply into its bubble: open(signal) returns the response to read (a chat stream, or a
// job's event stream), and everything after — Markdown, thinking, usage, errors, how it ended — is the same
// for every route. Used by a new reply and by re-attaching to a job (resumeJob).
async function runReply(out, entry, divider, open) {
  generating = entry;
  $("send").disabled = true; $("stop-btn").hidden = false;
  $("chat-status").textContent = "generating…";
  ac = new AbortController();
  const mine = ac;
  syncActions();
  const model = entry.model;
  const started = performance.now();
  let got = 0, acc = "", lastSave = 0, problem = null, finish = "";
  // Render model output as Markdown (W1). Throttled to one parse per animation frame: a fast token
  // stream would otherwise re-parse the whole answer once per token. The final render after the
  // stream (or after Stop) guarantees the last chunk is shown even if no frame ran after it.
  const logEl = $("log");
  let paintQueued = false;
  let live = true, thinkFrom = 0, userScrolledUp = false, maxScrollTop = logEl.scrollTop;
  const syncScrollIntent = () => {
    if (logEl.scrollTop < maxScrollTop - 2) {
      userScrolledUp = true;
    } else if (userScrolledUp && isLogNearEnd(24)) {
      userScrolledUp = false;
      maxScrollTop = logEl.scrollTop;
    } else if (!userScrolledUp && logEl.scrollTop > maxScrollTop) {
      maxScrollTop = logEl.scrollTop;
    }
  };
  logEl.addEventListener("scroll", syncScrollIntent, {passive: true});
  const paint = () => {
    paintQueued = false;
    syncScrollIntent();
    const follow = !userScrolledUp && isLogNearEnd();
    // W6: time the thinking from its first token to the first frame that sees it closed
    const p = splitThinking(acc, live);
    if (p && p.thinking && !thinkFrom) thinkFrom = performance.now();
    if (p && thinkFrom && !p.open && entry.thought === undefined) entry.thought = (performance.now() - thinkFrom) / 1000;
    renderReply(out, acc, live, entry);
    if (follow) {
      scrollLogToEnd();
      maxScrollTop = logEl.scrollTop;
    }
  };
  // W28: until the first token, a job that is waiting for its turn says where it stands.
  let polling = null;
  const pollQueue = async () => {
    if (got || !entry.job || mine.signal.aborted) return;
    try {
      const r = await fetch("/v1/jobs/" + entry.job, {headers: headers(), signal: mine.signal});
      const j = r.ok ? await r.json() : null;
      if (got || mine.signal.aborted) return;
      const q = j && j.queue;
      if (q && Number.isSafeInteger(q.position) && Number.isSafeInteger(q.waiting) && q.position > 0) {
        const n = document.createElement("p");
        n.className = "note queue-note";
        n.textContent = "Waiting for its turn: " + ordinal(q.position) + " in line (" + q.waiting + " waiting" + (q.running ? ", 1 running" : "") + ").";
        out.replaceChildren(n);
        $("chat-status").textContent = "waiting in line…";
      } else if (j && j.status === "running" && out.querySelector(".queue-note")) {
        out.replaceChildren();
        $("chat-status").textContent = "generating…";
      }
    } catch { /* a missed poll just leaves the last word up */ }
  };
  try {
    let r;
    try {
      r = await open(mine.signal);
    } catch (e) {
      if (e.name === "AbortError" || e instanceof StreamProblem) throw e;
      problem = problemFor(0, "");   // no HTTP answer at all
      throw e;
    }
    if (!r.ok) {
      problem = problemFor(r.status, await r.text(), {model, retryAfter: r.headers.get("Retry-After") || ""});   // W13 (and W8's wall)
      throw new Error(problem.title);
    }
    if (entry.job) { pollQueue(); polling = setInterval(pollQueue, 1000); }
    let thinkOpen = false;   // a reasoning_content run is open in acc (see below)
    for await (const ev of sse(r)) {
      if (ev.data === "[DONE]") break;
      let j; try { j = JSON.parse(ev.data); } catch { continue; }
      // W13: the server reports a failure DURING a stream as an error object, not an HTTP status
      if (j.error) throw new StreamProblem("the server reported an error: " + (typeof j.error === "object" && typeof j.error.message === "string" ? j.error.message : String(j.error)));
      const fr = j.choices && j.choices[0] && j.choices[0].finish_reason;
      if (typeof fr === "string" && fr) finish = fr;
      if (j.usage && Number.isSafeInteger(j.usage.prompt_tokens) && Number.isSafeInteger(j.usage.completion_tokens)) {
        entry.usage = {prompt_tokens: j.usage.prompt_tokens, completion_tokens: j.usage.completion_tokens};
      }
      const d = j.choices && j.choices[0] && j.choices[0].delta;
      // The server separates a model's reasoning into delta.reasoning_content (and keeps it out of content). Everything
      // below — the fold, the saved entry, Copy, what later turns send back — works on the <think>…</think> form, so the
      // two fields are stitched back into it here: one place, and the old tag parsing stays the only parser.
      if (d && d.reasoning_content) {
        if (!thinkOpen) { acc += THINK_OPEN + "\n"; thinkOpen = true; }
        acc += d.reasoning_content; got++;
        entry.content = acc;
        if (!paintQueued) { paintQueued = true; requestAnimationFrame(paint); }
      }
      if (d && d.content) {
        if (thinkOpen) { acc += "\n" + THINK_CLOSE + "\n\n"; thinkOpen = false; }
        acc += d.content; got++;
        entry.content = acc;
        if (!paintQueued) { paintQueued = true; requestAnimationFrame(paint); }
        // Save the partial answer about once a second, so a reload mid-stream keeps what arrived (W3).
        const now = performance.now();
        if (now - lastSave > 1000) { lastSave = now; save(); }
      }
    }
    live = false;
    paint();
    const s = (performance.now() - started) / 1000;
    // Per-response stats live WITH the response, not in a status line that
    // the next turn overwrites (decision 4).
    // W8: the server's completion_tokens when it reported usage. Counting chunks undercounts — a token held
    // back for a partial UTF-8 rune or stop string arrives merged into the next chunk.
    const toks = entry.usage ? entry.usage.completion_tokens : got;
    entry.meta = toks
      ? toks + " tok · " + (toks / s).toFixed(1) + " tok/s · " + s.toFixed(1) + "s"
      : "no output";
    delete entry.state;
    delete entry.note;
    // W13: how the reply ended, when that is something to act on
    if (finish === "length") entry.note = "stopped at the Max tokens limit — raise it to get more";
    if (finish === "cancelled") entry.state = "cancelled";
    renderReply(out, acc, false, entry);   // the entry is final now: "no answer" can be judged
    addMeta(out, metaText(entry));
    addActions(out, copyOf(acc), entry);
    showContext();
    if (currentChat.titled === "first") {
      const first = transcript.find(m => m.role === "user");
      if (first) queueMicrotask(() => autoTitle(currentChat.id, first.content, model));
    }
    $("chat-status").textContent = "";
  } catch (e) {
    if (e.name === "AbortError" && detaching) {
      // W29: let go on purpose — the job carries on without this page. detachReply already saved it.
    } else if (e.name === "AbortError") {
      live = false;
      entry.content = acc;
      entry.state = "stopped";
      paint();
      if (got) entry.meta = got + " tok";
      addMeta(out, metaText(entry));
      $("chat-status").textContent = "stopped";
      addActions(out, acc ? copyOf(acc) : "", entry);   // a stopped answer is still worth copying, and regenerating
    } else if (acc) {
      // W13: cut off part-way — by a server error or a dropped connection. What arrived is kept (it was
      // being saved as it streamed anyway), marked incomplete, and Regenerate is the retry.
      live = false;
      entry.content = acc;
      entry.state = "failed";
      entry.note = e instanceof StreamProblem ? e.message : "the connection to the server was lost";
      if (got) entry.meta = got + " tok";
      paint();
      addMeta(out, metaText(entry));
      addActions(out, copyOf(acc), entry);
      $("chat-status").textContent = "";
    } else {
      // A request that produced nothing is not a turn: drop it, and say what happened and what to do.
      transcript.splice(transcript.indexOf(entry), 1);
      if (divider) divider.remove();   // W18: no reply from the new model, so nothing changed
      const p = problem || (e instanceof StreamProblem ? {title: "The server hit an error.", detail: e.message, actions: ["retry"]} : problemFor(0, ""));
      showProblem(out, p, () => generate());
      $("chat-status").textContent = "";
    }
  } finally {
    clearInterval(polling);
    const wasDetach = detaching;
    detaching = false;
    generating = null;
    logEl.removeEventListener("scroll", syncScrollIntent);
    if (!wasDetach) { save(); if (!userScrolledUp) scrollLogToEnd(); }   // addMeta/addActions above grow out AFTER paint()'s last
                                                                         // scroll call — this corrects the shortfall they leave
                                                                         // when following the bottom, without hijacking a manual scroll up.
                                                                         // Skipped on detach: #log already shows a DIFFERENT
                                                                         // conversation's content by the time this runs (W29).
    ac = null; $("send").disabled = false; $("stop-btn").hidden = true;
    syncActions();
    renderChatList();   // W9: this conversation moves to the top, and the list is usable again
  }
}

// stopReply is the Stop button (and Esc, W17): for a job, cancel the job on the server as well — the stream
// ending here would otherwise leave it running to completion for nobody.
function stopReply() {
  if (!ac) return;
  if (generating && generating.job) fetch("/v1/jobs/" + generating.job, {method: "DELETE", headers: headers()}).catch(() => {});
  ac.abort();
}

// detachReply lets a job-backed reply go on without this page (W29) — used when the user opens another
// conversation mid-reply. What has arrived is saved first, while the conversation is still the current one;
// the reply stays "generating" with its job id, and re-attaches when the conversation is opened again.
function detachReply() {
  if (!ac || !generating || !generating.job) return false;
  save();
  detaching = true;
  ac.abort();
  return true;
}

// resumeJob re-attaches a saved reply to its job (W27), or fills it in from the job's final record (W29).
// Called on opening a conversation whose last reply was still generating, and by that reply's Resume button.
async function resumeJob(entry) {
  if (ac || editing || !entry || !JOB_ID_OK.test(entry.job || "") || transcript[transcript.length - 1] !== entry) return;
  const chatId = currentChat.id;
  let r;
  try { r = await fetch("/v1/jobs/" + entry.job, {headers: headers()}); }
  catch { return; }   // no server: the reply stays interrupted, with its Resume button
  if (currentChat.id !== chatId || ac || transcript[transcript.length - 1] !== entry) return;
  if (r.status === 404) {
    entry.state = "interrupted";
    entry.note = "the server no longer has this job (restarted without -job-dir, or it expired)";
    save(false); showTranscript(transcript.slice());
    return;
  }
  if (!r.ok) return;
  let j;
  try { j = await r.json(); } catch { return; }
  if (j.status === "pending" || j.status === "running") {
    // live: the event stream replays everything from the start, so the reply is rebuilt, not appended to
    entry.content = "";
    delete entry.meta; delete entry.note; delete entry.usage; delete entry.thought;
    entry.state = "generating";
    showTranscript(transcript.slice(0, -1));
    transcript.push(entry);
    const prev = [...transcript.slice(0, -1)].reverse().find(m => m.role === "assistant");
    const divider = prev && prev.model && prev.model !== entry.model ? modelDivider(prev.model, entry.model) : null;
    const out = bubble(entry.model || "assistant", "bot amb-surface-convex amb-elevation-1");
    out.classList.add("md");
    labelReply(out, entry);
    await runReply(out, entry, divider, signal => fetch("/v1/jobs/" + entry.job + "/events", {headers: headers(), signal}));
    return;
  }
  // finished while nobody was watching: take the job's own record
  const res = j.result && typeof j.result === "object" ? j.result : {};
  const rc = typeof res.reasoning_content === "string" ? res.reasoning_content : "";
  if (typeof res.content === "string") {
    entry.content = rc ? THINK_OPEN + "\n" + rc + "\n" + THINK_CLOSE + "\n\n" + res.content : res.content;
  } else if (rc) {
    entry.content = THINK_OPEN + "\n" + rc + "\n" + THINK_CLOSE + "\n\n";
  }
  const u = j.usage;
  if (u && Number.isSafeInteger(u.prompt_tokens) && Number.isSafeInteger(u.completion_tokens)) entry.usage = {prompt_tokens: u.prompt_tokens, completion_tokens: u.completion_tokens};
  delete entry.note;
  if (j.status === "done") {
    delete entry.state;
    const toks = entry.usage ? entry.usage.completion_tokens : 0;
    entry.meta = toks + " tok · finished while you were away";
    if (res.finish_reason === "length") entry.note = "stopped at the Max tokens limit — raise it to get more";
  } else if (j.status === "failed") {
    entry.state = "failed";
    entry.note = "the server reported an error: " + (typeof j.error === "string" ? j.error.slice(0, 300) : "unknown");
  } else if (j.status === "cancelled") {
    entry.state = "cancelled";
    if (typeof j.error === "string" && j.error) entry.note = j.error.slice(0, 300);
  } else {
    entry.state = "interrupted";
    entry.note = "the server lost this job when it restarted";
  }
  save(false);
  showTranscript(transcript.slice());
  if (currentChat.titled === "first" && entry.state === undefined) {
    const first = transcript.find(m => m.role === "user");
    if (first) autoTitle(currentChat.id, first.content, entry.model);
  }
}
$("send").onclick = send;

// --- the conversation list (W9) ------------------------------------------------------------
function openChat(id) {
  if (editing) return;
  if (ac && !detachReply()) return;   // W29: a job-backed reply keeps running; a streamed one still blocks
  const c = readChat(id);
  if (!c) { renderChatList(); return; }
  currentChat = {id: c.id, title: c.title, titled: c.titled, updated: c.updated, stored: true};
  rememberCurrent();
  showTranscript(c.messages);
  $("store-note").hidden = true;
  $("chat-status").textContent = "";
  // A reply that was streaming when the page went away is now "interrupted"; write that back, so the
  // state is recorded rather than re-derived on every load.
  if (c.hadGenerating) save(false);
  renderChatList();
  // W27/W29: a reply that was still being generated, by a job, re-attaches (or picks up its finished answer)
  const last = transcript[transcript.length - 1];
  if (last && last.role === "assistant" && last.job && last.state === "interrupted") resumeJob(last);
}

function startFresh() {
  currentChat = freshChat();
  rememberCurrent();
  showTranscript([]);
  $("store-note").hidden = true;
  $("chat-status").textContent = "";
  renderChatList();
}

// New chat starts another conversation; the one you were in stays in the list. Nothing is lost, so it
// does not ask (W3's New chat cleared the only conversation, and had to). On an empty new chat it
// does nothing but put you in the message box.
$("newchat").onclick = () => {
  if (ac && !detachReply()) return;   // W29: New chat lets a job-backed reply carry on in the background
  if (editing) finishEdit(null);
  if (!transcript.length && !currentChat.stored) { $("prompt").focus(); return; }
  startFresh();
};

function deleteChat(id) {
  if (ac || editing) return;
  if (!confirm("Delete this conversation? This cannot be undone.")) return;
  try { localStorage.removeItem(CHAT_PREFIX + id); } catch { /* blocked */ }
  if (id !== currentChat.id) { renderChatList(); return; }
  const next = listChats()[0];
  if (next) openChat(next.id); else startFresh();
}

// setTitle changes a conversation's title without moving it in the list. Returns false when the
// conversation no longer exists.
function setTitle(id, title, titled) {
  if (id === currentChat.id) {
    currentChat.title = title; currentChat.titled = titled;
    if (currentChat.stored) save(false);
    renderChatList();
    return true;
  }
  let d;
  try { d = JSON.parse(localStorage.getItem(CHAT_PREFIX + id)); } catch { return false; }
  if (!d || d.v !== 2 || d.id !== id) return false;
  d.title = title; d.titled = titled;
  try { localStorage.setItem(CHAT_PREFIX + id, JSON.stringify(d)); } catch { storeFailed(); return false; }
  renderChatList();
  return true;
}

let renaming = null;   // id of the conversation whose title is being edited in the list
function startRename(id, item) {
  if (ac || editing || renaming) return;
  const c = id === currentChat.id ? currentChat : readChat(id, false);
  if (!c) return;
  renaming = id;
  const input = document.createElement("input");
  input.type = "text"; input.className = "chat-rename-box"; input.maxLength = 200;
  input.value = c.title; input.setAttribute("aria-label", "Conversation title");
  item.replaceChildren(input);
  input.focus(); input.select();
  let done = false;
  const finish = keep => {
    if (done) return;
    done = true; renaming = null;
    const t = input.value.replace(/\s+/g, " ").trim();
    if (keep && t) setTitle(id, t, "user"); else renderChatList();
  };
  input.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); finish(true); }   // W17: not while an IME composes
    if (e.key === "Escape" && !e.isComposing) { e.preventDefault(); finish(false); }
  });
  input.addEventListener("blur", () => finish(true));
}

function renderChatList() {
  if (renaming) return;   // do not pull the box out from under someone typing a title
  const ul = $("chat-list");
  const chats = listChats();
  if (!currentChat.stored) chats.unshift({id: currentChat.id, title: "", pending: true});
  const busy = !!ac || !!editing;
  const items = chats.map(c => {
    const li = document.createElement("li");
    li.className = "chat-item" + (c.id === currentChat.id ? " current" : "");
    li.dataset.id = c.id;
    const open = document.createElement("button");
    open.type = "button"; open.className = "chat-open"; open.disabled = busy;
    open.textContent = c.pending ? "New chat" : (c.title || "Untitled");
    let badge = null, cancelBtn = null;
    if (c.running && c.id !== currentChat.id) {   // W29: a reply is still being written for this conversation
      badge = document.createElement("span");
      badge.className = "chat-running";
      badge.textContent = "reply in progress";
      if (c.job) {   // W31: cancel it by id, from here — without switching to it first
        cancelBtn = document.createElement("button");
        cancelBtn.type = "button"; cancelBtn.className = "chat-cancel-job"; cancelBtn.textContent = "Cancel";
        cancelBtn.disabled = busy;
        cancelBtn.setAttribute("aria-label", "Cancel this reply");
      }
    }
    if (c.id === currentChat.id) open.setAttribute("aria-current", "true");
    li.appendChild(open);
    if (badge) li.appendChild(badge);
    if (cancelBtn) li.appendChild(cancelBtn);
    if (!c.pending) {
      for (const [cls, label, aria] of [["chat-rename", "Rename", "Rename conversation"], ["chat-delete", "Delete", "Delete conversation"]]) {
        const b = document.createElement("button");
        b.type = "button"; b.className = cls; b.textContent = label; b.disabled = busy;
        b.setAttribute("aria-label", aria);
        li.appendChild(b);
      }
    }
    return li;
  });
  ul.replaceChildren(...items);
  showExport();   // W14
}

$("chat-list").addEventListener("click", e => {
  const btn = e.target.closest("button");
  const li = btn && btn.closest("li.chat-item");
  if (!btn || !li || btn.disabled) return;
  const id = li.dataset.id;
  if (btn.classList.contains("chat-open")) { if (id !== currentChat.id) openChat(id); }
  else if (btn.classList.contains("chat-rename")) startRename(id, li);
  else if (btn.classList.contains("chat-delete")) deleteChat(id);
  else if (btn.classList.contains("chat-cancel-job")) cancelBackgroundJob(id, btn);
});

// cancelBackgroundJob (W31) — DELETE /v1/jobs/{id} for a reply running in a DIFFERENT conversation,
// without switching to it first. W5's rule: only ever acts on a job id THIS storage key already
// held (read back from the very key being cancelled, never a caller-supplied one) — the page acting
// on what its own flows created, same as Stop (W27) does for the conversation you're actually in.
async function cancelBackgroundJob(id, btn) {
  btn.disabled = true;
  let d;
  try { d = JSON.parse(localStorage.getItem(CHAT_PREFIX + id)); } catch { renderChatList(); return; }
  const job = d && d.v === 2 && d.id === id && typeof d.job === "string" ? d.job : "";
  if (!JOB_ID_OK.test(job)) { renderChatList(); return; }   // stale badge from a hostile/unreadable value; just stop offering it
  try { await fetch("/v1/jobs/" + job, {method: "DELETE", headers: headers()}); } catch { /* the next time it's opened, resumeJob reconciles it either way */ }
  try { d = JSON.parse(localStorage.getItem(CHAT_PREFIX + id)); } catch { return; }
  if (!d || d.v !== 2 || d.id !== id || !Array.isArray(d.messages)) return;
  const last = d.messages[d.messages.length - 1];
  if (last && last.role === "assistant" && last.job === job) { last.state = "cancelled"; delete last.note; }
  d.running = false; delete d.job;
  try { localStorage.setItem(CHAT_PREFIX + id, JSON.stringify(d)); } catch { /* the badge is now just stale, not wrong */ }
  renderChatList();
}

// --- export (W14) -----------------------------------------------------------------------------
// The open conversation, to a file: Markdown to read, JSON to keep or process. No share link — that would
// be a server-side copy, and an anti-goal. Both are built from the transcript, the same source the
// screen and storage use. The system prompt is a page SETTING, not recorded with messages (W4), so it is
// exported labelled as what was set when the file was made.
const EXPORT_FORMAT = "goinfer.chat";

// exportName turns a title into a safe file name: letters, digits and dashes, never a path.
function exportName(title, ext, when = new Date()) {
  const slug = (title || "").normalize("NFKD").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60).replace(/-+$/, "");
  const day = when.toISOString().slice(0, 10);
  return (slug || "conversation") + "-" + day + "." + ext;
}

function chatMarkdown(when = new Date()) {
  const lines = ["# " + (currentChat.title || "Conversation"), ""];
  lines.push("*Exported from goinfer on " + when.toISOString().slice(0, 16).replace("T", " ") + " UTC · " + transcript.length + " message" + (transcript.length === 1 ? "" : "s") + "*", "");
  const sys = systemText();
  if (sys) lines.push("> **System prompt at export time** (a setting of the page, not recorded per message):", ">", ...sys.split("\n").map(l => "> " + l), "");
  for (const e of transcript) {
    if (e.role === "user") {
      lines.push("## You", "");
      if (e.content) lines.push(e.content, "");
      if (e.image) lines.push("![attached image](" + e.image + ")", "");
      continue;
    }
    lines.push("## " + (e.model || "Assistant") + (e.path ? " · " + e.path : ""), "");   // W18
    const p = splitThinking(e.content, false);
    if (p && p.thinking) lines.push("<details><summary>Thinking</summary>", "", p.thinking.trim(), "", "</details>", "");
    const answer = p ? p.answer : e.content;
    if (answer) lines.push(answer, "");
    const meta = metaText(e);
    if (meta) lines.push("*" + meta + "*", "");
  }
  return lines.join("\n");
}

function chatJSON(when = new Date()) {
  return JSON.stringify({
    format: EXPORT_FORMAT, version: 1, exported_at: when.toISOString(),
    title: currentChat.title || "", system_prompt_at_export: systemText() || null,
    messages: transcript,
  }, null, 2) + "\n";
}

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], {type}));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.rel = "noopener";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function showExport() {
  const empty = !transcript.length;
  $("export-md").disabled = empty || !!ac;
  $("export-json").disabled = empty || !!ac;
}
$("export-md").onclick = () => { if (transcript.length && !ac) download(exportName(currentChat.title, "md"), chatMarkdown(), "text/markdown;charset=utf-8"); };
$("export-json").onclick = () => { if (transcript.length && !ac) download(exportName(currentChat.title, "json"), chatJSON(), "application/json"); };

// --- generated titles (W9) --------------------------------------------------------------------
// After a conversation's first reply, the model is asked once, in the background, for a short title.
// Until then — and for good, if the model gives nothing usable (a reasoning model can spend its whole
// budget thinking) — the title is the first message. The request is cancelled the moment a reply is
// asked for, so it never holds the model while you are waiting; a rename always wins over it.
const TITLE_PROMPT = "Write a short title, at most six words, for a conversation that begins with the message below. " +
  "Reply with the title only — no quotes, no punctuation at the end.\n\n";
let titleAC = null;

// cleanTitle turns a model's reply into a title, or "" when it is not one.
function cleanTitle(text) {
  const line = (answerOf(text || "").split("\n").map(l => l.trim()).find(Boolean) || "");
  if (/<\||<\/?think/.test(line)) return "";
  // strip wrapping markup and a final period until nothing changes: "**Title**." has the period outside
  let t = line.replace(/^(title\s*:\s*)/i, ""), prev;
  do { prev = t; t = t.replace(/^[#>*_`"'“”‘’\s]+|[*_`"'“”‘’\s.。]+$/g, ""); } while (t !== prev);
  t = t.replace(/\s+/g, " ").trim();
  if (t.length > 60) t = t.slice(0, 59) + "…";
  return t;
}

async function autoTitle(id, first, model) {
  const mine = new AbortController();
  titleAC = mine;
  let settled = false;
  const cur = models.find(m => m.id === model);
  const target = (cur && typeof cur.fast_model === "string" && cur.fast_model) ? cur.fast_model : model;
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST", headers: headers({"X-Goinfer-KV-Read-Only": "1"}), signal: mine.signal,
      body: JSON.stringify({model: target, stream: false, temperature: 0, max_tokens: 24,
        chat_template_kwargs: {enable_thinking: false},
        messages: [{role: "user", content: TITLE_PROMPT + first.slice(0, 1000)}]}),
    });
    const j = r.ok ? await r.json() : null;
    const t = cleanTitle(j?.choices?.[0]?.message?.content);
    settled = true;
    const c = id === currentChat.id ? currentChat : readChat(id, false);
    if (!c || c.titled !== "first") return;   // deleted, or renamed while we waited
    setTitle(id, t || c.title, t ? "model" : "tried");
  } catch {
    // cancelled by a new reply (it will be asked again after that one), or the request failed
    if (!mine.signal.aborted && !settled) {
      const c = id === currentChat.id ? currentChat : readChat(id, false);
      if (c && c.titled === "first") setTitle(id, c.title, "tried");
    }
  } finally {
    if (titleAC === mine) titleAC = null;
  }
}

// A reload mid-stream: save what has arrived. pagehide fires where beforeunload is unreliable (mobile).
addEventListener("pagehide", () => { if (generating) save(); });

// Another tab changed a conversation or the system prompt. The list always follows. The conversation
// on screen follows too — unless this tab is mid-reply (its own save wins then) or editing a message;
// for the system prompt, unless the user is typing in that box right now.
addEventListener("storage", e => {
  if ((e.key === SYSTEM_STORE || e.key === null) && document.activeElement !== $("system")) loadSystem();
  // W10: likewise, unless the user is in one of the sampling fields right now
  if ((e.key === SAMPLING_STORE || e.key === null) && !SAMPLING.some(f => document.activeElement === $(f.id))) loadSampling();
  if (e.key === null || (e.key && e.key.startsWith(CHAT_PREFIX))) {
    renderChatList();
    if ((e.key === null || e.key === CHAT_PREFIX + currentChat.id) && !ac && !editing) {
      const c = readChat(currentChat.id);
      if (c) {
        Object.assign(currentChat, {title: c.title, titled: c.titled, updated: c.updated, stored: true});
        showTranscript(c.messages);
      }
    }
  }
});

$("system").addEventListener("input", () => { showSystemState(); saveSystem(); });
for (const f of SAMPLING) $(f.id).addEventListener("input", () => { showSamplingState(); saveSampling(); });
$("sampling-reset").onclick = () => {
  for (const f of SAMPLING) $(f.id).value = f.def;
  showSamplingState(); saveSampling();
  $("chat-status").textContent = "";
};

loadSystem();
loadSampling();

// Open a conversation: the one migrated from W3's single store (once), else the one this tab had open,
// else the most recently updated, else a new one.
(() => {
  const migrated = migrateLegacy();
  let id = migrated;
  if (!id) { try { id = sessionStorage.getItem(CURRENT_CHAT); } catch { /* blocked */ } }
  if (!(id && readChat(id, false))) id = listChats()[0]?.id;
  if (id) openChat(id); else startFresh();
})();
$("stop-btn").onclick = stopReply;
// --- keyboard (W17) --------------------------------------------------------------------------
// Ctrl/Cmd+Enter always sends. "Enter sends" is a SETTING, not a swap: off (the default, and what long
// prompts want) Enter is a new line; on, Enter sends and Shift+Enter is the new line. It applies to the edit
// box too, so one habit works in both. An input method mid-composition (Japanese, Chinese, Korean — where
// Enter CONFIRMS the characters) never sends. ↑ in an empty message box edits your last message (W7), and
// Esc stops a reply that is generating.
const KEYS_STORE = "goinfer.keys.v1";
const enterSends = () => $("enter-sends").checked;
function showKeys() {
  $("prompt").placeholder = enterSends() ? "Ask something…  (Enter to send, Shift+Enter for a new line)" : "Ask something…  (Ctrl/Cmd+Enter to send)";
}
function loadKeys() {
  let on = false;
  try { on = localStorage.getItem(KEYS_STORE) === "enter"; } catch { /* blocked */ }
  $("enter-sends").checked = on;
  showKeys();
}
$("enter-sends").addEventListener("change", () => {
  try { if (enterSends()) localStorage.setItem(KEYS_STORE, "enter"); else localStorage.removeItem(KEYS_STORE); } catch { /* still applies here */ }
  showKeys();
});
addEventListener("storage", e => { if (e.key === KEYS_STORE || e.key === null) loadKeys(); });
loadKeys();

// isSubmit says whether a keydown in a multi-line box means "send/save" under the current setting.
function isSubmit(e) {
  if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return false;
  if (e.ctrlKey || e.metaKey) return true;
  return enterSends() && !e.shiftKey && !e.altKey;
}

$("prompt").addEventListener("keydown", e => {
  if (isSubmit(e)) { e.preventDefault(); send(); return; }
  if (e.key === "ArrowUp" && !e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && $("prompt").value === "" && !ac && !editing) {
    const lastUser = [...transcript].reverse().find(m => m.role === "user");
    const msg = lastUser && [...document.querySelectorAll("#log .msg.you")].find(m => entries.get(m) === lastUser);
    if (msg) { e.preventDefault(); startEdit(lastUser, msg); }
  }
});
// Esc anywhere stops generation — unless something closer already used it (an edit or rename box cancels).
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !e.defaultPrevented && ac) { e.preventDefault(); stopReply(); }
});

// Minimal SSE reader over fetch. The server sends "event:"/"data:" frames separated by a
// blank line; we only need the last data line per frame.
async function* sse(resp) {
  const rd = resp.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const {value, done} = await rd.read();
    if (done) break;
    buf += dec.decode(value, {stream: true});
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, i); buf = buf.slice(i + 2);
      let ev = "message", data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) yield {event: ev, data};
    }
  }
}

// --- repo search-as-you-type (HF search, narrowed by the kind selector beside the box: GGUF
// files, or safetensors checkpoints — /web/models/search's "kind" field, pull.go's searchKinds) ----
const SEARCH_MIN_CHARS = 4;
const SEARCH_DEBOUNCE_MS = 300;
let searchTimer = null;
let searchAC = null;
let searchSeq = 0;   // a second guard against a stale response winning a race the abort should
                      // already prevent — belt and suspenders, not redundant: the abort signal and
                      // the fetch's own resolution are two independent async events, and nothing
                      // guarantees which one the event loop delivers first.
let suggestIdx = -1;

function hideSuggestions() {
  suggestIdx = -1;
  $("repo").removeAttribute("aria-activedescendant");
  $("repo-suggest").replaceChildren();
  $("repo-suggest").hidden = true;
  $("repo").setAttribute("aria-expanded", "false");
  $("repo-suggest-note").hidden = true;
  $("repo-suggest-note").textContent = "";
}

function suggestOptions() {
  return [...$("repo-suggest").querySelectorAll('button[role="option"]')];
}

function setActiveSuggestion(idx) {
  const opts = suggestOptions();
  if (!opts.length) {
    suggestIdx = -1;
    $("repo").removeAttribute("aria-activedescendant");
    return;
  }
  suggestIdx = ((idx % opts.length) + opts.length) % opts.length;
  opts.forEach((btn, i) => {
    const active = i === suggestIdx;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
    if (active) {
      $("repo").setAttribute("aria-activedescendant", btn.id);
      btn.scrollIntoView({block: "nearest"});
    }
  });
}

function renderSuggestions(repos) {
  const ul = $("repo-suggest");
  suggestIdx = -1;
  $("repo").removeAttribute("aria-activedescendant");
  ul.replaceChildren();
  if (!repos.length) {
    ul.hidden = true;
    $("repo").setAttribute("aria-expanded", "false");
    $("repo-suggest-note").hidden = false;
    $("repo-suggest-note").textContent = "No matching " + ($("repo-kind").value === "safetensors" ? "safetensors" : "GGUF") + " repos on HuggingFace.";
    return;
  }
  $("repo-suggest-note").hidden = true;
  repos.forEach((r, idx) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.id = "repo-opt-" + idx;
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", "false");
    const id = document.createElement("span"); id.className = "repo-id"; id.textContent = r.repo;
    const dl = document.createElement("span"); dl.className = "repo-downloads";
    if (r.downloads) dl.textContent = r.downloads.toLocaleString() + " ↓";
    btn.appendChild(id); btn.appendChild(dl);
    // Selecting a suggestion both fills the box AND lists it — the point of offering one is
    // fewer clicks than typing the whole name out, not just a spelling aid.
    btn.onclick = () => { $("repo").value = r.repo; hideSuggestions(); $("list").click(); };
    li.appendChild(btn);
    ul.appendChild(li);
  });
  ul.hidden = false;
  $("repo").setAttribute("aria-expanded", "true");
}

async function searchRepos(query) {
  if (searchAC) searchAC.abort();
  const ac = new AbortController();
  searchAC = ac;
  const mySeq = ++searchSeq;
  try {
    const r = await fetch("/web/models/search", {method: "POST", headers: headers(), body: JSON.stringify({query, kind: $("repo-kind").value}), signal: ac.signal});
    if (mySeq !== searchSeq) return;   // superseded while this was in flight
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || ("HTTP " + r.status));
    if (mySeq !== searchSeq) return;
    renderSuggestions(j.repos || []);
  } catch (e) {
    if (e.name === "AbortError" || mySeq !== searchSeq) return;   // superseded, not a real failure
    // A failed search is not a reason to block typing a repo name by hand — say so, quietly,
    // rather than leaving the box looking broken or silently doing nothing.
    $("repo-suggest").replaceChildren();
    $("repo-suggest").hidden = true;
    $("repo").setAttribute("aria-expanded", "false");
    $("repo-suggest-note").hidden = false;
    $("repo-suggest-note").textContent = "Couldn't search HuggingFace: " + (e.message || e);
  }
}

$("repo").addEventListener("input", () => {
  clearTimeout(searchTimer);
  const q = $("repo").value.trim();
  if (q.length < SEARCH_MIN_CHARS) {
    if (searchAC) searchAC.abort();
    hideSuggestions();
    return;
  }
  searchTimer = setTimeout(() => searchRepos(q), SEARCH_DEBOUNCE_MS);
});
$("repo").addEventListener("keydown", e => {
  if (e.isComposing || e.keyCode === 229) return;
  if (e.key === "Escape") { hideSuggestions(); return; }
  if (e.key === "ArrowDown" && !$("repo-suggest").hidden) {
    e.preventDefault();
    setActiveSuggestion(suggestIdx + 1);
    return;
  }
  if (e.key === "ArrowUp" && !$("repo-suggest").hidden) {
    e.preventDefault();
    const opts = suggestOptions();
    setActiveSuggestion(suggestIdx <= 0 ? opts.length - 1 : suggestIdx - 1);
    return;
  }
  if (e.key === "Enter") {
    e.preventDefault();
    clearTimeout(searchTimer);
    if (searchAC) searchAC.abort();
    const opts = suggestOptions();
    if (!$("repo-suggest").hidden && suggestIdx >= 0 && opts[suggestIdx]) {
      opts[suggestIdx].click();
    } else {
      hideSuggestions();
      $("list").click();
    }
  }
});
$("repo-suggest").addEventListener("mousedown", e => {
  if (e.target.closest("button")) e.preventDefault();
});
$("repo-suggest").addEventListener("keydown", e => {
  if (e.key === "Escape") { e.preventDefault(); hideSuggestions(); $("repo").focus(); return; }
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const opts = suggestOptions();
  if (!opts.length) return;
  e.preventDefault();
  const cur = opts.indexOf(document.activeElement);
  const next = e.key === "ArrowDown" ? (cur + 1) % opts.length : (cur <= 0 ? opts.length - 1 : cur - 1);
  setActiveSuggestion(next);
  opts[next].focus();
});
// A new kind re-runs the search for what is already typed, rather than leaving the other kind's suggestions up.
$("repo-kind").addEventListener("change", () => $("repo").dispatchEvent(new Event("input")));
const inRepoCombo = el => !!(el && (el === $("repo") || $("repo-suggest").contains(el)));
const onRepoFocusOut = e => {
  if (inRepoCombo(e.relatedTarget)) return;
  queueMicrotask(() => { if (!inRepoCombo(document.activeElement)) hideSuggestions(); });
};
$("repo").addEventListener("focusout", onRepoFocusOut);
$("repo-suggest").addEventListener("focusout", onRepoFocusOut);
$("repo-chips")?.addEventListener("click", e => {
  const chip = e.target.closest("button.repo-chip");
  if (!chip || $("list").disabled) return;
  if (chip.dataset.kind) $("repo-kind").value = chip.dataset.kind;
  $("repo").value = chip.dataset.repo || "";
  hideSuggestions();
  $("list").click();
});

// --- pull -------------------------------------------------------------------
$("list").onclick = async () => {
  const repo = $("repo").value.trim();
  if (!repo) return;
  hideSuggestions();
  $("list").disabled = true;
  $("files-card").hidden = false;
  $("files").textContent = "listing…";
  try {
    const checkpoint = $("repo-kind").value === "safetensors";
    const r = await fetch("/web/models/list", {method: "POST", headers: headers(), body: JSON.stringify({repo, checkpoint})});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || ("HTTP " + r.status));
    renderFiles(repo, j.files || [], j.fit_backend, j.free_human, {plan: j.checkpoint, error: j.checkpoint_error, asked: checkpoint});
  } catch (e) {
    $("files").textContent = "";
    const p = document.createElement("p"); p.className = "err"; p.textContent = String(e.message || e);
    $("files").appendChild(p);
  } finally { $("list").disabled = false; }
};

// The "coarse tag" recommendation: a rough per-file fits/
// tight/won't-fit read from the file's own size against free memory on this server's ACTIVE
// backend (internal/serveapp/webui.go's fitEstimate) — no header parsing, no model load, and
// deliberately not exact (the note below says so): it assumes the file is already at roughly the
// quant this server loads at, which is not guaranteed (-quant re-quantizes at load time
// regardless of the file's own native format).
const FIT_LABEL = {fits: "Fits", tight: "Tight", wont_fit: "Won't fit"};
const FIT_CLASS = {fits: "ok", tight: "warn", wont_fit: "err"};

function renderFiles(repo, files, fitBackend, freeHuman, ckpt) {
  const host = $("files"); host.textContent = "";
  if (!files.length) {
    // The server plans the repo's safetensors checkpoint whenever it lists no GGUF (task-checkpoint-fetch P6): offer
    // it, or say why it can't be pulled — a plan declines an unsupported family before any weight byte moves.
    if (ckpt && ckpt.plan) { renderCheckpoint(host, repo, ckpt.plan); return; }
    const p = document.createElement("p");
    if (ckpt && ckpt.error) {
      p.className = "err";
      p.textContent = (ckpt.asked ? "" : "No .gguf files in this repo. ") + "Its safetensors checkpoint can't be pulled: " + ckpt.error;
    } else {
      p.textContent = "no .gguf files in this repo";
    }
    host.appendChild(p);
    return;
  }
  // fitBackend is only sent when the server could actually read free memory for its own active
  // backend (internal/serveapp/webui.go's freeBytesForActiveBackend) — e.g. webgpu has no live
  // probe. Absent it, the table renders exactly as before: no Fit column, nothing guessed.
  const showFit = !!fitBackend;
  if (showFit) {
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = "Fit is a rough estimate from each file's own size against " + freeHuman +
      " free on this server's " + fitBackend + " backend — not exact: it assumes the file is " +
      "already close to the quant this server loads at, and doesn't count context/KV on top.";
    host.appendChild(note);
  }
  const t = document.createElement("table");
  const head = document.createElement("tr");
  const cols = showFit ? ["File", "Size", "Fit", ""] : ["File", "Size", ""];
  for (const h of cols) { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); }
  t.appendChild(head);
  for (const f of files) {
    const tr = document.createElement("tr");
    // A split quant is one row (its first shard, the set's size); Pull fetches every shard.
    const a = document.createElement("td"); a.className = "f"; a.textContent = f.path + (f.shards ? " (split, " + f.shards + " shards)" : "");
    const b = document.createElement("td"); b.className = "n"; b.textContent = f.human;
    tr.appendChild(a); tr.appendChild(b);
    if (showFit) {
      const fitTd = document.createElement("td"); fitTd.className = "n";
      if (f.fit && FIT_LABEL[f.fit]) {
        const tag = document.createElement("span");
        tag.className = "fit-tag " + FIT_CLASS[f.fit];
        tag.textContent = FIT_LABEL[f.fit];
        fitTd.appendChild(tag);
      } else {
        fitTd.textContent = "—";
      }
      tr.appendChild(fitTd);
    }
    const c = document.createElement("td"); c.className = "n";
    const btn = document.createElement("button"); btn.className = "ambient amb-surface-convex amb-elevation-1 amb-rounded go"; btn.textContent = "Pull";
    btn.onclick = () => pull(repo, f.path);
    c.appendChild(btn);
    tr.appendChild(c);
    t.appendChild(tr);
  }
  host.appendChild(t);
}

// renderCheckpoint offers a repo's whole safetensors checkpoint: the plan's own size line (with its full-precision
// warning), the family that will load it, and one Pull for the set. No fit tag, deliberately: the plan's bytes are the
// full-precision original, which goinfer quantizes at load, so a size-against-free-memory read would say "won't fit"
// for models that fit. The load's own fit guard is the answer there.
function renderCheckpoint(host, repo, c) {
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = "No GGUF here; its safetensors checkpoint: " + c.note + ". Loads as " + c.family +
    " (model_type " + c.model_type + ").";
  host.appendChild(note);
  const t = document.createElement("table");
  const head = document.createElement("tr");
  for (const h of ["Checkpoint", "Size", ""]) { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); }
  t.appendChild(head);
  const tr = document.createElement("tr");
  const a = document.createElement("td"); a.className = "f"; a.textContent = c.files + " files";
  const b = document.createElement("td"); b.className = "n"; b.textContent = c.human;
  const td = document.createElement("td"); td.className = "n";
  const btn = document.createElement("button"); btn.className = "ambient amb-surface-convex amb-elevation-1 amb-rounded go"; btn.textContent = "Pull";
  btn.onclick = () => pull(repo, null);
  td.appendChild(btn);
  tr.appendChild(a); tr.appendChild(b); tr.appendChild(td);
  t.appendChild(tr);
  host.appendChild(t);
}

// pull fetches one GGUF file, or with file null the repo's whole safetensors checkpoint. Both stream the same events;
// a checkpoint's progress also names the file in flight, and its done reports how many files carried a sha256.
async function pull(repo, file) {
  $("pull-card").hidden = false;
  $("pull-what").textContent = repo + " · " + (file || "safetensors checkpoint");
  $("bar").style.width = "0%";
  const st = $("pull-status"); st.className = "note"; st.textContent = "starting…";
  document.querySelectorAll("#files button").forEach(b => b.disabled = true);
  try {
    const body = file ? {repo, file} : {repo, checkpoint: true};
    const r = await fetch("/web/models/pull", {method: "POST", headers: headers(), body: JSON.stringify(body)});
    if (!r.ok) {
      let m = "HTTP " + r.status;
      try { const j = await r.json(); if (j.error && j.error.message) m = j.error.message; } catch {}
      throw new Error(m);
    }
    for await (const ev of sse(r)) {
      const j = JSON.parse(ev.data);
      if (ev.event === "start") {
        if (j.checkpoint) st.textContent = j.human + " · " + j.checkpoint.files + " files";
        else if (j.shards) st.textContent = j.human + " · " + j.shards + " shards";
        else st.textContent = j.human + (j.sha256 ? " · sha256 " + j.sha256.slice(0, 16) + "…" : " · no sha256 published");
      } else if (ev.event === "progress") {
        if (j.total > 0) $("bar").style.width = (100 * j.done / j.total).toFixed(1) + "%";
        st.textContent = j.human + " · " + j.rate + (j.eta ? " · eta " + j.eta : "") + (j.file ? " · " + j.file : "");
      } else if (ev.event === "done") {
        $("bar").style.width = "100%";
        st.className = "note ok";
        st.textContent = "";
        // A checkpoint's weights carry HF's sha256; its small config and tokenizer files have none and are checked by
        // size. Say so, rather than calling the whole set verified.
        const verified = j.checkpoint
          ? "sha256 verified for " + j.sha256_files + " of " + j.files + " files (the rest are small files HF publishes no sha256 for; checked by size)"
          : (j.verified ? "sha256 verified" : "no sha256 published — NOT verified");
        st.appendChild(document.createTextNode(verified + " · " + j.elapsed + " · "));
        const code = document.createElement("code"); code.textContent = j.path;
        st.appendChild(code);
        // The file is on disk, but the server has not loaded it. Say so rather than letting the
        // green tick imply the model is live — and offer the load right here (W5).
        offerLoad(st, j.path);
        loadModels();
      } else if (ev.event === "error") {
        throw new Error(j.message);
      }
    }
  } catch (e) {
    st.className = "note err"; st.textContent = String(e.message || e);
  } finally {
    document.querySelectorAll("#files button").forEach(b => b.disabled = false);
  }
}

// --- load (W5) --------------------------------------------------------------
// The pull flow used to end on "restart the server with --model <path>". Now it ends on a button that
// asks the server to load the file it just downloaded. The server confines that route to regular .gguf
// files and complete pulled checkpoints inside its own pull cache, so the page can load what it pulled and nothing else.
function offerLoad(host, path) {
  const row = document.createElement("div");
  row.className = "load-row";
  const msg = document.createElement("span");
  msg.className = "note"; msg.id = "load-status";
  msg.textContent = "Downloaded, not loaded yet.";
  const btn = document.createElement("button");
  btn.type = "button"; btn.id = "load-now";
  btn.className = "ambient amb-surface-convex amb-elevation-1 amb-rounded go";
  btn.textContent = "Load it now";
  btn.onclick = () => loadPulled(path, btn, msg);
  row.appendChild(btn); row.appendChild(msg);
  host.appendChild(row);
}

// servedName is the name the server gives a loaded model (webServedName): a file's base name without ".gguf" (and a
// split set's "-00001-of-NNNNN"), or a checkpoint directory's own name, which is the repo's.
const servedName = path => path.split(/[\\/]/).pop().replace(/-00001-of-\d{5}\.gguf$/i, "").replace(/\.gguf$/i, "");

async function loadPulled(path, btn, msg) {
  btn.disabled = true;
  msg.className = "note"; msg.textContent = "loading…";
  const loaded = async (id, text) => {
    await loadModels(id);
    msg.className = "note ok"; msg.textContent = text;
    btn.hidden = true;
  };
  try {
    const r = await fetch("/web/models/load", {method: "POST", headers: headers(), body: JSON.stringify({path})});
    if (!r.ok) {
      let m = "HTTP " + r.status;
      try { const j = await r.json(); if (j.error && j.error.message) m = j.error.message; } catch {}
      // Already loaded is the outcome the user wanted, not a failure: select it and say so.
      if (r.status === 409 && /already loaded/.test(m)) {
        const id = servedName(path);
        await loaded(id, "Already loaded as " + id + " — selected in Chat.");
        return;
      }
      throw new Error(m);
    }
    let finished = false;
    for await (const ev of sse(r)) {
      const j = JSON.parse(ev.data);
      if (ev.event === "start") {
        msg.textContent = "loading " + j.name + "…";
      } else if (ev.event === "progress") {
        msg.textContent = "loading… " + j.elapsed;
      } else if (ev.event === "done") {
        finished = true;
        await loaded(j.id, "Loaded " + j.id + " in " + j.elapsed + " — selected in Chat.");
      } else if (ev.event === "error") {
        throw new Error(j.message);
      }
    }
    // A stream that ends without done or error was cut off (the server went away mid-load).
    if (!finished) throw new Error("the load stream ended without a result — check the server, then refresh the model list");
  } catch (e) {
    msg.className = "note err"; msg.textContent = String(e.message || e);
    btn.disabled = false;
  }
}

// --- batch (W30) --------------------------------------------------------------------------
// J4's /v1/files + /v1/batches over the same job store as everything else: upload a JSONL,
// run it, watch it — the Models tab's pull idiom (a terminal line, a progress bar, a result you
// can act on) transplants directly. No SSE here, unlike pull/load: a batch finishes lines out of
// order and on its own schedule, so the page polls GET /v1/batches/{id} instead.
let batchPoll = null, currentBatchID = "";

function authHeader() {
  const k = ($("key").value || "").trim();
  return k ? {"Authorization": "Bearer " + k} : {};   // no Content-Type: fetch sets the multipart boundary itself
}
function apiErr(r, j) {
  return (j && j.error && typeof j.error === "object" && typeof j.error.message === "string") ? j.error.message : "HTTP " + r.status;
}

$("batch-file").addEventListener("change", () => { $("batch-run").disabled = !$("batch-file").files.length; });
$("batch-run").onclick = () => { const f = $("batch-file").files[0]; if (f) runBatch(f); };
$("batch-cancel").onclick = () => currentBatchID && fetch("/v1/batches/" + currentBatchID + "/cancel", {method: "POST", headers: headers()}).catch(() => {});

async function runBatch(file) {
  clearInterval(batchPoll); batchPoll = null; currentBatchID = "";
  $("batch-card").hidden = false;
  $("batch-what").textContent = file.name + " · " + file.size + " bytes";
  $("batch-bar").style.width = "0%";
  const st = $("batch-status"); st.className = "note"; st.textContent = "uploading…";
  $("batch-actions").hidden = true;
  $("batch-dl-output").hidden = true; $("batch-dl-errors").hidden = true;
  $("batch-run").disabled = true; $("batch-file").disabled = true;
  try {
    const form = new FormData();
    form.append("purpose", "batch");
    form.append("file", file, file.name || "batch.jsonl");
    const fr = await fetch("/v1/files", {method: "POST", headers: authHeader(), body: form});
    const fj = await fr.json().catch(() => null);
    if (!fr.ok) throw new Error(apiErr(fr, fj));
    st.textContent = "submitting…";
    const br = await fetch("/v1/batches", {method: "POST", headers: headers(), body: JSON.stringify({
      input_file_id: fj.id, endpoint: "/v1/chat/completions", completion_window: "24h",
    })});
    const bj = await br.json().catch(() => null);
    if (!br.ok) throw new Error(apiErr(br, bj));
    currentBatchID = bj.id;
    $("batch-actions").hidden = false;
    $("batch-cancel").hidden = false; $("batch-cancel").disabled = false;
    pollBatch(bj);
    batchPoll = setInterval(async () => {
      try {
        const r = await fetch("/v1/batches/" + currentBatchID, {headers: headers()});
        if (r.ok) pollBatch(await r.json());
      } catch { /* a missed poll just leaves the last line up; the next tick tries again */ }
    }, 1000);
  } catch (e) {
    st.className = "note err"; st.textContent = String(e.message || e);
    $("batch-run").disabled = false; $("batch-file").disabled = false;
  }
}

function pollBatch(j) {
  const st = $("batch-status");
  const c = j.request_counts || {total: 0, completed: 0, failed: 0};
  const done = c.completed + c.failed;
  $("batch-bar").style.width = (c.total > 0 ? 100 * done / c.total : 0).toFixed(1) + "%";
  const live = j.status === "in_progress" || j.status === "cancelling";
  st.textContent = (j.status === "cancelling" ? "cancelling… " : "") + done + " of " + c.total + " done (" + c.completed + " ok, " + c.failed + " failed)";
  if (live) return;
  clearInterval(batchPoll); batchPoll = null;
  $("batch-run").disabled = false; $("batch-file").disabled = false;
  $("batch-cancel").hidden = true;
  st.className = "note" + (c.failed ? " err" : " ok");
  st.textContent = (j.status === "cancelled" ? "cancelled — " : "finished — ") + st.textContent;
  const dlBtn = (id, btn, name) => {
    if (!id) { btn.hidden = true; return; }
    btn.hidden = false; btn.disabled = false;
    btn.onclick = async () => {
      btn.disabled = true;
      try {
        const r = await fetch("/v1/files/" + id + "/content", {headers: headers()});
        if (!r.ok) throw new Error("HTTP " + r.status);
        download(name, await r.text(), "application/jsonl");
      } catch (e) {
        st.className = "note err"; st.textContent = "download failed: " + String(e.message || e);
      } finally {
        btn.disabled = false;
      }
    };
  };
  dlBtn(j.output_file_id, $("batch-dl-output"), currentBatchID + "_output.jsonl");
  dlBtn(j.error_file_id, $("batch-dl-errors"), currentBatchID + "_error.jsonl");
}
