import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

/* H3 AutoPrompt: Prompt Writer -- node-body panel.
 *
 * Shot boxes and dialogue rows; the text you type is the prompt itself. Typing "subj", "pic", "img", "vid", "aud" or "<" offers the
 * connected loader's tags (<Subject 1>, <Picture 2>, ...) with a thumbnail for
 * images and subjects. The tag list comes from /h3_autoprompt/writer/catalog,
 * which numbers references exactly as the loader does at run time.
 */

const WRITER_NAME = "H3AutoPromptWriter";
const STRUCT_LOADER = "H3StructuredMediaLoader";
const NODE_W = 560, HEAD_H = 34, CHIPS_H = 44, MIN_H = 240, CHROME = 98;
const SHOT_BLOCK = 190, MAX_H = 640;
/* Widgets kept out of sight and edited from the head's settings menu instead. */
const SETTINGS = [
  ["labels", "tag style"], ["rewrite", "rewrite"], ["rewriter_model", "rewriter model"],
  ["rewriter_preset", "system prompt preset"], ["max_length", "max tokens"], ["seed", "seed"],
  ["control_after_generate", "seed after run"], ["thinking", "thinking"],
];

/* Each word triggers completion once three letters of it are typed. Kept to the
 * tag names and their abbreviations: common words like "frame" or "voice" would
 * pop the list up in ordinary prose. */
const KINDS = [
  { kind: "subject", words: ["subject", "subj"] },
  { kind: "picture", words: ["picture", "pic", "image", "img"] },
  { kind: "video", words: ["video", "vid"] },
  { kind: "audio", words: ["audio", "aud"] },
];

const CSS = `
.h3w-panel{width:100%;background:#20242c;color:#d7dbe2;font-family:system-ui,sans-serif;
  display:flex;flex-direction:column;box-sizing:border-box;overflow:hidden;}
.h3w-menu{position:absolute;top:30px;right:8px;z-index:5;grid-template-columns:auto 1fr;gap:5px 8px;
  align-items:center;background:#1b1f27;border:1px solid #3a4150;border-radius:6px;padding:8px;
  box-shadow:0 6px 18px #0008;min-width:300px;font-size:10px;color:#c9cfda;}
.h3w-menu select,.h3w-menu input[type=number]{background:#12151b;color:#dde2ea;border:1px solid #2e3440;
  border-radius:4px;padding:2px 4px;font-size:10px;max-width:260px;}
.h3w-head{display:flex;align-items:center;gap:8px;padding:6px 10px;background:#1b1f27;
  border-bottom:1px solid #2a2f3a;font-size:10px;color:#9aa3b2;}
.h3w-chips{display:flex;gap:4px;padding:5px 8px;overflow-x:auto;flex:0 0 auto;
  border-bottom:1px solid #2a2f3a;}
.h3w-chip{display:flex;align-items:center;gap:4px;background:#181c24;border:1px solid #2e3440;
  border-radius:5px;padding:2px 6px 2px 2px;font-size:9px;color:#c9cfda;cursor:pointer;
  white-space:nowrap;}
.h3w-chip:hover{border-color:#4a5568;}
.h3w-body{flex:1;overflow:auto;padding:8px;min-height:0;}
.h3w-shot{display:flex;flex-direction:column;margin-bottom:8px;}
.h3w-label{font-size:9px;font-weight:700;color:#e0a94c;margin-bottom:3px;display:flex;
  align-items:center;gap:6px;}
.h3w-ta{width:100%;height:130px;min-height:60px;background:#12151b;color:#dde2ea;
  border:1px solid #2e3440;border-radius:6px;padding:6px 8px;font-size:11px;
  font-family:inherit;resize:vertical;box-sizing:border-box;}
.h3w-ta:focus{outline:none;border-color:#4a5568;}
.h3w-btn{background:#232833;color:#c9cfda;border:1px solid #333a45;border-radius:6px;
  padding:4px 10px;font-size:10px;cursor:pointer;}
.h3w-btn:hover{background:#2c3340;}
.h3w-note{font-size:10px;color:#8890a0;line-height:1.5;}
.h3w-dlg{margin-top:5px;display:flex;flex-direction:column;gap:4px;}
.h3w-dlgrow{background:#181c24;border:1px solid #262b34;border-radius:6px;padding:5px;
  display:flex;flex-direction:column;gap:4px;}
.h3w-dlgctl{display:flex;gap:5px;align-items:center;flex-wrap:wrap;}
.h3w-dlgctl input[type=number]{width:44px;}
.h3w-dlgctl input[type=text]{flex:1;min-width:80px;}
.h3w-dlgctl input,.h3w-dlgctl select,.h3w-small{background:#12151b;color:#dde2ea;
  border:1px solid #2e3440;border-radius:5px;padding:2px 5px;font-size:10px;}
.h3w-dlgctl label{font-size:9px;color:#8890a0;display:flex;align-items:center;gap:3px;}
.h3w-dlgtext{width:100%;background:#12151b;color:#dde2ea;border:1px solid #2e3440;
  border-radius:5px;padding:3px 6px;font-size:10px;box-sizing:border-box;}
.h3w-ac{position:fixed;z-index:10095;background:#191c22;border:1px solid #3a4150;
  border-radius:8px;box-shadow:0 12px 32px rgba(0,0,0,.55);max-height:260px;overflow:auto;
  min-width:220px;max-width:360px;font-family:system-ui,sans-serif;}
.h3w-acrow{display:flex;align-items:center;gap:8px;padding:4px 8px;cursor:pointer;}
.h3w-acrow.on{background:#1f4f7d;}
.h3w-actag{font-size:11px;font-weight:600;color:#e6eaf0;}
.h3w-acdesc{font-size:9px;color:#9aa3b2;overflow:hidden;text-overflow:ellipsis;
  white-space:nowrap;max-width:260px;}
.h3w-thumb{flex:0 0 auto;border-radius:4px;background:#0e1014 no-repeat;object-fit:cover;}
.h3w-icon{flex:0 0 auto;display:flex;align-items:center;justify-content:center;
  border-radius:4px;background:#0e1014;color:#6b7484;}
`;

let cssDone = false;
function injectCSS() {
  if (cssDone) return;
  cssDone = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.append(s);
}

function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "style" && typeof v === "object") Object.assign(e.style, v);
    else if (k === "class") e.className = v;
    else if (k.startsWith("on") && typeof v === "function")
      e.addEventListener(k.slice(2).toLowerCase(), v);
    else { try { e[k] = v; } catch (err) { e.setAttribute(k, v); } }
  }
  for (const c of children.flat(Infinity)) {
    if (c == null) continue;
    e.append(c.nodeType ? c : document.createTextNode(c));
  }
  return e;
}

function viewURL(annotated) {
  let name = String(annotated || ""), type = "input";
  const m = name.match(/^(.*)\s\[(input|output|temp)\]$/);
  if (m) { name = m[1]; type = m[2]; }
  let sub = "";
  const slash = name.lastIndexOf("/");
  if (slash >= 0) { sub = name.slice(0, slash); name = name.slice(slash + 1); }
  return api.apiURL(`/view?filename=${encodeURIComponent(name)}` +
    `&subfolder=${encodeURIComponent(sub)}&type=${type}`);
}

function originNode(node, slotIndex) {
  let n = node.getInputNode?.(slotIndex);
  let guard = 0;
  while (n && /reroute/i.test(n.type || "") && guard++ < 16) {
    const nn = n.getInputNode?.(0);
    if (!nn) break;
    n = nn;
  }
  return n || null;
}

/** The connected loader's raw state string, or null when none is connected. */
function loaderState(node) {
  const idx = (node.inputs || []).findIndex((i) => i.name === "references");
  if (idx < 0 || node.inputs[idx].link == null) return null;
  const loader = originNode(node, idx);
  if (!loader || loader.type !== STRUCT_LOADER) return null;
  return loader.widgets?.find((w) => w.name === "loader_state")?.value || "{}";
}

async function refreshCatalog(node) {
  const raw = loaderState(node);
  if (raw === node._h3wRaw) return;
  node._h3wRaw = raw;
  let cat = null;
  if (raw != null) {
    try {
      const resp = await api.fetchApi("/h3_autoprompt/writer/catalog", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ state: JSON.parse(raw || "{}") }) });
      const data = await resp.json();
      if (data.error) console.warn("[H3 Prompt Writer]", data.error);
      else cat = data;
    } catch (e) { console.warn("[H3 Prompt Writer] catalog failed", e); }
  }
  if (raw !== node._h3wRaw) return;      // a newer state arrived meanwhile
  node._h3wCat = cat;
  node._h3wRender?.();
}

/* ---- thumbnails ------------------------------------------------------- */

function thumbEl(entry, size) {
  const box = { width: `${size}px`, height: `${size}px` };
  if (!entry || entry.kind !== "picture") {
    const icon = !entry ? "" : entry.kind === "video" ? "▶" : "♪";
    return el("div", { class: "h3w-icon", style: { ...box, fontSize: `${size / 2.4}px` } }, icon);
  }
  if (entry.panel && entry.page_size) {
    // Comic panels have no file of their own: show the page, offset so the
    // panel's rectangle fills the box (same trick as the loader's panel list).
    const p = entry.panel, ps = entry.page_size;
    const scale = Math.max(size / Math.max(1, p.w), size / Math.max(1, p.h));
    return el("div", { class: "h3w-thumb", style: { ...box,
      backgroundImage: `url(${viewURL(entry.file)})`,
      backgroundSize: `${ps.w * scale}px ${ps.h * scale}px`,
      backgroundPosition: `${-p.x * scale}px ${-p.y * scale}px` } });
  }
  return el("img", { class: "h3w-thumb", src: viewURL(entry.file), style: box });
}

/** Everything that can be inserted, as {tag, kind, desc, thumb}. */
function tagItems(cat) {
  if (!cat) return [];
  const byTag = Object.fromEntries((cat.media || []).map((m) => [m.tag, m]));
  const subjects = (cat.subjects || []).map((s) => ({
    tag: `Subject ${s.slot}`, kind: "subject", desc: s.label,
    thumb: (s.sources || []).map((t) => byTag[t]).find((m) => m?.kind === "picture") || null,
  }));
  const media = (cat.media || []).map((m) => ({ tag: m.tag, kind: m.kind, desc: m.role, thumb: m }));
  return [...subjects, ...media];
}

/* ---- autocomplete ----------------------------------------------------- */

/** What the text before the caret is asking for: {start, items} or null. */
function suggest(cat, before) {
  const m = before.match(/(<)?([A-Za-z]*)(?:\s?(\d+))?$/);
  if (!m || !m[0]) return null;
  const start = before.length - m[0].length;
  if (start > 0 && /[A-Za-z0-9<]/.test(before[start - 1])) return null;
  const lt = !!m[1], word = m[2].toLowerCase(), num = m[3] || "";
  if (!lt && word.length < 3) return null;
  const kinds = KINDS.filter((k) => !word || k.words.some((w) => w.startsWith(word)))
    .map((k) => k.kind);
  if (!kinds.length) return null;
  const items = tagItems(cat).filter((it) => kinds.includes(it.kind)
    && it.tag.split(" ")[1].startsWith(num));
  return items.length ? { start, items } : null;
}

function caretPoint(ta, pos) {
  const cs = getComputedStyle(ta);
  const mirror = el("div", { style: { position: "absolute", visibility: "hidden",
    whiteSpace: "pre-wrap", wordWrap: "break-word", overflow: "hidden",
    width: `${ta.offsetWidth}px` } });
  for (const p of ["boxSizing", "fontFamily", "fontSize", "fontWeight", "lineHeight",
                   "letterSpacing", "paddingTop", "paddingRight", "paddingBottom",
                   "paddingLeft", "borderTopWidth", "borderRightWidth",
                   "borderBottomWidth", "borderLeftWidth", "tabSize"]) {
    mirror.style[p] = cs[p];
  }
  mirror.textContent = ta.value.slice(0, pos);
  const mark = el("span", {}, ta.value.slice(pos) || ".");
  mirror.append(mark);
  document.body.append(mirror);
  const lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.3;
  const x = mark.offsetLeft, y = mark.offsetTop + lh;
  mirror.remove();
  // The node canvas scales its DOM widgets, so map the unscaled offsets back.
  const r = ta.getBoundingClientRect();
  const scale = r.width / (ta.offsetWidth || 1);
  return { x: r.left + (x - ta.scrollLeft) * scale, y: r.top + (y - ta.scrollTop) * scale };
}

let ac = null;      // the one open popup: {ta, start, items, index, box, pick}

function closeAC() {
  ac?.box.remove();
  ac = null;
}

function drawAC() {
  ac.box.replaceChildren(...ac.items.map((it, i) => el("div", {
    class: "h3w-acrow" + (i === ac.index ? " on" : ""),
    // mousedown, not click: the textarea must not lose focus before the pick.
    onmousedown: (e) => { e.preventDefault(); ac.pick(it); } },
    thumbEl(it.thumb, 34),
    el("div", { style: { minWidth: "0" } },
      el("div", { class: "h3w-actag" }, `<${it.tag}>`),
      el("div", { class: "h3w-acdesc", title: it.desc }, it.desc)))));
  ac.box.children[ac.index]?.scrollIntoView({ block: "nearest" });
}

/** Wires tag completion into a textarea. onEdit receives the new value. */
function attachAC(ta, getCat, onEdit) {
  const pick = (it) => {
    const caret = ta.selectionStart;
    const after = ta.value.slice(caret);
    const ins = `<${it.tag}>` + (/^\s/.test(after) ? "" : " ");
    ta.value = ta.value.slice(0, ac.start) + ins + after;
    const pos = ac.start + ins.length;
    ta.setSelectionRange(pos, pos);
    closeAC();
    onEdit(ta.value);
  };
  const update = () => {
    const s = suggest(getCat(), ta.value.slice(0, ta.selectionStart));
    if (!s) { if (ac?.ta === ta) closeAC(); return; }
    if (ac?.ta !== ta) {
      closeAC();
      ac = { ta, box: el("div", { class: "h3w-ac" }), index: 0, pick };
      document.body.append(ac.box);
    }
    ac.start = s.start; ac.items = s.items;
    ac.index = Math.min(ac.index, s.items.length - 1);
    const pt = caretPoint(ta, s.start);
    ac.box.style.left = `${Math.min(pt.x, window.innerWidth - 370)}px`;
    ac.box.style.top = `${Math.min(pt.y + 2, window.innerHeight - 270)}px`;
    drawAC();
  };
  ta.addEventListener("input", () => { onEdit(ta.value); update(); });
  ta.addEventListener("click", update);
  ta.addEventListener("keyup", (e) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) update();
  });
  ta.addEventListener("keydown", (e) => {
    if (ac?.ta !== ta) return;
    const n = ac.items.length;
    if (e.key === "ArrowDown") ac.index = (ac.index + 1) % n;
    else if (e.key === "ArrowUp") ac.index = (ac.index - 1 + n) % n;
    else if (e.key === "Enter" || e.key === "Tab") { ac.pick(ac.items[ac.index]); }
    else if (e.key === "Escape") closeAC();
    else return;
    e.preventDefault(); e.stopPropagation();
    if (ac) drawAC();
  });
  ta.addEventListener("blur", () => setTimeout(() => { if (ac?.ta === ta) closeAC(); }, 120));
}

/* ---- panel ------------------------------------------------------------ */

function buildPanel(node) {
  injectCSS();
  const w = node.widgets?.find((ww) => ww.name === "shot_briefs");
  let prompts = [];
  let lastFocus = null;          // where a clicked chip inserts its tag

  const info = el("span", {});
  const menu = el("div", { class: "h3w-menu", style: { display: "none" } });
  const gear = el("button", { class: "h3w-btn", title: "Tag style and prompt rewriter settings",
    onclick: (e) => { e.stopPropagation(); toggleMenu(); } }, "⚙ settings");
  const head = el("div", { class: "h3w-head" }, info, el("span", { style: { flex: "1" } }),
    el("span", { style: { color: "#6b7484" },
      title: "Text inside [square brackets] skips the rewriter and goes back into the shot "
           + "word for word, at the same place: top of your text = start of the shot, "
           + "bottom = end, middle = the matching sentence break." },
      "subj / pic / vid / aud or < for tags · [brackets] kept verbatim"), gear);
  const chips = el("div", { class: "h3w-chips" });
  const body = el("div", { class: "h3w-body" });
  const root = el("div", { class: "h3w-panel", style: { position: "relative" } }, head, menu, chips, body);

  function toggleMenu() {
    const open = menu.style.display === "none";
    menu.style.display = open ? "grid" : "none";
    if (!open) return;
    const set = (ww, v) => { ww.value = v; ww.callback?.(v); node.setDirtyCanvas?.(true, true); };
    menu.replaceChildren(...SETTINGS.flatMap(([name, label]) => {
      const ww = node.widgets?.find((x) => x.name === name);
      if (!ww) return [];
      let input;
      if (ww._h3wType === "combo") {
        input = el("select", { onchange: (e) => set(ww, e.target.value) },
          ...(ww.options?.values || []).map((v) => el("option", { value: v, selected: v === ww.value }, v)));
      } else if (ww._h3wType === "toggle") {
        input = el("input", { type: "checkbox", checked: !!ww.value, onchange: (e) => set(ww, e.target.checked) });
      } else {
        input = el("input", { type: "number", value: ww.value,
          onchange: (e) => set(ww, Number(e.target.value)) });
      }
      return [el("label", { title: name }, label), input];
    }), el("div", { style: { gridColumn: "1 / 3", textAlign: "right" } },
      el("button", { class: "h3w-btn", onclick: toggleMenu }, "done")));
  }
  let lastKey;
  let panelHeight = MIN_H - CHROME;

  function commit() {
    const json = JSON.stringify(prompts);
    if (w) { w.value = json; w.callback?.(json); }
    // node.properties is always serialized; a hidden widget is not guaranteed to be.
    try { node.properties = node.properties || {}; node.properties.h3wShotBriefs = json; }
    catch (e) { /* properties unavailable */ }
    node.setDirtyCanvas?.(true, true);
  }

  function readSaved() {
    const fromWidget = node.widgets?.find((ww) => ww.name === "shot_briefs")?.value;
    for (const raw of [fromWidget, node.properties?.h3wShotBriefs]) {
      if (!raw || raw === "[]") continue;
      try {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed) && parsed.length) return parsed;
      } catch (e) { /* try the next source */ }
    }
    return [];
  }

  function textBox(value, placeholder, onEdit) {
    const ta = el("textarea", { class: "h3w-ta", value, placeholder,
      onfocus: () => { lastFocus = ta; } });
    attachAC(ta, () => node._h3wCat, onEdit);
    ta._h3wEdit = onEdit;
    return ta;
  }

  function insertTag(tag) {
    const ta = lastFocus?.isConnected ? lastFocus : body.querySelector("textarea");
    if (!ta) return;
    const pos = ta.selectionStart ?? ta.value.length;
    const pre = ta.value.slice(0, pos);
    const ins = (pre && !/\s$/.test(pre) ? " " : "") + `<${tag}> `;
    ta.value = pre + ins + ta.value.slice(pos);
    ta.focus();
    ta.setSelectionRange(pos + ins.length, pos + ins.length);
    ta._h3wEdit?.(ta.value);
  }

  function renderChips() {
    const items = tagItems(node._h3wCat);
    chips.replaceChildren(...(items.length ? items.map((it) => el("div", {
        class: "h3w-chip", title: it.desc,
        onmousedown: (e) => { e.preventDefault(); insertTag(it.tag); } },
        thumbEl(it.thumb, 20), `<${it.tag}>`))
      : [el("span", { class: "h3w-note" }, node._h3wCat
          ? "No references loaded yet." : "Connect an H3 Structured Media Loader.")]));
  }

  function dialogueRows(shot) {
    const wrap = el("div", { class: "h3w-dlg" });
    function draw() {
      wrap.replaceChildren();
      (shot.dialogue || []).forEach((d, di) => {
        const hasSubject = d.subject != null && d.subject !== "";
        wrap.append(el("div", { class: "h3w-dlgrow" },
          el("div", { class: "h3w-dlgctl" },
            el("label", { title: "Which subject says this. Leave blank and use the "
                               + "label field for anyone who isn't a tracked subject." }, "subj",
              el("input", { type: "number", min: 1, max: 12, value: d.subject || "",
                onchange: (e) => { d.subject = e.target.value ? parseInt(e.target.value, 10) : null;
                  commit(); draw(); } })),
            el("input", { type: "text", placeholder: "or label (e.g. a passing stranger)",
              value: d.label || "", disabled: hasSubject,
              onchange: (e) => { d.label = e.target.value.trim() || null; commit(); } }),
            el("input", { type: "text", placeholder: "language", style: { flex: "0 0 74px" },
              value: d.language || "",
              onchange: (e) => { d.language = e.target.value.trim() || null; commit(); } }),
            el("label", {},
              el("input", { type: "checkbox", checked: !!d.voiceover,
                onchange: (e) => { d.voiceover = e.target.checked; commit(); } }), "off-screen"),
            el("button", { class: "h3w-btn", onclick: () => {
              shot.dialogue.splice(di, 1); commit(); draw(); syncHeight();
            } }, "✕")),
          el("input", { class: "h3w-dlgtext", type: "text", placeholder: "what they say (verbatim)",
            value: d.text || "",
            onchange: (e) => { d.text = e.target.value; commit(); } })));
      });
      wrap.append(el("button", { class: "h3w-btn", onclick: () => {
        (shot.dialogue ||= []).push({ subject: null, label: null, text: "",
                                      language: null, voiceover: false });
        commit(); draw();
      } }, "+ Add dialogue line"));
    }
    draw();
    return wrap;
  }

  function render(force) {
    renderChips();
    const cat = node._h3wCat;
    const mode = cat?.mode || null;
    const rawCount = cat?.shots || 0;
    const key = `${!!cat}|${mode}|${rawCount}`;
    if (!force && key === lastKey) return;
    lastKey = key;
    closeAC();

    const briefBox = (label, placeholder) => {
      const bw = node.widgets?.find((ww) => ww.name === "brief");
      return el("div", { class: "h3w-shot" },
        el("div", { class: "h3w-label" }, label),
        textBox(bw?.value || "", placeholder, (v) => {
          if (bw) { bw.value = v; bw.callback?.(v); }
          try { node.properties = node.properties || {}; node.properties.h3wBrief = v; }
          catch (err) { /* properties unavailable */ }
          node.setDirtyCanvas?.(true, true);
        }));
    };

    if (mode === "replace") {
      info.textContent = "replace mode";
      body.replaceChildren(briefBox("Who replaces whom",
        "e.g. subj1 replaces the man on the left; subj2 replaces the woman in the red coat"),
        el("div", { class: "h3w-note" },
          "The guide video supplies the scene, camera and every performer's motion. Name "
          + "each Subject and the person they take over; anyone you don't name is kept."));
      measure(1); syncHeight();
      return;
    }

    if (mode === "comic") {
      info.textContent = "comic mode";
      body.replaceChildren(el("div", { class: "h3w-shot" },
        el("div", { class: "h3w-label" }, "Comic mode"),
        el("div", { class: "h3w-note" },
          "Built from the comic page: one shot per panel in the active chunk, with "
          + "each panel's description, character positions and balloon text.")));
      measure(1); syncHeight();
      return;
    }

    if (cat && rawCount === 0) {
      info.textContent = "no shots defined — whole-video brief";
      body.replaceChildren(briefBox("Brief (whole video)", "What happens across the whole video..."));
      measure(1); syncHeight();
      return;
    }

    const n = Math.max(1, rawCount);
    if (prompts.length !== n) {
      prompts = Array.from({ length: n },
        (_, i) => prompts[i] || { text: "", dialogue: [], duration: null });
      commit();
    }
    const updateInfo = () => {
      const set = prompts.filter((p) => p && p.duration);
      info.textContent = `${n} shot${n === 1 ? "" : "s"}`
        + (set.length ? `  ·  ${set.reduce((a, p) => a + p.duration, 0).toFixed(1)}s set` : "");
    };
    updateInfo();
    body.replaceChildren(...prompts.map((shot, i) => el("div", { class: "h3w-shot" },
      el("div", { class: "h3w-label" }, `Shot ${i + 1}`, el("span", { style: { flex: "1" } }),
        el("span", { style: { fontWeight: "400", color: "#8890a0" } }, "dur"),
        el("input", { type: "number", min: 0.1, step: 0.5, class: "h3w-small",
          value: shot.duration ?? "", placeholder: "auto", style: { width: "58px" },
          title: "Seconds for this shot. Leave blank to leave it to the rewriter.",
          onchange: (e) => {
            const v = parseFloat(e.target.value);
            shot.duration = (!Number.isNaN(v) && v > 0) ? v : null;
            commit(); updateInfo();
          } })),
      mode === "motion" && i === 0 ? el("div", { style: { display: "flex", alignItems: "center", gap: "6px", marginBottom: "4px" } },
        el("span", { style: { fontSize: "10px", color: "#8890a0", whiteSpace: "nowrap" } }, "what moves"),
        el("input", { class: "h3w-dlgtext", type: "text", value: shot.moving || "", style: { flex: "1" },
          placeholder: "optional: name what you selected in the Motion tab, e.g. her left hand",
          title: "The prompt enhancer only reads text, so it cannot tell what you selected in the "
               + "Motion tab. Name it here and the motion lines added to the prompt use that name; "
               + "leave it empty and H3 goes by what it sees in the motion guide.",
          onchange: (e) => { shot.moving = e.target.value.trim(); commit(); } })) : null,
      textBox(shot.text || "", `What happens in shot ${i + 1}... (type subj for <Subject 1>)`,
        (v) => { shot.text = v; commit(); }),
      dialogueRows(shot))));
    measure(n); syncHeight();
  }

  function syncHeight() {
    const panelW = node.widgets?.find((ww) => ww.name === "h3w_panel");
    // A fixed value we own, never derived from node.size: deriving it from the
    // node feeds back through computeSize and the node grows without bound.
    const h = Math.max(40, panelHeight);
    root.style.height = `${h}px`;
    if (panelW) { panelW.computedHeight = h; panelW.computeSize = () => [NODE_W, h]; }
    try {
      const min = node.computeSize?.();
      node.size[0] = Math.max(NODE_W, node.size[0] || 0);
      node.size[1] = Math.max(min?.[1] || 0, h);
    } catch (e) { /* Vue may own layout */ }
  }

  function measure(nBlocks) {
    panelHeight = Math.min(MAX_H, Math.max(MIN_H - CHROME,
                                            HEAD_H + CHIPS_H + nBlocks * SHOT_BLOCK + 16));
  }

  const normalize = (arr) => arr.map((p) => (typeof p === "string"
    ? { text: p, dialogue: [], duration: null }
    : { text: String(p?.text || ""), dialogue: p?.dialogue || [], duration: p?.duration ?? null,
        moving: p?.moving || "" }));

  node._h3wRender = render;
  node._h3wReload = () => {
    const bw = node.widgets?.find((ww) => ww.name === "brief");
    const savedBrief = node.properties?.h3wBrief;
    if (bw && savedBrief && !bw.value) { bw.value = savedBrief; bw.callback?.(bw.value); }
    const saved = normalize(readSaved());
    // An empty read must not wipe prompts still in memory: a rebuild can fire
    // before the widget value has been restored.
    if (saved.length || !prompts.length) prompts = saved;
    commit();
    render(true);
  };
  prompts = normalize(readSaved());
  render(true);
  return root;
}

app.registerExtension({
  name: "H3AutoPrompt.PromptWriter",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== WRITER_NAME) return;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      for (const name of ["shot_briefs", "brief", ...SETTINGS.map(([n]) => n)]) {
        const ww = this.widgets?.find((x) => x.name === name);
        if (ww) { ww._h3wType = ww.type; ww.hidden = true; ww.type = "hidden"; ww.computeSize = () => [0, -4]; }
      }
      this._h3wRoot = buildPanel(this);
      this.addDOMWidget("h3w_panel", "div", this._h3wRoot, { serialize: false });
      return r;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => refreshCatalog(this), 0);
      return r;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      setTimeout(() => this._h3wReload?.(), 0);
      return r;
    };
  },
});

/* Follows the connected loader live and self-heals after a workflow tab switch
 * rebuilds the node's DOM without firing onConfigure. */
setInterval(() => {
  try {
    for (const node of app.graph?._nodes || []) {
      if (node.type !== WRITER_NAME) continue;
      const panel = node._h3wRoot || node.widgets?.find((x) => x.name === "h3w_panel")?.element;
      if (panel && !panel.isConnected) { node._h3wReload?.(); continue; }
      refreshCatalog(node);
    }
  } catch (e) { /* graph not ready */ }
}, 1000);
