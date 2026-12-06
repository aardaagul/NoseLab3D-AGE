import "./app.css";
import { bestToolValue, tools, zeroValues, readChanges } from "./deform.js";
import { Viewer } from "./viewer.js";

const byId = (id) => document.getElementById(id);

const slots = [
  ["front", "01", "Ön", "0°", "Kameraya düz bakın."],
  ["right45", "02", "Sağ çapraz", "+45°", "Sağ yanağınız görünsün."],
  ["left45", "03", "Sol çapraz", "-45°", "Sol yanağınız görünsün."],
];
const extraPhotos = [
  ["right90", "04", "Sağ profil", "+90°", "Tam sağ profil ve kulak."],
  ["left90", "05", "Sol profil", "-90°", "Tam sol profil ve kulak."],
  ["bottom", "06", "Alt açı", "ALT", "Burun delikleri ve çene-boyun."],
  ["extra", "07", "Ek fotoğraf", "×3", "Arka 135° / 180° veya ek açılar."],
];
const toolNames = {
  dorsal_hump: "Burun kemeri", tip_projection: "Uç çıkıntısı", tip_rotation: "Uç açısı",
  tip_width: "Uç genişliği", alar_base_width: "Kanat genişliği", bridge_width: "Sırt genişliği",
  radix_height: "Burun kökü yüksekliği", nose_length: "Burun uzunluğu", columella: "Delikler arası köprü",
  alar_flare: "Kanat açıklığı", straightening: "Eğrilik düzeltme", supratip_break: "Uç üstü çukurluğu",
};
const cameraNames = {
  front: "Ön", right45: "Sağ 45°", right90: "Sağ 90°", left45: "Sol 45°", left90: "Sol 90°",
  bottom: "Alt", right135: "Sağ arka", left135: "Sol arka", back: "Arka",
};
const rearCameras = new Set(["right135", "left135", "back"]);
const stageOrder = ["validate", "landmarks", "fit", "refine", "texture", "export"];
const stageNames = {
  validate: "Fotoğraflar kontrol ediliyor", landmarks: "Yüz işaretleri bulunuyor", fit: "3B yüz hesaplanıyor",
  refine: "Burun bölgesi düzenleniyor", texture: "Fotoğraf dokusu oluşturuluyor", export: "GLB hazırlanıyor",
};

const inputs = {};
const sliders = {};
const history = [];
const future = [];
let viewer, model, glbBytes, activeJob, shownJob, timer;
let ready = false, busy = false, started = 0;
let validation;
let values = zeroValues(), committed = values;
let mode = "edit";
let cameraLocked = false;
let activeCameraPreset = "front";
let poseSetAt = 0;

function poseSvg(id) {
  if (id === "front") {
    return `<svg viewBox="0 0 56 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <rect x="6" y="4" width="44" height="56" rx="8" stroke-opacity="0.22" stroke-dasharray="3 3"/>
      <path d="M28 11c-10 0-14 8-13 20 1 11 6 19 13 19s12-8 13-19c1-12-3-20-13-20z"/>
      <path d="M13 28c-2 0-3 2-2 5 0 2 1 4 3 4M43 28c2 0 3 2 2 5 0 2-1 4-3 4" stroke-opacity="0.7"/>
      <path d="M21 29h4m6 0h4M28 28l-1.5 9h3M23 42c3 1.8 7 1.8 10 0" stroke-opacity="0.75"/>
    </svg>`;
  }
  if (id === "right45" || id === "left45") {
    const flip = id === "left45" ? ' transform="translate(56 0) scale(-1 1)"' : "";
    return `<svg viewBox="0 0 56 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <rect x="6" y="4" width="44" height="56" rx="8" stroke-opacity="0.22" stroke-dasharray="3 3"/>
      <g${flip}>
        <path d="M25 11c-9 0-14 8-13 20 1 11 7 19 15 19 7 0 11-5 13-12l3-4-3-4c0-11-5-19-15-19z"/>
        <path d="M13 29c-2 1-2 5 0 7" stroke-opacity="0.7"/>
        <path d="M24 28h4m5 0h3M34 29l4 6-3 2M27 42c3 1.5 6 1.5 8 0" stroke-opacity="0.75"/>
      </g>
    </svg>`;
  }
  if (id === "right90" || id === "left90") {
    const flip = id === "left90" ? ' transform="translate(56 0) scale(-1 1)"' : "";
    return `<svg viewBox="0 0 56 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <rect x="6" y="4" width="44" height="56" rx="8" stroke-opacity="0.22" stroke-dasharray="3 3"/>
      <g${flip}>
        <path d="M20 50v-6c-6-4-8-10-8-17 0-10 7-16 17-16 8 0 12 6 12 15l5 7-5 2v6l-7 4v5"/>
        <path d="M22 29c-2.5 0-3.5 3-2.5 6 .8 2.5 2.5 3 4 2" stroke-opacity="0.75"/>
        <path d="M35 26h4M36 39h3" stroke-opacity="0.75"/>
      </g>
    </svg>`;
  }
  if (id === "bottom") {
    return `<svg viewBox="0 0 56 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <rect x="6" y="4" width="44" height="56" rx="8" stroke-opacity="0.22" stroke-dasharray="3 3"/>
      <path d="M15 39c0-15 6-26 13-26s13 11 13 26c0 8-5 13-13 13s-13-5-13-13z"/>
      <path d="M23 25l5-7 5 7M24 29h2.5m3 0H32M22 39c4 2.5 8 2.5 12 0" stroke-opacity="0.78"/>
    </svg>`;
  }
  return `<svg viewBox="0 0 56 64" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
    <rect x="6" y="4" width="44" height="56" rx="8" stroke-opacity="0.22" stroke-dasharray="3 3"/>
    <path d="M20 51v-7c-5-4-8-10-8-18 0-10 7-15 16-15s16 5 16 15c0 8-3 14-8 18v7"/>
    <path d="M16 25c6-10 18-11 24-4M18 33c5-7 13-8 20-5" stroke-opacity="0.65"/>
  </svg>`;
}

function railIconSvg(id) {
  if (id === "front") {
    return `<svg viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M14 4c-5 0-7 4-6.5 10 .5 5.5 3 9.5 6.5 9.5s6-4 6.5-9.5C21 8 19 4 14 4z"/><path d="M11 13h2m2 0h2m-3 1-.7 4h1.4m-2.2 2.5h3" stroke-opacity=".7"/></svg>`;
  }
  if (id === "bottom") {
    return `<svg viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M8 17c0-7 2.5-12 6-12s6 5 6 12c0 4-2.5 6.5-6 6.5S8 21 8 17z"/><path d="M11.5 11.5L14 8l2.5 3.5M11.5 14h1.5m2 0h1.5" stroke-opacity=".7"/></svg>`;
  }
  if (id === "back" || id === "right135" || id === "left135") {
    const flip = id === "left135" ? ' transform="translate(28 0) scale(-1 1)"' : "";
    return `<svg viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="1.4"><g${flip}><path d="M14 4c-5.5 0-8 4-7.5 10.5.3 4.5 2.5 8 6 9h3c3.5-1 5.7-4.5 6-9C22 8 19.5 4 14 4z"/><path d="M9 12c3-4 7-4 10-2M10 16c2.5-2.5 5.5-2.5 8-1.5" stroke-opacity=".55"/></g></svg>`;
  }
  const flip = id.startsWith("left") ? ' transform="translate(28 0) scale(-1 1)"' : "";
  const sharp = id.endsWith("90");
  return `<svg viewBox="0 0 28 28" fill="none" stroke="currentColor" stroke-width="1.4"><g${flip}><path d="${
    sharp ? "M11 23v-3c-3-2-4-5-4-8.5C7 6.5 10.5 4 15 4c4 0 6 3 6 7.5l2.5 3.5-2.5 1v3l-3.5 2v2"
      : "M13 4c-4.5 0-7 4-6.5 10 .5 5.5 3.5 9.5 7.5 9.5 3.5 0 5.5-2.5 6.5-6l1.8-2-1.8-2C20.5 8 18 4 13 4z"
  }"/></g></svg>`;
}

function describeError(error) {
  return error instanceof TypeError ? "Yerel sunucuya bağlanılamadı. Başlatıcıyı kontrol edin." : error.message;
}

async function request(url, options) {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error?.message || `Yerel sunucu hatası (${response.status}).`);
  }
  return response;
}

function message(text, error = false) {
  byId("status").textContent = text;
  byId("status").classList.toggle("error", error);
}

function setStepper(step) {
  const intakeBtn = byId("step-intake");
  const studioBtn = byId("step-studio");
  const inStudio = step === "studio";
  intakeBtn.classList.toggle("active", !inStudio);
  studioBtn.classList.toggle("active", inStudio);
  intakeBtn.toggleAttribute("aria-current", !inStudio);
  studioBtn.toggleAttribute("aria-current", inStudio);
  studioBtn.disabled = !model;
}

byId("step-intake").addEventListener("click", () => {
  if (!byId("workspace").hidden) byId("new-model").click();
});
byId("step-studio").addEventListener("click", () => {
  if (model && !byId("intake").hidden) {
    byId("intake").hidden = true;
    byId("workspace").hidden = false;
    setStepper("studio");
    viewer?.render();
  }
});

// UI Theme Toggle (Dark obsidian studio <-> Clean clinical light)
const themeBtn = byId("theme-toggle");
let selectedBg = { preset: "dark", hex: "#0d151c" };
let contrastOn = false;

function hexLuminance(hex) {
  const clean = (hex || "#0d151c").replace("#", "");
  if (clean.length !== 6) return 0.1;
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function applyViewportBackground(preset, hex) {
  selectedBg = { preset, hex };
  const vp = byId("viewport");
  const isLight = hexLuminance(hex) > 0.56;
  if (vp) {
    vp.classList.toggle("light-bg", isLight);
    if (preset === "dark") vp.style.removeProperty("background");
    else if (preset === "light") vp.style.background = "var(--stage-light-bg)";
    else vp.style.background = `radial-gradient(ellipse 72% 72% at 50% 48%, ${hex} 0%, ${hex} 100%)`;
  }
  document.querySelectorAll(".bg-swatch").forEach((btn) => {
    const active = btn.dataset.bg === preset;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  const customInput = byId("bg-custom");
  if (customInput) {
    customInput.value = hex;
    customInput.parentElement.classList.toggle("active", preset === "custom");
  }
  viewer?.setBackgroundColor(hex, isLight);
}

function applyContrast(active) {
  contrastOn = Boolean(active);
  byId("contrast-toggle")?.setAttribute("aria-pressed", String(contrastOn));
  viewer?.setContrastBoost(contrastOn);
}

function setTheme(light) {
  document.documentElement.dataset.theme = light ? "light" : "dark";
  themeBtn.setAttribute("aria-pressed", String(light));
  applyViewportBackground(light ? "light" : "dark", light ? "#eef2f6" : "#0d151c");
}
themeBtn.addEventListener("click", () => setTheme(document.documentElement.dataset.theme !== "light"));

function buildUploadForm() {
  const source = byId("upload");
  const form = new FormData();
  for (const [id] of [...slots, ...extraPhotos]) {
    const files = Array.from(inputs[id]?.files || []).slice(0, id === "extra" ? 3 : 1);
    for (const file of files) if (file.size > 0) form.append(id, file);
  }
  const videoInput = source.querySelector('input[name="video"]');
  const useVideo = source.elements.use_video?.checked;
  if (useVideo && videoInput?.files?.[0]?.size > 0) {
    form.append("use_video", "true");
    form.append("video", videoInput.files[0]);
  }
  return form;
}

function updateUpload() {
  const required = slots.filter(([id]) => inputs[id]?.files.length).length;
  const optional = extraPhotos.reduce((total, [id]) => total + (inputs[id]?.files.length || 0), 0);
  byId("photo-progress").innerHTML = `<strong>${required}</strong> / ${slots.length}` +
    (optional ? `<small class="opt-count"> · +${optional} ek</small>` : "");
  const bar = byId("photo-meter-bar");
  if (bar) bar.style.width = `${Math.round((required / slots.length) * 100)}%`;
  byId("submit").disabled = !ready || busy || Boolean(validation) ||
    !Object.values(inputs).filter((input) => input.required).every((input) => input.files.length);
  byId("demo").disabled = busy;
  Object.values(inputs).forEach((input) => { input.disabled = busy; });
  byId("upload").querySelectorAll(".optional-card input").forEach((input) => { input.disabled = busy; });
  byId("cancel").hidden = !activeJob;
}

async function prevalidate() {
  validation?.abort();
  if (!ready || busy || !Object.values(inputs).filter((input) => input.required).every((input) => input.files.length)) {
    validation = undefined;
    updateUpload();
    return;
  }
  const controller = new AbortController();
  validation = controller;
  updateUpload();
  try {
    const form = buildUploadForm();
    form.delete("video");
    const result = await (await request("/api/validate", { method: "POST", body: form, signal: controller.signal })).json();
    if (validation === controller && !busy) {
      message(result.warnings.length ? result.warnings.join(" ") : "Fotoğraflar doğrulandı. 3B model oluşturabilirsiniz.");
    }
  } catch (error) {
    if (!controller.signal.aborted && !busy) message(describeError(error), true);
  } finally {
    if (validation === controller) {
      validation = undefined;
      updateUpload();
    }
  }
}

for (const option of byId("upload").querySelectorAll(".optional-card input")) {
  option.addEventListener("change", () => {
    if (option.name === "video") {
      const file = option.files?.[0];
      byId("upload").elements.use_video.checked = Boolean(file);
      const vn = byId("video-name");
      if (vn) vn.textContent = file ? file.name : "MP4 / MOV / WEBM seçin";
    } else if (option.type === "file") {
      void prevalidate();
    }
  });
}

for (const [id, num, label, angle, guide] of [...slots, ...extraPhotos]) {
  const card = document.createElement("label");
  const required = slots.some(([slot]) => slot === id);
  const isExtra = id === "extra";
  card.className = "photo-slot";
  card.innerHTML = `<input name="${id}" type="file" accept="image/jpeg,image/png,image/webp" ${required ? "required" : ""} ${isExtra ? "multiple" : ""}>
    <span class="slot-frame">
      <span class="slot-num">${num}</span>
      <span class="slot-check" aria-hidden="true">✓</span>
      <span class="pose" aria-hidden="true">${poseSvg(id)}</span>
      <img alt="">
    </span>
    <span class="slot-meta">
      <strong>${label}</strong>
      <span class="slot-angle">${angle}</span>
    </span>
    <span class="slot-guide">${guide}</span>
    <span class="slot-cta">
      <span class="file-name">Fotoğraf seç</span>
      <span class="slot-cta-plus" aria-hidden="true">+</span>
    </span>`;
  const input = card.querySelector("input");
  input.setAttribute("aria-label", `${label} (${angle}) fotoğrafı`);
  inputs[id] = input;
  let preview;
  input.addEventListener("change", () => {
    if (preview) URL.revokeObjectURL(preview);
    const files = Array.from(input.files || []);
    const file = files[0];
    const image = card.querySelector("img");
    preview = file ? URL.createObjectURL(file) : undefined;
    if (preview) image.src = preview;
    else image.removeAttribute("src");
    card.classList.toggle("selected", Boolean(preview));
    card.querySelector(".file-name").textContent = files.length > 1
      ? `${files.length} fotoğraf seçildi`
      : (file?.name || "Fotoğraf seç");
    card.querySelector(".slot-cta-plus").textContent = file ? "✓" : "+";
    updateUpload();
    void prevalidate();
  });
  byId(required ? "photo-slots" : "extra-photos").append(card);
}

function select(group, id) {
  for (const action of byId(group).children) action.setAttribute("aria-pressed", String(action.dataset.value === id));
}

function showCamera(id) {
  activeCameraPreset = id;
  poseSetAt = performance.now();
  if (rearCameras.has(id)) setNoseFocus(false);
  viewer?.setPose(id);
  select("cameras", id);
  byId("angle-readout").textContent = cameraNames[id] || "Serbest açı";
}

function setNoseFocus(active) {
  viewer?.setNoseFocus(active);
  byId("nose-focus").setAttribute("aria-pressed", String(Boolean(viewer?.noseFocused)));
}

function setCameraLock(active) {
  cameraLocked = active;
  byId("camera-lock").setAttribute("aria-pressed", String(active));
}

// Left vertical camera rail with crisp head-angle icons
for (const [id, label] of Object.entries(cameraNames)) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "rail-btn";
  btn.dataset.value = id;
  btn.innerHTML = `<span class="rail-icon" aria-hidden="true">${railIconSvg(id)}</span><span>${label}</span>`;
  btn.addEventListener("click", () => showCamera(id));
  byId("cameras").append(btn);
}

// Top segmented comparison modes
for (const [id, label] of [["edit", "Düzenle"], ["split", "Yan yana"], ["wipe", "Perde"]]) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.dataset.value = id;
  btn.textContent = label;
  btn.addEventListener("click", () => setMode(id));
  byId("modes").append(btn);
}

function updateAxisGizmo({ x, y, z }) {
  const len = 21;
  const cx = 32, cy = 32;
  const setLine = (id, v) => {
    const el = byId(id);
    if (!el) return;
    el.setAttribute("x2", (cx + v.x * len).toFixed(1));
    el.setAttribute("y2", (cy - v.y * len).toFixed(1));
  };
  setLine("axis-x", x);
  setLine("axis-y", y);
  setLine("axis-z", z);
  if (performance.now() - poseSetAt > 420) {
    byId("angle-readout").textContent = "Serbest açı";
    select("cameras", "");
  }
}

function setMode(id) {
  mode = id;
  viewer.mode = mode;
  byId("before-label").hidden = mode === "edit";
  byId("after-label").hidden = false;
  byId("wipe-control").hidden = mode !== "wipe";
  byId("wipe-line").hidden = mode !== "wipe";
  select("modes", id);
  viewer.render();
}

function setWipe(percent) {
  byId("wipe").value = percent;
  viewer.wipe = percent / 100;
  byId("wipe-line").style.left = percent + "%";
  viewer.render();
}
byId("wipe").addEventListener("input", (event) => setWipe(Number(event.target.value)));
const handle = byId("wipe-line").firstElementChild;
handle.addEventListener("pointerdown", (event) => {
  viewer.controls.enabled = false;
  handle.setPointerCapture(event.pointerId);
});
handle.addEventListener("pointermove", (event) => {
  if (!handle.hasPointerCapture(event.pointerId)) return;
  const box = byId("viewport").getBoundingClientRect();
  setWipe(Math.round(Math.min(100, Math.max(0, 100 * (event.clientX - box.left) / box.width))));
});
handle.addEventListener("lostpointercapture", () => { viewer.controls.enabled = true; });

byId("recenter").addEventListener("click", () => {
  setNoseFocus(false);
  showCamera("front");
});
byId("nose-focus").addEventListener("click", () => {
  if (!viewer?.noseTarget) return;
  const active = !viewer.noseFocused;
  const angle = byId("cameras").querySelector('[aria-pressed="true"]')?.dataset.value;
  if (active && rearCameras.has(angle)) {
    viewer.setPose("front", false);
    select("cameras", "front");
  }
  setNoseFocus(active);
});
byId("camera-lock").addEventListener("click", () => setCameraLock(!cameraLocked));
byId("zoom-in").addEventListener("click", () => viewer?.zoomBy(0.84));
byId("zoom-out").addEventListener("click", () => viewer?.zoomBy(1.18));

const fsBtn = byId("fullscreen-btn");
fsBtn.addEventListener("click", async () => {
  const stage = byId("viewer-stage");
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await stage.requestFullscreen();
  } catch { /* ignore unsupported */ }
});
document.addEventListener("fullscreenchange", () => {
  fsBtn.setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
  viewer?.render();
});

// Export dropdown menu
const exportTrigger = byId("export-trigger");
const exportMenu = byId("export-menu");
function closeExportMenu() {
  exportMenu.hidden = true;
  exportTrigger.setAttribute("aria-expanded", "false");
}
exportTrigger.addEventListener("click", (event) => {
  event.stopPropagation();
  const next = exportMenu.hidden;
  exportMenu.hidden = !next;
  exportTrigger.setAttribute("aria-expanded", String(next));
});
document.addEventListener("click", (event) => {
  if (!exportMenu.hidden && !exportMenu.contains(event.target) && event.target !== exportTrigger) closeExportMenu();
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeExportMenu(); });

function refreshDiagnostics() {
  byId("legend").hidden = viewer.appearance !== "heat";
  byId("max-difference").textContent = `Maks. fark: ${formatValue(viewer.maxDifference, "mm")} · Tahmini ölçek`;
  const table = byId("measurements");
  table.hidden = !viewer.showMeasurements || viewer.beforeMeasures.length === 0;
  table.querySelector("tbody").replaceChildren(...viewer.beforeMeasures.map((before, index) => {
    const after = viewer.afterMeasures[index];
    const row = document.createElement("tr");
    for (const value of [before.name, formatValue(before.value, before.unit === "°" ? "deg" : "mm"),
      formatValue(after.value, after.unit === "°" ? "deg" : "mm"),
      formatValue(after.value - before.value, after.unit === "°" ? "deg" : "mm")]) {
      row.append(Object.assign(document.createElement("td"), { textContent: value }));
    }
    return row;
  }));
}

for (const appearance of ["clay", "heat"]) byId(appearance).addEventListener("click", () => {
  viewer.setAppearance(viewer.appearance === appearance ? "texture" : appearance);
  for (const m of ["clay", "heat"]) byId(m).setAttribute("aria-pressed", String(viewer.appearance === m));
  byId("clay").querySelector("span").textContent = viewer.appearance === "clay" ? "Doku" : "Geometri";
  refreshDiagnostics();
});
byId("measure").addEventListener("click", () => {
  viewer.showMeasurements = !viewer.showMeasurements;
  byId("measure").setAttribute("aria-pressed", String(viewer.showMeasurements));
  viewer.updateDiagnostics();
  viewer.render();
  refreshDiagnostics();
});
byId("contrast-toggle")?.addEventListener("click", () => applyContrast(!contrastOn));
document.querySelectorAll(".bg-swatch").forEach((btn) => {
  btn.addEventListener("click", () => applyViewportBackground(btn.dataset.bg, btn.dataset.color));
});
byId("bg-custom")?.addEventListener("input", (event) => applyViewportBackground("custom", event.target.value));

function formatValue(value, unit, showPlus = false) {
  const number = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 }).format(value);
  const sign = showPlus && value > 0 ? "+" : "";
  return sign + number + (unit === "deg" ? "°" : unit === "%" ? "%" : " mm");
}

function updateSliderTrack(input, tool) {
  const val = Number(input.value);
  const span = tool.max - tool.min;
  const zeroPct = ((0 - tool.min) / span) * 100;
  const curPct = ((val - tool.min) / span) * 100;
  const lo = Math.min(zeroPct, curPct);
  const hi = Math.max(zeroPct, curPct);
  input.style.setProperty("--lo", `${lo}%`);
  input.style.setProperty("--hi", `${hi}%`);
  input.style.setProperty("--zero", `${zeroPct}%`);
}

function refreshSliders() {
  let changed = 0;
  for (const [id, { input, output, row }] of Object.entries(sliders)) {
    const val = values[id];
    input.value = val;
    output.value = formatValue(val, tools[id].unit, true);
    updateSliderTrack(input, tools[id]);
    const active = Math.abs(val) > 1e-6;
    if (active) changed += 1;
    row.classList.toggle("is-edited", active);
  }
  const pill = byId("change-count");
  pill.textContent = `${changed} değişiklik`;
  pill.classList.toggle("has-changes", changed > 0);
  byId("undo").disabled = history.length === 0;
  byId("redo").disabled = future.length === 0;
  byId("reset").disabled = changed === 0;
}

function apply(valuesToApply, remember = false, changedTool) {
  let msg = "";
  if (!viewer.setValues(valuesToApply)) {
    if (!changedTool) {
      byId("edit-status").textContent = "Bu ayar birleşimi burun yüzeyini fazla sıkıştırıyor veya geriyor. Son geçerli değerler korundu.";
      refreshSliders();
      return false;
    }
    const limit = bestToolValue(values[changedTool], valuesToApply[changedTool], 0.1, (candidate) =>
      viewer.validPositions({ ...valuesToApply, [changedTool]: candidate }) !== null);
    valuesToApply = { ...valuesToApply, [changedTool]: limit };
    if (limit !== values[changedTool]) viewer.setValues(valuesToApply);
    msg = `Doku gerilmesini sınırlamak için ${formatValue(limit, tools[changedTool].unit)} uygulandı.`;
  }
  byId("edit-status").textContent = msg;
  if (remember) {
    history.push(committed);
    future.length = 0;
  }
  values = valuesToApply;
  if (remember) committed = values;
  refreshSliders();
  refreshDiagnostics();
  return true;
}

for (const [id, tool] of Object.entries(tools)) {
  const row = document.createElement("label");
  row.className = "slider";
  const minTxt = formatValue(tool.min, tool.unit, false);
  const maxTxt = formatValue(tool.max, tool.unit, true);
  row.innerHTML = `<span class="slider-label"><span>${toolNames[id]}</span><output></output></span>
    <input type="range" min="${tool.min}" max="${tool.max}" step="0.1" value="0">
    <span class="slider-bounds"><span>${minTxt}</span><span>${maxTxt}</span></span>`;
  const input = row.querySelector("input");
  input.setAttribute("aria-label", toolNames[id]);
  sliders[id] = { input, output: row.querySelector("output"), row };
  const referenceView = () => { if (!cameraLocked && activeCameraPreset !== tool.camera) showCamera(tool.camera); };
  row.addEventListener("focusin", referenceView);
  row.addEventListener("pointerdown", referenceView);
  input.addEventListener("input", () => apply({ ...values, [id]: Number(input.value) }, false, id));
  input.addEventListener("change", () => {
    if (values[id] !== committed[id]) {
      history.push(committed);
      future.length = 0;
    }
    committed = values;
    refreshSliders();
  });
  byId(tool.tier === "extra" ? "extra-sliders" : "sliders").append(row);
}

byId("undo").addEventListener("click", () => {
  const previous = history.pop();
  if (!previous) return;
  future.push(committed);
  if (apply(previous)) committed = previous;
});
byId("redo").addEventListener("click", () => {
  const next = future.pop();
  if (!next) return;
  history.push(committed);
  if (apply(next)) committed = next;
});
byId("reset").addEventListener("click", () => apply(zeroValues(), true));

async function openModel(manifestURL) {
  const manifest = await (await request(manifestURL)).json();
  const [bytes, regions] = await Promise.all([
    request(new URL(manifest.model_url, new URL(manifestURL, location.origin))).then((response) => response.arrayBuffer()),
    request(new URL(manifest.regions_url, new URL(manifestURL, location.origin))).then((response) => response.json()),
  ]);
  const workspace = byId("workspace");
  byId("intake").hidden = true;
  workspace.inert = true;
  workspace.hidden = false;
  try {
    viewer ??= new Viewer(byId("canvas"), { onCameraChange: updateAxisGizmo });
    await viewer.load(bytes, manifest, regions);
    applyViewportBackground(selectedBg.preset, selectedBg.hex);
    applyContrast(contrastOn);
  } catch (error) {
    workspace.hidden = true;
    byId("intake").hidden = false;
    throw error;
  }
  glbBytes = bytes;
  model = manifest;
  setStepper("studio");
  byId("synth-badge").hidden = !manifest.synthetic;
  byId("nose-focus").disabled = !viewer.noseTarget;
  setNoseFocus(false);
  setCameraLock(false);
  for (const [id, control] of Object.entries(sliders)) control.input.disabled = !regions.regions[id];
  byId("extra-tools").hidden = !Object.keys(regions.regions).some((id) => tools[id]?.tier === "extra");
  history.length = 0;
  future.length = 0;
  values = zeroValues();
  committed = values;
  refreshSliders();
  viewer.updateDiagnostics();
  byId("clay").querySelector("span").textContent = "Geometri";
  for (const id of ["clay", "heat", "measure"]) byId(id).setAttribute("aria-pressed", "false");
  byId("measure").disabled = viewer.beforeMeasures.length === 0;
  refreshDiagnostics();
  byId("edit-status").textContent = "";
  setMode("edit");
  showCamera("front");
  workspace.inert = false;
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  const elapsed = started ? ` · Süre: ${((performance.now() - started) / 1000).toFixed(1).replace(".", ",")} sn` : "";
  const gpuTag = !manifest.synthetic && manifest.fit_device === "cuda" ? " · RTX CUDA" : "";
  const videoTag = manifest.video_fusion?.used ? ` · Video: ${manifest.video_fusion.frames_used} kare` : "";
  byId("model-info").textContent = (manifest.synthetic ? "Sentetik örnek" : "Düzenlemeye hazır") + gpuTag + elapsed + videoTag;
  byId("model-info").classList.toggle("synthetic", manifest.synthetic);
  const rear = byId("rear-coverage");
  const fraction = manifest.coverage?.rear_scalp_observed_fraction;
  const viewNames = {
    right90: "Sağ 90°", left90: "Sol 90°", bottom: "Alt",
    right135: "Sağ arka", left135: "Sol arka", back: "Arka",
    extra_1: "Ek 1", extra_2: "Ek 2", extra_3: "Ek 3",
  };
  const used = Object.keys(viewNames).filter((slot) => (manifest.coverage?.view_texels?.[slot] || 0) > 0);
  rear.hidden = !Number.isFinite(fraction) && used.length === 0;
  const parts = [];
  if (used.length) parts.push(`Ek açılar: ${used.map((slot) => viewNames[slot]).join(", ")}`);
  if (Number.isFinite(fraction)) parts.push(`Arka saç %${Math.round(fraction * 100)}`);
  rear.textContent = parts.join(" · ");
  byId("scale").textContent = manifest.scale.absolute_verified
    ? "Fiziksel ölçek doğrulandı."
    : "Model birimleri temsili · Fiziksel ölçek doğrulanmadı.";
  byId("warnings").replaceChildren(...manifest.quality_warnings
    .filter((item) => !manifest.synthetic || !item.startsWith("SYNTHETIC"))
    .map((item) => Object.assign(document.createElement("li"), { textContent: item })));
  byId("warnings").hidden = byId("warnings").childElementCount === 0;
}

async function poll(job) {
  const url = `/api/jobs/${job.job_id}`;
  activeJob = url;
  const prog = byId("job-progress");
  const progBar = byId("job-progress-bar");
  prog.hidden = false;
  progBar.style.width = "10%";
  updateUpload();
  let stage = "validate";
  timer = setInterval(() => {
    const seconds = ((performance.now() - started) / 1000).toFixed(0);
    message(`${stageNames[stage] || "İşlem sürüyor"} · ${seconds} sn`);
  }, 300);
  try {
    while (true) {
      await new Promise((resolve) => setTimeout(resolve, 450));
      const current = await (await request(url)).json();
      stage = current.stage;
      const idx = Math.max(0, stageOrder.indexOf(stage));
      progBar.style.width = `${Math.min(95, 14 + idx * 16)}%`;
      if (current.status === "done") {
        progBar.style.width = "100%";
        shownJob = url;
        try {
          await openModel(current.manifest_url);
        } catch (error) {
          await request(url, { method: "DELETE" }).catch(() => {});
          shownJob = undefined;
          throw error;
        }
        return;
      }
      if (current.status === "failed" || current.status === "cancelled") {
        await request(url, { method: "DELETE" }).catch(() => {});
        throw new Error(current.error?.message || "İşlem iptal edildi.");
      }
    }
  } finally {
    clearInterval(timer);
    prog.hidden = true;
    activeJob = undefined;
    updateUpload();
  }
}

byId("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!ready || busy) return;
  const form = buildUploadForm();
  busy = true;
  started = performance.now();
  updateUpload();
  message("Fotoğraflar yükleniyor…");
  try {
    await poll(await (await request("/api/jobs", { method: "POST", body: form })).json());
    byId("upload").reset();
    Object.values(inputs).forEach((input) => input.dispatchEvent(new Event("change")));
    const vn = byId("video-name");
    if (vn) vn.textContent = "MP4 / MOV / WEBM seçin";
  } catch (error) {
    message(describeError(error), true);
  } finally {
    busy = false;
    updateUpload();
  }
});

byId("cancel").addEventListener("click", async () => {
  if (!activeJob) return;
  await request(activeJob, { method: "DELETE" }).catch((error) => message(describeError(error), true));
});
byId("demo").addEventListener("click", async () => {
  busy = true;
  started = performance.now();
  message("Sentetik örnek açılıyor…");
  updateUpload();
  try {
    await openModel("/api/demo/manifest.json");
  } catch (error) {
    message(describeError(error), true);
  } finally {
    busy = false;
    updateUpload();
  }
});

byId("new-model").addEventListener("click", () => {
  closeExportMenu();
  if (shownJob) request(shownJob, { method: "DELETE" }).catch(() => {});
  shownJob = model = glbBytes = undefined;
  viewer?.clear();
  byId("workspace").hidden = true;
  byId("intake").hidden = false;
  setStepper("intake");
  message("");
});

function download(bytes, type, name) {
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

byId("export-model").addEventListener("click", () => {
  closeExportMenu();
  download(glbBytes, "model/gltf-binary", "original.glb");
});
byId("export-poster").addEventListener("click", async () => {
  closeExportMenu();
  const changes = Object.entries(values).filter(([, value]) => value)
    .map(([id, value]) => toolNames[id] + " " + formatValue(value, tools[id].unit, true));
  const rows = [changes.join("  ·  ") || "Uygulanan değişiklik yok"];
  rows.push(...viewer.beforeMeasures.map((before, i) => {
    const after = viewer.afterMeasures[i];
    const fmt = (value) => formatValue(value, before.unit === "°" ? "deg" : "mm");
    return `${before.name}    ${fmt(before.value)} → ${fmt(after.value)}    Δ ${fmt(after.value - before.value)}`;
  }));
  const poster = await viewer.poster(rows);
  if (poster) download(poster, "image/png", "noselab-pafta.png");
  else byId("edit-status").textContent = "PNG pafta oluşturulamadı.";
});
byId("export-edits").addEventListener("click", () => {
  closeExportMenu();
  download(JSON.stringify({
    schema_version: "1.0", topology_id: model.topology_id, applied: values,
  }, null, 2), "application/json", "changes.json");
});
byId("import-edits").addEventListener("change", async (event) => {
  closeExportMenu();
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 16384) throw new Error("Düzenleme JSON’u çok büyük.");
    apply(readChanges(JSON.parse(await file.text()), model.topology_id), true);
  } catch (error) {
    byId("edit-status").textContent = error.message;
  } finally {
    event.target.value = "";
  }
});

try {
  const health = await (await request("/api/health")).json();
  ready = health.backend_ready && !health.synthetic;
  byId("connection").textContent = ready
    ? (health.device === "cuda" ? "RTX CUDA · Hazır" : "Yerel motor hazır")
    : "Yerel demo";
  byId("connection").parentElement.classList.add(ready ? "online" : "limited");
  if (!ready) message(health.error?.message || "Sentetik örneği açarak düzenleyiciyi deneyebilirsiniz.");
} catch (error) {
  byId("connection").textContent = "Servis erişilemiyor";
  message(describeError(error), true);
}
updateUpload();
