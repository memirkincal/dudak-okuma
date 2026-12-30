"use strict";

const byId = id => document.getElementById(id);

// ---- FuseButton ve LatticeLoader (React Bits bileşenlerinin React'siz uyarlaması) ----
const SVG = (path, extra = "") => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"${extra}>${path}</svg>`;

// Basınca geri sayım başlar; süre dolana kadar "Vazgeç" (ya da Esc) işlemi iptal eder.
function createFuseButton(target, {label, undoLabel, undoWindow = 2000, onCommit}) {
  const root = document.createElement("span");
  root.className = "fuse-button";
  root.tabIndex = -1;
  root.dataset.phase = "idle";
  root.innerHTML = `
    <button type="button" id="${target.id}" class="fuse-button__face fuse-button__idle">
      <span class="fuse-button__icon" aria-hidden="true">${SVG('<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>')}</span>
      <span class="fuse-button__label">${label}</span>
    </button>
    <button type="button" class="fuse-button__face fuse-button__undo" aria-keyshortcuts="Escape" inert>
      <span class="fuse-button__timer" aria-hidden="true">
        <svg class="fuse-button__dial" viewBox="0 0 24 24" fill="none" stroke-width="2">
          <circle cx="12" cy="12" r="10" stroke="currentColor" opacity=".16"/>
          <circle class="fuse-button__burn" cx="12" cy="12" r="10" pathLength="1" stroke="currentColor" stroke-linecap="round" stroke-dasharray="1"/>
        </svg>
        <span class="fuse-button__seconds"></span>
      </span>
      ${undoLabel}
    </button>
    <span class="fuse-button__status" role="status" aria-live="polite"></span>`;
  target.replaceWith(root);
  const [idle, undo] = root.querySelectorAll("button");
  const burn = root.querySelector(".fuse-button__burn"), seconds = root.querySelector(".fuse-button__seconds");
  const status = root.querySelector(".fuse-button__status");
  let animation = null, ticker = null, canHoverPause = false;

  const go = phase => {
    const hadFocus = root.contains(document.activeElement);
    root.dataset.phase = phase;
    idle.inert = phase !== "idle";
    undo.inert = phase !== "armed";
    status.textContent = phase === "armed" ? `Vazgeçmek için ${undoWindow / 1000} saniye içinde Esc tuşuna bas.` : "";
    if (phase === "armed") undo.focus({preventScroll: true});
    else if (hadFocus) idle.focus({preventScroll: true});
  };
  const stop = () => {
    clearInterval(ticker);
    if (animation) animation.onfinish = null;
    animation?.cancel();
    animation = null;
  };
  const tick = () => {
    seconds.textContent = Math.max(1, Math.ceil((undoWindow - Number(animation?.currentTime ?? 0)) / 1000));
  };
  idle.addEventListener("click", () => {
    if (idle.disabled || root.dataset.phase !== "idle") return;
    canHoverPause = false;
    animation = burn.animate([{strokeDashoffset: 0}, {strokeDashoffset: -1}],
      {duration: undoWindow, easing: "linear", fill: "forwards"});
    animation.onfinish = () => { stop(); go("idle"); onCommit(); };
    ticker = setInterval(tick, 100);
    tick();
    go("armed");
  });
  const cancel = () => {
    if (root.dataset.phase !== "armed") return;
    stop();
    go("idle");
  };
  undo.addEventListener("click", cancel);
  root.addEventListener("keydown", event => {
    if (event.key === "Escape" && root.dataset.phase === "armed") {
      event.preventDefault();
      cancel();
    }
  });
  // Fareyle ayrılıp geri gelince geri sayım bekler.
  root.addEventListener("pointerleave", event => {
    delete root.dataset.pressed;
    if (event.pointerType !== "mouse") return;
    canHoverPause = true;
    animation?.play();
  });
  root.addEventListener("pointerenter", event => {
    if (event.pointerType === "mouse" && canHoverPause) animation?.pause();
  });
  root.addEventListener("pointerdown", event => { if (event.button === 0 && !idle.disabled) root.dataset.pressed = ""; });
  root.addEventListener("pointerup", () => { delete root.dataset.pressed; });
  return {button: idle, setLabel: text => { root.querySelector(".fuse-button__label").textContent = text; }};
}

// 3x3 "orbit" ızgarası: çalışırken döner, bitince tik, hata olunca çarpı olur.
function createLatticeLoader(host, {label, doneLabel, errorLabel, cellSize = 9, gap = 3, step = 90}) {
  const cells = [0, 1, 2, 7, null, 3, 6, 5, 4], delay = step * 1.2, cycle = Math.round(8 * delay);
  const marks = {done: [2, 3, 5, 7], error: [0, 2, 4, 6, 8]};
  host.className = "lattice-loader";
  host.setAttribute("role", "status");
  host.style.cssText = `--ll-cell:${cellSize}px;--ll-gap:${gap}px;--ll-cycle:${cycle}ms`;
  const run = cells.map(unit => unit === null ? '<span class="lattice-loader__cell" data-hole></span>' :
    `<span class="lattice-loader__cell" style="animation-delay:${Math.round(unit * delay) - cycle * 2}ms"></span>`).join("");
  host.innerHTML = `
    <span class="lattice-loader__grid" aria-hidden="true">
      <span class="lattice-loader__layer lattice-loader__run">${run}</span>
      <span class="lattice-loader__layer lattice-loader__mark">${'<span class="lattice-loader__cell"></span>'.repeat(9)}</span>
    </span>
    <span class="lattice-loader__label"></span>
    <span class="lattice-loader__timer" aria-hidden="true"></span>`;
  const text = host.querySelector(".lattice-loader__label"), timer = host.querySelector(".lattice-loader__timer");
  const mark = [...host.querySelectorAll(".lattice-loader__mark > span")];
  let interval = null, started = 0;
  const paint = () => { timer.textContent = ((performance.now() - started) / 1000).toFixed(1) + " sn"; };
  const set = (status, message) => {
    host.dataset.status = status;
    text.textContent = message;
    mark.forEach((cell, index) => cell.toggleAttribute("data-on", Boolean(marks[status]?.includes(index))));
  };
  const finish = (status, message) => { clearInterval(interval); paint(); set(status, message); };
  return {
    start() {
      clearInterval(interval);
      host.hidden = false;
      started = performance.now();
      paint();
      interval = setInterval(paint, 100);
      set("working", label);
    },
    done: () => finish("done", doneLabel),
    error: () => finish("error", errorLabel),
    hide() { clearInterval(interval); host.hidden = true; },
  };
}
// ---- bileşenlerin sonu ----

const fuse = createFuseButton(byId("run"), {label: "İncele", undoLabel: "Vazgeç",
  onCommit: () => byId("test").requestSubmit()});
const loader = createLatticeLoader(byId("loader"),
  {label: "Model inceliyor", doneLabel: "Tamamlandı", errorLabel: "Başarısız"});
const example = byId("example"), file = byId("file"), mode = byId("mode");
const video = byId("video"), status = byId("status"), results = byId("results");
const button = byId("run"), hint = byId("hint");
const recordButton = byId("record"), stopButton = byId("stop"), cameraStatus = byId("camera-status");
const form = byId("test"), startField = byId("start"), endField = byId("end");

const timeline = byId("timeline"), segment = byId("segment");
const chips = [...document.querySelectorAll("[data-ornek]")];
// Hazır susturulmuş örneklerde kayıtlardan bilinen sözcükler.
const REFERENCE = {"multivsr-S08_01": "masa", "multivsr-S08_02": "kasa", "multivsr-S08_07": "masa", "multivsr-S08_09": "kalem", "multivsr-S08_03": "kalem", "multivsr-S08_11": "kaza", "multivsr-S08_05": "kaza", "multivsr-S01_kalem_02": "kalem", "S04_masa_01": "masa"};
const TARGETS = ["masa", "kasa", "kalem"];

let config, objectUrl, recorded, camera, openingCamera = false, pending = false;
const canRecord = Boolean(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
const needsWindow = () => ["tr-vsr", "tr-fusion"].includes(mode.value);
const needsInterval = () => needsWindow() || (mode.value === "tr-multivsr" &&
  (startField.value !== "" || endField.value !== ""));
const activeSource = () => recorded || file.files[0];

const picked = name => document.querySelector(`input[name="${name}"]:checked`).value;
for (const input of document.querySelectorAll('input[name="model"], input[name="ses"]')) {
  input.addEventListener("change", () => {
    video.muted = picked("ses") === "kapali";
    clearResults();
    update();
  });
}

function currentExample() {
  return config?.ornekler.find(item => item.id === example.value);
}

function update() {
  const item = currentExample();
  const comparison = mode.value === "tr-compare";
  const blocked = openingCamera || Boolean(camera) || pending;
  example.disabled = file.disabled = mode.disabled = startField.disabled = endField.disabled = blocked;
  byId("time-fields").hidden = !needsWindow() && mode.value !== "tr-multivsr";
  for (const chip of chips) {
    chip.disabled = blocked || !config?.ornekler.some(entry => entry.id === chip.dataset.ornek);
    chip.setAttribute("aria-pressed", String(example.value === chip.dataset.ornek));
  }
  drawSegment();
  startField.required = endField.required = needsInterval();
  recordButton.disabled = !canRecord || !config?.turkce_ses || blocked;
  for (const input of document.querySelectorAll('input[name="model"], input[name="ses"]')) input.disabled = blocked;
  stopButton.hidden = !camera;
  stopButton.disabled = !camera || camera.recorder.state !== "recording";
  button.disabled = !config || blocked || mode.selectedOptions[0].disabled ||
    (!item && !activeSource()) || (comparison && !item?.karsilastirma);
  fuse.setLabel(mode.value === "tr-multivsr" ? "İncele" :
    ["tr-asr", "tr-guided"].includes(mode.value) ? "Yazıya dök" : "İncelemeyi çalıştır");
  if (mode.value === "tr-multivsr" && Number(endField.value) - Number(startField.value) > 1500) {
    hint.textContent = "Aralık çok geniş. Yalnız tek kelimeyi işaretle (yaklaşık 0,3–0,6 saniye).";
  } else if (comparison) {
    hint.textContent = "Susturulmuş eşi bulunan bir proje örneği seç.";
  } else if (mode.value === "tr-multivsr") {
    hint.textContent = "";
  } else if (needsWindow()) {
    hint.textContent = "Yaklaşık kelime aralığını gir. Görsel model masa, kasa ve kalem hedeflerini değerlendirir.";
  } else {
    hint.textContent = mode.value === "tr-guided"
      ? "Dudak hareketi konuşma zamanını belirlemeye yardım eder. Kelimeler sesten çözülür."
      : "Whisper videonun sesinden Türkçe metin üretir.";
  }
}

function drawSegment() {
  const total = video.duration * 1000, first = Number(startField.value), last = Number(endField.value);
  const show = Number.isFinite(total) && total > 0 && endField.value !== "" && last > first;
  segment.hidden = !show;
  if (!show) return;
  const length = document.createElement("span");
  length.textContent = ((last - first) / 1000).toLocaleString("tr-TR", {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " sn";
  segment.replaceChildren(length);
  segment.style.left = Math.min(100, first / total * 100) + "%";
  segment.style.width = Math.min(100 - first / total * 100, (last - first) / total * 100) + "%";
}

function clearResults() {
  loader.hide();
  results.replaceChildren();
  status.classList.remove("error");
  status.textContent = "Sonuçlar burada görünecek. İlk çalıştırma 40 saniyeyi geçebilir.";
}

function preview() {
  clearResults();
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  video.srcObject = null;
  video.muted = picked("ses") === "kapali";
  video.controls = true;
  const item = currentExample();
  const source = activeSource();
  let description = "";
  if (item) {
    video.src = "/api/video?ornek=" + encodeURIComponent(item.id);
    description = item.etiket;
    if (item.aralik) {
      [startField.value, endField.value] = item.aralik;
      description += " · hedef aralığı " + item.aralik.join("–") + " ms";
    }
  } else if (source) {
    objectUrl = URL.createObjectURL(source);
    video.src = objectUrl;
    description = source.name;
  } else {
    video.removeAttribute("src");
    video.load();
  }
  video.hidden = !description;
  byId("empty").hidden = Boolean(description);
  byId("clip").textContent = description;
  update();
}

example.addEventListener("change", () => {
  recorded = null;
  file.value = "";
  startField.value = endField.value = "";
  const item = currentExample();
  if ((item?.id.startsWith("multivsr-") || item?.id === "S04_masa_01") && config.multivsr) mode.value = "tr-multivsr";
  else if (item?.id.startsWith("S08_") && config.turkce_birlesim) mode.value = "tr-fusion";
  else mode.value = item?.karsilastirma ? "tr-compare" : "tr-asr";
  preview();
});
file.addEventListener("change", () => {
  if (!file.files.length) return;
  example.value = "";
  recorded = null;
  startField.value = endField.value = "";
  mode.value = config.multivsr ? "tr-multivsr" : "tr-asr";
  preview();
});
mode.addEventListener("change", update);
startField.addEventListener("input", update);
endField.addEventListener("input", update);

function cameraNotice(message, error = false) {
  cameraStatus.textContent = message;
  cameraStatus.classList.toggle("error", error);
}

function releaseCamera(stream) {
  stream?.getTracks().forEach(track => track.stop());
}

function endRecording(session) {
  releaseCamera(session.stream);
  if (camera !== session) return;
  camera = null;
  if (session.error) {
    preview();
    cameraNotice(session.error, true);
    return;
  }
  const kind = session.recorder.mimeType || session.parts[0]?.type || "video/webm";
  const extension = kind.startsWith("video/mp4") ? "mp4" : "webm";
  const clip = new File(session.parts, "Kamera kaydı." + extension, {type: kind});
  if (!clip.size || clip.size > config.en_fazla_bayt) {
    preview();
    cameraNotice("Kayıt boş veya çok büyük. Daha kısa bir kayıt dene.", true);
    return;
  }
  recorded = clip;
  preview();
  cameraNotice("Kayıt hazır. Kelimeyi söylediğin yeri çubukta işaretleyip İncele'ye bas.");
}

recordButton.addEventListener("click", async () => {
  if (recordButton.disabled) return;
  openingCamera = true;
  cameraNotice("Kamera ve mikrofon hazırlanıyor.");
  update();
  let stream;
  try {
    const silent = picked("ses") === "kapali";
    stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 960}}, audio: !silent});
    const type = [silent ? "video/webm;codecs=vp8" : "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"]
      .find(candidate => MediaRecorder.isTypeSupported(candidate));
    const recorder = new MediaRecorder(stream, {videoBitsPerSecond: 1_400_000, ...(type ? {mimeType: type} : {})});
    const session = {stream, recorder, parts: [], size: 0, error: ""};
    recorder.addEventListener("dataavailable", ({data}) => {
      if (!data.size || session.error) return;
      session.size += data.size;
      if (session.size > config.en_fazla_bayt) {
        session.error = "Kayıt 100 MB sınırına ulaştı. Daha kısa bir kayıt dene.";
        if (recorder.state === "recording") recorder.stop();
        return;
      }
      session.parts.push(data);
    });
    recorder.addEventListener("error", () => {
      session.error = "Kamera kaydı sırasında bir hata oluştu.";
      endRecording(session);
    });
    recorder.addEventListener("stop", () => endRecording(session));
    recorder.start(1000);
    camera = session;
    example.value = file.value = "";
    recorded = null;
    startField.value = endField.value = "";
    mode.value = config.multivsr ? "tr-multivsr" : "tr-asr";
    clearResults();
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    video.removeAttribute("src");
    video.srcObject = stream;
    video.muted = true;
    video.controls = false;
    video.hidden = false;
    byId("empty").hidden = true;
    byId("clip").textContent = "";
    void video.play().catch(() => {});
    cameraNotice("Kayıt sürüyor.");
  } catch (error) {
    releaseCamera(stream);
    const denied = error.name === "NotAllowedError";
    cameraNotice(denied ? "Kayıt için tarayıcıdan kamera ve mikrofon izni ver." :
      "Kamera veya mikrofon açılamadı. Video yükleyerek devam edebilirsin.", true);
  } finally {
    openingCamera = false;
    update();
  }
});
stopButton.addEventListener("click", () => {
  if (camera?.recorder.state === "recording") {
    camera.recorder.stop();
    cameraNotice("Kayıt kapatılıyor.");
    update();
  }
});
window.addEventListener("pagehide", () => releaseCamera(camera?.stream));

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function card(title, value) {
  const node = element("article", "", "result");
  node.append(element("h3", title), element("p", value || "Metin çıkmadı."));
  results.append(node);
}

function showResults(data, used, item) {
  if (used !== "tr-multivsr") {
    for (const [label, value] of Object.entries(data)) card(label, value);
    return;
  }
  const visual = data["MultiVSR görsel adayları"], audio = data["Türkçe ses dökümü"];
  const note = {acik: "", aralik: " · aralık susturuldu", kapali: " · ses kapalı"}[picked("ses")];
  const decision = data["Eşik sonrası hedef kararı"];
  const truth = item && REFERENCE[item.id];
  const correct = truth && decision === (TARGETS.includes(truth) ? truth : "hedef yok");
  if (visual !== undefined) {
    const box = element("div", "", "decision");
    box.dataset.state = truth && !correct ? "warn" : (!decision || decision === "hedef yok") ? "none" : "accepted";
    box.append(element("small", "SİSTEM KARARI (yalnız görüntüden)"),
      element("b", decision || "Karar yok"),
      element("span", !decision ? "Kabul/ret kararı için kelime aralığını işaretle." :
        decision === "hedef yok" ? "Doğrulama katmanı hedef kelime bildirmiyor." : "Görsel aday doğrulamadan geçti."));
    results.append(box);
  }
  const sent = data["Modele giden dosya"];
  if (sent !== undefined) card("Modele giden video (kanıt)", sent);
  if (audio !== undefined) card("A · Sesten döküm — Whisper Small" + note, audio);
  if (visual === undefined) return;
  card("B · Dudaktan aday — MultiVSR (Türkçe ince ayarlı)", visual);
  card("C · Kabul / ret — doğrulama katmanı", decision || "Çalışmadı (aralık girilmedi)");
  if (truth) card("Referans (yalnız hazır örneklerde)", truth + " · " +
    (correct ? "doğru" : TARGETS.includes(truth) ? "sistem bulamadı" : "yanlış alarm: benzer dudak hareketi sistemi yanıltıyor"));
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (button.disabled) return;
  const meta = new URLSearchParams({mod: mode.value});
  const item = currentExample();
  if (item) meta.set("ornek", item.id);
  meta.set("model", picked("model"));
  meta.set("ses", picked("ses"));
  if (needsInterval()) {
    meta.set("baslangic", startField.value);
    meta.set("bitis", endField.value);
  }
  pending = true;
  status.textContent = "";
  loader.start();
  status.classList.remove("error");
  results.replaceChildren();
  update();
  try {
    const answer = await fetch("/api/test?" + meta, {method: "POST", body: item ? null : activeSource()});
    const payload = await answer.json();
    if (!answer.ok) throw new Error(payload.hata);
    loader.done();
    showResults(payload.sonuclar, mode.value, item);
  } catch (error) {
    loader.error();
    status.classList.add("error");
    status.textContent = error.message || "Modele bağlanılamadı.";
  } finally {
    pending = false;
    update();
  }
});

for (const chip of chips) {
  chip.addEventListener("click", () => {
    example.value = chip.dataset.ornek;
    example.dispatchEvent(new Event("change"));
  });
}
for (const tab of document.querySelectorAll("[data-view]")) {
  tab.addEventListener("click", () => {
    for (const other of document.querySelectorAll("[data-view]")) {
      const active = other === tab;
      other.setAttribute("aria-pressed", String(active));
      byId(other.dataset.view).hidden = !active;
    }
  });
}
video.addEventListener("loadedmetadata", () => {
  if (video.duration === Infinity) {
    video.addEventListener("durationchange", function fix() {
      if (!Number.isFinite(video.duration)) return;
      video.removeEventListener("durationchange", fix);
      video.currentTime = 0;
      drawSegment();
    });
    video.currentTime = 1e9;
  }
  drawSegment();
});
let drag = null;
const timeAt = event => {
  const box = timeline.getBoundingClientRect();
  return Math.round(Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)) * video.duration * 1000);
};
// Kenardan tut: uzat/kısalt. Ortadan tut: kaydır. Boş yere tıkla: 350 ms'lik seçim koy. Sürükle: yeni seçim çiz.
const zoneAt = event => {
  if (segment.hidden) return "new";
  const box = segment.getBoundingClientRect();
  if (Math.abs(event.clientX - box.left) <= 12) return "start";
  if (Math.abs(event.clientX - box.right) <= 12) return "end";
  return event.clientX > box.left && event.clientX < box.right ? "move" : "new";
};
const setRange = (first, last, seek) => {
  startField.value = Math.round(first);
  endField.value = Math.round(last);
  video.pause();
  video.currentTime = seek / 1000;
  clearResults();
  update();
};
timeline.addEventListener("pointerdown", event => {
  if (startField.disabled || !Number.isFinite(video.duration)) return;
  drag = { zone: zoneAt(event), at: timeAt(event), x: event.clientX,
    first: Number(startField.value), last: Number(endField.value), moved: false };
  timeline.setPointerCapture(event.pointerId);
});
timeline.addEventListener("pointermove", event => {
  if (!drag) {
    const zone = zoneAt(event);
    timeline.style.cursor = zone === "new" ? "crosshair" : zone === "move" ? "grab" : "ew-resize";
    return;
  }
  if (!drag.moved && Math.abs(event.clientX - drag.x) < 4) return;
  drag.moved = true;
  const now = timeAt(event), total = video.duration * 1000;
  if (drag.zone === "start") {
    const first = Math.min(now, drag.last - 100);
    setRange(first, drag.last, first);
  } else if (drag.zone === "end") {
    const last = Math.max(now, drag.first + 100);
    setRange(drag.first, last, last);
  } else if (drag.zone === "move") {
    const width = drag.last - drag.first;
    const first = Math.min(total - width, Math.max(0, drag.first + now - drag.at));
    setRange(first, first + width, first);
  } else {
    setRange(Math.min(drag.at, now), Math.max(drag.at, now), now);
  }
});
timeline.addEventListener("pointerup", () => {
  if (drag && !drag.moved && drag.zone === "new") {
    const total = video.duration * 1000;
    const first = Math.min(Math.max(0, total - 350), Math.max(0, drag.at - 175));
    setRange(first, Math.min(total, first + 350), first);
  }
  drag = null;
});
timeline.addEventListener("pointercancel", () => { drag = null; });

const playhead = document.createElement("div");
playhead.id = "playhead";
timeline.append(playhead);
const playRange = document.createElement("button");
playRange.type = "button";
playRange.id = "play-range";
playRange.textContent = "▶ Seçili aralığı oynat";
timeline.after(playRange);
let stopAt = null;
const follow = () => {
  if (Number.isFinite(video.duration) && video.duration > 0) {
    playhead.style.left = video.currentTime / video.duration * 100 + "%";
  }
  // Önizleme, modele gidecek sesle aynı duyulsun.
  const sound = picked("ses"), now = video.currentTime * 1000;
  video.muted = Boolean(camera) || sound === "kapali" ||
    (sound === "aralik" && now >= Number(startField.value) && now <= Number(endField.value));
  if (stopAt !== null && video.currentTime >= stopAt) {
    video.pause();
    stopAt = null;
  }
  requestAnimationFrame(follow);
};
follow();
playRange.addEventListener("click", () => {
  if (!video.src || !(Number(endField.value) > Number(startField.value))) return;
  video.currentTime = Number(startField.value) / 1000;
  stopAt = Number(endField.value) / 1000;
  void video.play().catch(() => {});
});

// ---- Ses dalgası: çubukta videonun özgün sesi ----
const wave = document.createElement("canvas");
wave.id = "wave";
const waveNote = document.createElement("span");
waveNote.id = "wave-note";
timeline.prepend(wave, waveNote);
let audioData = null, waveSource = "";

function drawWave() {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(wave.clientWidth * ratio), height = Math.round(wave.clientHeight * ratio);
  if (!width || !height) return;
  wave.width = width;
  wave.height = height;
  if (!audioData) return;
  const {samples, rate, peak} = audioData;
  const seconds = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : samples.length / rate;
  const pen = wave.getContext("2d");
  pen.fillStyle = "#0b4a80";
  const bar = Math.max(1, Math.round(2 * ratio)), step = bar + Math.round(ratio);
  for (let x = 0; x < width; x += step) {
    const first = Math.floor(x / width * seconds * rate), last = Math.floor((x + step) / width * seconds * rate);
    let top = 0;
    for (let i = first; i < Math.min(last, samples.length); i++) top = Math.max(top, Math.abs(samples[i]));
    const size = Math.max(ratio, top / peak * height * .92);
    pen.fillRect(x, (height - size) / 2, bar, size);
  }
}

async function loadWave(source) {
  waveSource = source;
  audioData = null;
  waveNote.textContent = source ? "ses okunuyor…" : "";
  drawWave();
  if (!source) return;
  let context;
  try {
    context = new AudioContext();
    const decode = async url => {
      const answer = await fetch(url);
      if (!answer.ok) throw new Error("okunamadı");
      return context.decodeAudioData(await answer.arrayBuffer());
    };
    // Tarayıcının açamadığı biçimlerde (ör. ALAC) sesi sunucudan WAV olarak iste.
    const buffer = await decode(source).catch(error => {
      if (!source.includes("/api/video?")) throw error;
      return decode(source.replace("/api/video?", "/api/ses?"));
    });
    if (waveSource !== source) return;
    const samples = buffer.getChannelData(0);
    let peak = 0;
    for (const value of samples) peak = Math.max(peak, Math.abs(value));
    if (peak < .001) throw new Error("sessiz");
    audioData = {samples, rate: buffer.sampleRate, peak};
    waveNote.textContent = "videonun özgün sesi";
  } catch (error) {
    if (waveSource === source) waveNote.textContent = error.message === "sessiz" ? "bu videoda ses yok" : "ses dalgası okunamadı";
  } finally {
    context?.close();
  }
  drawWave();
}

video.addEventListener("loadeddata", () => loadWave(video.srcObject ? "" : video.currentSrc));
video.addEventListener("emptied", () => loadWave(""));
video.addEventListener("durationchange", drawWave);
new ResizeObserver(drawWave).observe(timeline);

(async () => {
  try {
    const response = await fetch("/api/durum");
    if (!response.ok) throw new Error("Model durumu okunamadı.");
    config = await response.json();
    for (const item of config.ornekler) if (item.id === "multivsr-S01_kalem_02") { item.aralik = [1900, 2680]; item.etiket = "S01_kalem_02 · sesi açık"; }
    for (const item of config.ornekler) if (item.id === "S04_masa_01") { item.etiket = "S04_masa_01 · sesi açık"; item.aralik = [680, 1050]; }
    for (const item of config.ornekler.filter(item => item.dil === "tr")) {
      example.add(new Option(item.etiket, item.id));
    }
    mode.querySelector('[value="tr-asr"]').disabled = !config.turkce_ses;
    mode.querySelector('[value="tr-guided"]').disabled = !config.turkce_zamanlama;
    mode.querySelector('[value="tr-multivsr"]').disabled = !config.multivsr;
    mode.querySelector('[value="tr-compare"]').disabled = !config.turkce_ses;
    mode.querySelector('[value="tr-vsr"]').disabled = !config.turkce_gorsel;
    mode.querySelector('[value="tr-vsr"]').textContent = "Türkçe · Görüntüyle hedef kelime incele";
    mode.querySelector('[value="tr-fusion"]').disabled = !config.turkce_birlesim;
    if (config.multivsr) mode.value = "tr-multivsr";
    if (!canRecord) cameraNotice("Bu tarayıcıda kamera kaydı kullanılamıyor. Video yükleyebilirsin.");
    else if (!config.turkce_ses) cameraNotice("Kamera dökümü için yerel Türkçe ses modeli gerekli.", true);
    update();
  } catch (error) {
    status.classList.add("error");
    status.textContent = error.message;
  }
})();

