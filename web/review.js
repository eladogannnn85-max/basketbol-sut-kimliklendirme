import { frameAt, seekTime, verifyClip, verifyTimeComparison } from "./review-data.js";
import { drawAngles, drawPanel, drawTimeComparison } from "./review-drawing.js";

const $ = (id) => document.getElementById(id);
const nav = [...document.querySelectorAll("[data-page]")];
const views = [...document.querySelectorAll("[data-view]")];
const modeButtons = [...document.querySelectorAll("[data-display]")];
const number = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 });
const distance = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 4 });
const options = new Map();
const player = $("sourceVideo");
const left = $("leftFrame");
const right = $("rightFrame");
const chart = $("angleChart");
const timingChart = $("timingChart");
const timingToggle = $("timingDemoToggle");
let timingDemo = null;
let timingDemoError = null;
const seek = $("reviewSeek");
let active = null;
let peer = null;
let mode = "overlay";
let index = 0;
let playing = false;
let animation = 0;
let videoFrame = 0;
let videoUrl = "";
let localClip = null;
let importNumber = 0;

function page() {
  const hash = location.hash;
  if (hash === "#benzer-sutlar") return "similar";
  if (["#results", "#workflow"].includes(hash)) return "experiments";
  return "review";
}

function route() {
  const current = page();
  if (current !== "review") pause();
  for (const view of views) view.hidden = view.dataset.view !== current;
  for (const item of nav) {
    if (item.dataset.page === current) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  renderTiming();
  render();
}

function visibleNotice(element, text) {
  if (element.textContent !== text) element.textContent = text;
  element.hidden = !text;
}

function formatTime(ms) {
  const seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}.${Math.floor(ms % 1000 / 100)}`;
}

function useVideo() {
  return active?.kind === "local";
}

function refreshMode() {
  $("exitComparison").hidden = !peer;
  modeButtons[0].parentElement.hidden = Boolean(peer);
  for (const button of modeButtons) {
    const kind = button.dataset.display;
    button.disabled = !active || Boolean(peer) ||
      (kind === "dual" && !active.models?.yolo) ||
      (kind === "processed" && !active.processed);
    button.setAttribute("aria-pressed", String(mode === kind));
  }
  const dual = mode === "dual";
  $("leftTitle").textContent = peer ? "Referans şut" : dual ? "MediaPipe Pose" :
    active?.kind === "synthetic" ? "Sentetik klip" : "Video";
  $("leftHint").textContent = peer ? `${active.player} · ${active.camera}` : dual ? "Ortak 13 nokta" : "";
  $("rightTitle").textContent = peer ? "Aday şut" : dual ? "YOLO-Pose" :
    mode === "processed" ? "İşlenmiş 13 eklem" :
    active?.kind === "synthetic" ? "Sentetik pose bindirmesi" : "MediaPipe bindirmesi";
  $("rightHint").textContent = peer ? `${peer.player} · ${peer.camera}` :
    dual ? "COCO-17 → ortak 13 nokta" :
    mode === "processed" ? `${active?.processed?.length ?? 0} zaman adımı` :
    active?.kind === "local" ? "33 noktalı şema" : "Görünür eklemler";
}

function updatePlayButton() {
  $("reviewPlay").textContent = playing ? "Duraklat" : index === active?.frames.length - 1 ? "Baştan oynat" : "Oynat";
}

function renderTiming() {
  let data = timingDemo;
  let error = timingDemoError;
  if (active && !timingToggle.checked) {
    try {
      data = active.time_comparison ? verifyTimeComparison(active.time_comparison) : null;
      error = active.time_comparison_error ?? "Bu klipte karşılaştırma verisi yok.";
    } catch (err) {
      data = null;
      error = err.message;
    }
  }
  drawTimeComparison(timingChart, data);
  $("timingEnd").textContent = data ? `${number.format(data.sample_ms.at(-1))} ms` : "—";
  $("timingReference").hidden = data?.reference_deg === undefined;
  $("timingStatus").textContent = !data ? (error ?? "Sentetik örnek yükleniyor…") : [
    data.reference_deg ? "Sentetik referans" :
      data.source === "synthetic" ? "Sentetik klip" :
      data.source === "mixed" ? "Kısmen FPS tahmini" : "Videodan okunan zaman",
    data.reference_deg ?
      `Ortalama mutlak hata: indeks ${distance.format(data.index_mae_deg)}° · zaman ${distance.format(data.timestamp_mae_deg)}°` :
      `Ortalama eğri farkı ${distance.format(data.mean_difference_deg)}°`,
    data.filled_ms.length ? `${data.filled_ms.length} doldurulan açı karesi (dikey çizgi)` : null,
    data.fallback_ms.length ? `${data.fallback_ms.length} tahmini zaman (turuncu işaret)` : null,
  ].filter(Boolean).join(" · ");
}

async function loadTimingDemo() {
  try {
    const response = await fetch("./timing-demo.json");
    if (!response.ok) throw new Error("Sentetik zaman karşılaştırması açılamadı.");
    timingDemo = verifyTimeComparison(await response.json());
  } catch (err) {
    timingDemoError = err.message;
  }
  renderTiming();
}

function render() {
  if (page() !== "review") return;
  if (!active) return;
  const frame = active.frames[index];
  const media = useVideo() ? player : null;
  drawPanel(left, active, index, { media, layer: peer || mode === "dual" ? "pose" : null });
  if (peer) {
    const sample = Math.round(index / Math.max(1, active.frames.length - 1) * (peer.frames.length - 1));
    drawPanel(right, peer, sample, { layer: "pose" });
  } else {
    drawPanel(right, active, index, { media, layer: { overlay: useVideo() ? "full" : "pose", dual: "yolo", processed: "processed" }[mode] });
  }
  drawAngles(chart, active, index);
  seek.value = index;
  const time = formatTime(frame.t_ms);
  $("reviewTime").textContent = `${time} · ${index + 1}/${active.frames.length}`;
  seek.setAttribute("aria-valuetext", `${index + 1}. kare, ${time}`);
  $("reviewBack").disabled = index === 0;
  $("reviewNext").disabled = index === active.frames.length - 1;
  for (const [i, id] of ["angleElbow", "angleShoulder", "angleKnee"].entries()) {
    const value = frame.angles[i];
    $(id).textContent = value === null ? "—" : number.format(value) + "°";
  }
  const visible = active.core_indices.filter((key) => {
    const point = frame.points[key];
    return point && point[2] >= active.visibility_threshold;
  }).length;
  $("reviewQuality").textContent = `Görünür eklem ${visible}/13 · ${number.format(active.visibility_threshold)} eşik`;
  const gap = active.quality.missing_runs.find((r) => index >= r.start && index <= r.end);
  let notice = gap ? (gap.long ? "Uzun pose boşluğu. Eksik noktalar gizlendi." : "Pose noktaları eksik.") : "";
  if (mode === "dual" && frame.yolo.status !== "tracked") {
    notice = frame.yolo.status === "select_track" ?
      "Birden çok sporcu var. JSON üretirken bir YOLO takip numarası seç." : "YOLO-Pose takibi bu karede eksik.";
  } else if (mode === "dual" && frame.yolo.same_subject !== true) {
    notice = frame.yolo.same_subject === false ?
      "Pozlar farklı sporculara ait olabilir. Bu kareyi kıyaslama." : "Bu karede ortak sporcu doğrulanamadı.";
  }
  if (!notice && active.quality.processed_error) notice = `13 eklem görünümü: ${active.quality.processed_error}`;
  visibleNotice($("reviewNotice"), notice);
  updatePlayButton();
}

function setIndex(next) {
  index = Math.min(active.frames.length - 1, Math.max(0, next));
  render();
}

function pause() {
  cancelAnimationFrame(animation);
  if (videoFrame && "cancelVideoFrameCallback" in player) player.cancelVideoFrameCallback(videoFrame);
  videoFrame = 0;
  playing = false;
  if (!player.paused) player.pause();
  updatePlayButton();
}

function atVideoTime(time, redraw = false) {
  if (!useVideo()) return;
  const next = frameAt(active.frames, time * 1000);
  if (redraw || next !== index) setIndex(next);
}

function tickVideo() {
  if (!playing || !useVideo()) return;
  if ("requestVideoFrameCallback" in player) {
    videoFrame = player.requestVideoFrameCallback((_now, meta) => {
      if (!playing || !useVideo()) return;
      atVideoTime(meta.mediaTime, true);
      tickVideo();
    });
  } else {
    animation = requestAnimationFrame(() => {
      atVideoTime(player.currentTime, true);
      tickVideo();
    });
  }
}

async function play() {
  if (!active || playing) return;
  if (index === active.frames.length - 1) goTo(0);
  playing = true;
  updatePlayButton();
  if (useVideo()) {
    const clip = active;
    try {
      await player.play();
      if (playing && active === clip) tickVideo();
    } catch {
      if (active !== clip) return;
      pause();
      visibleNotice($("reviewNotice"), "Video oynatılamadı. Dosyanın tarayıcı tarafından desteklendiğini kontrol et.");
    }
    return;
  }
  const start = performance.now() - active.frames[index].t_ms;
  const last = active.frames.at(-1).t_ms;
  const tick = (now) => {
    if (!playing || useVideo()) return;
    const elapsed = now - start;
    const next = frameAt(active.frames, elapsed);
    if (next !== index) setIndex(next);
    if (elapsed >= last + 1000 / active.fps) pause();
    else animation = requestAnimationFrame(tick);
  };
  animation = requestAnimationFrame(tick);
}

function goTo(next) {
  if (!active) return;
  pause();
  index = Math.min(active.frames.length - 1, Math.max(0, next));
  if (useVideo()) player.currentTime = Math.min(player.duration, seekTime(active.frames, index, active.fps));
  if (!useVideo() || !player.seeking) render();
}

function activate(clip, candidate = null) {
  pause();
  active = clip;
  peer = candidate;
  mode = "overlay";
  timingToggle.checked = !clip.time_comparison && clip.kind === "synthetic";
  renderTiming();
  index = 0;
  seek.max = clip.frames.length - 1;
  seek.disabled = clip.frames.length === 1;
  $("reviewPlay").disabled = clip.frames.length === 1;
  $("reviewClip").value = clip.clip_id;
  $("reviewSource").textContent = clip.kind === "synthetic" ? "Sentetik demo" : "Yerel video";
  $("reviewMeta").textContent = [
    clip.clip_id, clip.camera, `${clip.frames.length} kare`, `${number.format(clip.fps)} fps`,
  ].filter(Boolean).join(" · ");
  $("angleContext").textContent = [
    clip.shooting_hand === "L" ? "Sol atış tarafı" : "Sağ atış tarafı",
    "derece", peer ? "referans · normalize hareket eşlemesi" : null,
    clip.fallback_frames.length ? `${clip.fallback_frames.length} karede FPS zaman tahmini` : null,
  ].filter(Boolean).join(" · ");
  const quality = $("qualityStrip");
  quality.replaceChildren();
  for (const gap of clip.quality.missing_runs) {
    const marker = document.createElement("span");
    marker.classList.toggle("long-loss", gap.long);
    marker.style.left = gap.start / clip.frames.length * 100 + "%";
    marker.style.width = (gap.end - gap.start + 1) / clip.frames.length * 100 + "%";
    quality.append(marker);
  }
  refreshMode();
  if (useVideo()) {
    if (player.src !== videoUrl) player.src = videoUrl;
    else player.currentTime = 0;
  }
  render();
}

function orderOption(clip) {
  options.set(clip.clip_id, clip);
  $("reviewClip").append(new Option([clip.clip_id, clip.camera].filter(Boolean).join(" · "), clip.clip_id));
  $("reviewClip").disabled = false;
}

function renderSimilar(bundle) {
  const ref = options.get(bundle.reference_id);
  $("similarContext").textContent = [
    `Referans ${ref.clip_id}`, bundle.cross_view ? "Farklı kamera açıları" : "Tüm kameralar",
    "Küçük L2 mesafesi daha yakın eşleşmedir",
  ].join(" · ");
  if (/^https?:\/\//i.test(bundle.source_ref)) {
    const source = $("similarSource");
    source.href = bundle.source_ref;
    source.textContent = `Koşu kaynağı · ${bundle.run_id}`;
    source.hidden = false;
  }
  const matches = bundle.candidates.filter((result) => options.has(result.clip_id) && Number.isFinite(result.distance));
  $("similarEmpty").hidden = matches.length > 0;
  for (const item of matches) {
    const clip = options.get(item.clip_id);
    const card = document.createElement("div");
    card.className = "candidate";
    const details = document.createElement("div");
    const title = document.createElement("strong");
    const subtitle = document.createElement("small");
    title.textContent = `${clip.player} · ${clip.camera}`;
    subtitle.textContent = clip.clip_id;
    details.append(title, subtitle);
    const measure = document.createElement("span");
    measure.textContent = `L2 ${distance.format(item.distance)}`;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button button-secondary";
    button.textContent = "Yan yana aç";
    button.setAttribute("aria-label", `${clip.player} adayını referansla yan yana aç`);
    button.addEventListener("click", () => {
      activate(ref, clip);
      location.hash = "inceleyici";
      requestAnimationFrame(() => $("review-title").focus({ preventScroll: true }));
    });
    card.append(details, measure, button);
    $("candidateList").append(card);
  }
}

async function loadDemo() {
  try {
    const response = await fetch("./review-demo.json");
    if (!response.ok) throw new Error("Sentetik örnek dosyası bulunamadı.");
    const bundle = await response.json();
    const clips = bundle.clips.map((clip) => verifyClip(clip, "synthetic"));
    const reference = clips.find((clip) => clip.clip_id === bundle.reference_id);
    if (!reference) throw new Error("Örnek referans şut eksik.");
    if (!options.size) $("reviewClip").replaceChildren();
    for (const clip of clips) orderOption(clip);
    if (!active) activate(reference);
    renderSimilar(bundle);
  } catch (error) {
    visibleNotice($("reviewNotice"), error.message);
    $("similarContext").textContent = "Sentetik sıralama şu anda açılamadı.";
  }
}

function readVideoMetadata(url) {
  const video = document.createElement("video");
  video.preload = "metadata";
  return new Promise((resolve, reject) => {
    const finish = (error, data) => {
      clearTimeout(timer);
      video.onloadedmetadata = null;
      video.onerror = null;
      video.removeAttribute("src");
      video.load();
      if (error) reject(error);
      else resolve(data);
    };
    const timer = setTimeout(() => finish(new Error("Video metadata bilgisi okunamadı.")), 12000);
    video.onerror = () => finish(new Error("Video formatı bu tarayıcıda açılamadı."));
    video.onloadedmetadata = () => finish(null, [video.videoWidth, video.videoHeight, video.duration]);
    video.src = url;
  });
}

async function importLocal() {
  const file = $("reviewVideoFile").files[0];
  const pose = $("reviewPoseFile").files[0];
  if (!file || !pose) {
    visibleNotice($("reviewImportStatus"), "Bir video ve aynı videodan üretilmiş bir Shotlab JSON dosyası seç.");
    return;
  }
  const serial = ++importNumber;
  const url = URL.createObjectURL(file);
  visibleNotice($("reviewImportStatus"), "Video ve pose kareleri doğrulanıyor…");
  try {
    const clip = verifyClip(JSON.parse(await pose.text()), "local");
    const [[w, h, duration], digest] = await Promise.all([
      readVideoMetadata(url),
      file.arrayBuffer().then((bytes) => crypto.subtle.digest("SHA-256", bytes)),
    ]);
    const hash = Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
    const last = clip.frames.at(-1).t_ms / 1000;
    const frameStep = 1 / clip.fps;
    if (hash !== clip.video_sha256 || w !== clip.width || h !== clip.height ||
      !Number.isFinite(duration) || last > duration + frameStep) {
      throw new Error("Video ve pose JSON eşleşmiyor. Aynı video için üretilen JSON’u seç.");
    }
    if (serial !== importNumber) return;
    if (options.has(clip.clip_id) && clip.clip_id !== localClip?.clip_id) {
      throw new Error("Bu clip_id başka bir klipte kullanılıyor.");
    }
    if (localClip) {
      options.delete(localClip.clip_id);
      const option = [...$("reviewClip").options].find((item) => item.value === localClip.clip_id);
      option?.remove();
    }
    const previousUrl = videoUrl;
    pause();
    videoUrl = url;
    localClip = clip;
    if (!options.size) $("reviewClip").replaceChildren();
    orderOption(clip);
    activate(clip);
    if (previousUrl) URL.revokeObjectURL(previousUrl);
    const ids = clip.models?.yolo?.seen_track_ids;
    visibleNotice($("reviewImportStatus"), ids?.length ?
      `Klip açıldı. YOLO takip numaraları: ${ids.join(", ")}.` : "Yerel klip açıldı.");
  } catch (error) {
    if (serial === importNumber) visibleNotice($("reviewImportStatus"), error.message);
  } finally {
    if (url !== videoUrl) URL.revokeObjectURL(url);
  }
}

$("reviewPlay").addEventListener("click", () => playing ? pause() : play());
$("reviewBack").addEventListener("click", () => goTo(index - 1));
$("reviewNext").addEventListener("click", () => goTo(index + 1));
seek.addEventListener("input", () => goTo(seek.valueAsNumber));
$("reviewClip").addEventListener("change", (event) => {
  const clip = options.get(event.target.value);
  if (clip) activate(clip);
});
for (const button of modeButtons) button.addEventListener("click", () => {
  mode = button.dataset.display;
  refreshMode();
  render();
});
$("reviewOpen").addEventListener("click", importLocal);
$("exitComparison").addEventListener("click", () => activate(active));
player.addEventListener("loadeddata", () => atVideoTime(player.currentTime, true));
player.addEventListener("seeked", () => atVideoTime(player.currentTime, true));
player.addEventListener("ended", () => {
  if (!useVideo()) return;
  pause();
  atVideoTime(player.duration, true);
});
const watcher = new ResizeObserver(() => render());
watcher.observe(left);
watcher.observe(chart);
const timingWatcher = new ResizeObserver(renderTiming);
timingWatcher.observe(timingChart);
timingToggle.addEventListener("change", renderTiming);
window.addEventListener("hashchange", route);
route();
loadDemo();
loadTimingDemo();
