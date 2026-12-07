const finite = Number.isFinite;
const inUnit = (value) => finite(value) && value >= 0 && value <= 1;
const validIndex = (value, count) => Number.isInteger(value) && value >= 0 && value < count;
const tuple = (value, count) => Array.isArray(value) && value.length === count;
const vector = (value, count) => tuple(value, count) && value.every(finite);
const pointRow = (value, count) => tuple(value, count) &&
  value.every((point) => point === null || (vector(point, 3) && inUnit(point[2])));

export function verifyClip(clip, expectedKind) {
  if (clip?.schema !== 1 || clip.kind !== expectedKind ||
      clip.coordinate_space !== "display_pixels" ||
      clip.schema_2d !== (expectedKind === "local" ? "mediapipe33" : "synthetic33") ||
      !/^[A-Za-z0-9_-]{1,72}$/.test(clip.clip_id) || !["L", "R"].includes(clip.shooting_hand) ||
      ![clip.width, clip.height].every((n) => Number.isInteger(n) && n > 0) ||
      !finite(clip.fps) || clip.fps <= 0 || !inUnit(clip.visibility_threshold) ||
      !tuple(clip.core_indices, 13) || !clip.core_indices.every((n) => validIndex(n, 33)) ||
      new Set(clip.core_indices).size !== 13 || !Array.isArray(clip.core_edges) ||
      !clip.core_edges.every((e) => tuple(e, 2) && e.every((n) => validIndex(n, 13))) ||
      !Array.isArray(clip.frames) || !clip.frames.length) {
    throw new Error("Shotlab pose şeması veya klip boyutu geçersiz.");
  }
  if (expectedKind === "local" && !/^[a-f0-9]{64}$/.test(clip.video_sha256)) {
    throw new Error("Pose dosyasının eşleşen video özeti eksik.");
  }

  const count = clip.frames.length;
  if (!Array.isArray(clip.fallback_frames) || !clip.fallback_frames.every((n) => validIndex(n, count)) ||
      !Array.isArray(clip.quality?.missing_runs) || !Number.isInteger(clip.quality.visible_core_frames) ||
      clip.quality.visible_core_frames < 0 || clip.quality.visible_core_frames > count ||
      !clip.quality.missing_runs.every((r) => r && validIndex(r.start, count) &&
        validIndex(r.end, count) && r.start <= r.end && typeof r.long === "boolean")) {
    throw new Error("Pose kalite bilgisi eksik veya geçersiz.");
  }

  const yolo = clip.models?.yolo;
  if (yolo && (yolo.schema !== "coco17" || !inUnit(yolo.threshold) ||
      !tuple(yolo.core_indices, 13) || !yolo.core_indices.every((n) => validIndex(n, 17)))) {
    throw new Error("YOLO-Pose alanları COCO-17 şemasına uymuyor.");
  }
  for (const [index, frame] of clip.frames.entries()) {
    if (frame?.index !== index || !finite(frame.t_ms) ||
        (index === 0 ? frame.t_ms !== 0 : frame.t_ms <= clip.frames[index - 1].t_ms) ||
        !pointRow(frame.points, 33) || !tuple(frame.angles, 3) ||
        !frame.angles.every((a) => a === null || (finite(a) && a >= 0 && a <= 180))) {
      throw new Error("Pose dosyasında geçersiz kare veya zaman bilgisi var.");
    }
    if (yolo && (!frame.yolo || !["missing", "select_track", "tracked"].includes(frame.yolo.status) ||
        (frame.yolo.points !== null && !pointRow(frame.yolo.points, 17)) ||
        (frame.yolo.box !== null && !vector(frame.yolo.box, 4)) ||
        ![null, true, false].includes(frame.yolo.same_subject))) {
      throw new Error("YOLO-Pose kareleri video zaman çizgisiyle eşleşmiyor.");
    }
  }
  if (clip.processed !== null && (!Array.isArray(clip.processed) || clip.processed.length < 2 ||
      !clip.processed.every((row) => tuple(row, 13) && row.every((point) => vector(point, 3))))) {
    throw new Error("İşlenmiş 13 eklem dizisi geçersiz.");
  }
  return clip;
}

export function frameAt(frames, timeMs) {
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (frames[mid].t_ms <= timeMs + 0.01) low = mid;
    else high = mid - 1;
  }
  return low;
}

export function fitRect(width, height, w, h) {
  const scale = Math.min(width / w, height / h);
  const fitWidth = w * scale;
  const fitHeight = h * scale;
  return { x: (width - fitWidth) / 2, y: (height - fitHeight) / 2, w: fitWidth, h: fitHeight };
}

export function seekTime(frames, index, fps) {
  const time = frames[index].t_ms;
  const step = frames[index + 1] ? frames[index + 1].t_ms - time : 1000 / fps;
  return (time + Math.min(2, step / 4)) / 1000;
}

export function verifyTimeComparison(comparison) {
  const count = 64;
  const series = ["index_deg", "timestamp_deg"];
  if (comparison?.source === "synthetic" && comparison.reference_deg !== undefined) {
    series.push("reference_deg");
    if (![comparison.index_mae_deg, comparison.timestamp_mae_deg].every((n) => finite(n) && n >= 0)) {
      throw new Error("Sentetik zaman hataları geçersiz.");
    }
  }
  const samples = comparison?.sample_ms;
  if (!["synthetic", "mixed", "decoded"].includes(comparison?.source) ||
      !vector(samples, count) || samples[0] !== 0 ||
      !samples.every((t, i) => i === 0 || t > samples[i - 1]) ||
      !series.every((key) => vector(comparison[key], count)) ||
      !finite(comparison.mean_difference_deg) || comparison.mean_difference_deg < 0 ||
      ![comparison.fallback_ms, comparison.filled_ms].every((times) =>
        Array.isArray(times) && times.every((time) => finite(time) && time >= 0 && time <= samples.at(-1)))) {
    throw new Error("Zaman karşılaştırması geçersiz.");
  }
  return comparison;
}
