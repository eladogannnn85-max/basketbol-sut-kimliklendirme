const elements = Object.fromEntries([
  "resultFile", "templateButton", "templateButtonBottom", "loadMessage", "protocolFilter", "kindFilter",
  "datasetFilter", "cameraFilter", "modelFilter", "boneFilter", "viewFilter", "resetFilters",
  "runCount", "protocolCount", "pairCount", "metricLabel", "metricDescription", "chart",
  "chartSubhead", "comparisonEmpty", "delta", "resultStatus", "recordRows", "tableCount",
].map((id) => [id, document.getElementById(id)]));

const filters = [elements.kindFilter, elements.protocolFilter, elements.datasetFilter, elements.cameraFilter, elements.modelFilter, elements.boneFilter, elements.viewFilter];
const metricButtons = [...document.querySelectorAll("[data-metric]")];
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const percent = new Intl.NumberFormat("tr-TR", { style: "percent", maximumFractionDigits: 1 });
const countFormat = new Intl.NumberFormat("tr-TR");
const emptyRowsMessage = "Sonuç dosyası yüklendiğinde kayıtlar burada görünür.";
let records = [];
let bundled = [];
let imported = [];
let metric = "rank1";
let mode = "models";

function node(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text !== undefined && text !== null) item.textContent = String(text);
  return item;
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') { field += '"'; i += 1; }
      else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"' && field.length === 0) quoted = true;
    else if (char === ",") { row.push(field); field = ""; }
    else if (char === "\n") { row.push(field.replace(/\r$/, "")); rows.push(row); row = []; field = ""; }
    else field += char;
  }
  if (field.length || row.length) { row.push(field.replace(/\r$/, "")); rows.push(row); }
  const header = (rows.shift() || []).map((value) => value.replace(/^\uFEFF/, "").trim().toLowerCase());
  return rows.filter((values) => values.some((value) => value.trim() !== "")).map((values) =>
    Object.fromEntries(header.map((key, index) => [key, (values[index] ?? "").trim()]))
  );
}

function list(value) {
  if (Array.isArray(value)) return value.map(String).map((part) => part.trim()).filter(Boolean).sort();
  const text = String(value ?? "").trim();
  if (!text) return [];
  if (text.startsWith("[")) {
    try { return JSON.parse(text).map(String).map((part) => part.trim()).filter(Boolean).sort(); }
    catch { return null; }
  }
  return text.split(/[;|]/).map((part) => part.trim()).filter(Boolean).sort();
}

function bool(value, field, errors, { optional = false } = {}) {
  if ((value === undefined || value === null || value === "") && optional) return false;
  if (value === true || value === 1 || /^(true|1|yes|evet|on|açık)$/i.test(String(value).trim())) return true;
  if (value === false || value === 0 || /^(false|0|no|hayır|off|kapalı)$/i.test(String(value).trim())) return false;
  errors.push(`${field}: true/false olmalı`);
  return false;
}

function rate(value, field, errors) {
  const number = Number(value);
  if (value === null || value === undefined || String(value).trim() === "" || !Number.isFinite(number) || number < 0 || number > 1) {
    errors.push(`${field}: 0–1 aralığında oran bekleniyor`);
    return null;
  }
  return number;
}

function normalizeRun(raw, index) {
  const errors = [];
  if (!raw || typeof raw !== "object") return { runId: `satır ${index + 1}`, valid: false, errors: ["Koşu nesnesi bekleniyor"] };
  const get = (key) => raw[key] ?? raw[key.replaceAll("_", "")] ?? raw[key.replaceAll("_", "-")];
  const runId = String(get("run_id") ?? "").trim();
  const protocolId = String(get("protocol_id") ?? "").trim();
  const dataset = String(get("dataset") ?? "").trim();
  const split = String(get("split") ?? "").trim().toLowerCase();
  const trainSessions = list(get("train_session_ids"));
  const testSessions = list(get("test_session_ids"));
  const crossView = bool(get("cross_view"), "cross_view", errors);
  const probeCameras = list(get("probe_cameras")) || [];
  const galleryCameras = list(get("gallery_cameras")) || [];
  const cameraPolicy = String(get("camera_policy") ?? "");
  const perPair = cameraPolicy === "pairwise_exclude_same";
  const probeCamera = String(get("probe_camera") ?? probeCameras.join(" / ")).trim();
  const galleryCamera = String(get("gallery_camera") ?? galleryCameras.join(" / ")).trim();
  const modelInput = String(get("model") ?? "").trim();
  const modelKey = modelInput.toLowerCase().replace(/[\s-]+/g, "_");
  const model = /^dtw$/.test(modelKey) ? "dtw" : "deep";
  const rawBones = get("normalize_bones");
  const normalizeBones = model === "dtw" || /^(na|n\/a|null|none|not_applicable|uygulanmaz)$/i.test(String(rawBones ?? "").trim())
    ? null : bool(rawBones, "normalize_bones", errors);
  const queryCount = Number(get("query_count"));
  const rank1 = rate(get("rank1"), "rank1", errors);
  const map = rate(get("map"), "map", errors);
  const sourceRef = String(get("source_ref") ?? "").trim();
  const datasetKind = String(get("dataset_kind") ?? "");
  const skippedQueryCount = get("skipped_query_count") === undefined || String(get("skipped_query_count")).trim() === ""
    ? null : Number(get("skipped_query_count"));
  const chanceLevel = get("chance_level") === undefined || String(get("chance_level")).trim() === ""
    ? null : rate(get("chance_level"), "chance_level", errors);
  const runGroup = String(get("run_group") ?? "").trim();
  const date = String(get("date") ?? "").trim();
  const codeRef = String(get("code_ref") ?? "").trim();
  const timeAxis = String(get("time_axis") ?? "").trim();
  if (timeAxis && !["index", "timestamp"].includes(timeAxis)) errors.push("time_axis geçersiz");
  const modelVersion = String(get("model_version") ?? "").trim();
  const datasetVersion = String(get("dataset_version") ?? "").trim();
  const environment = get("environment");
  const seed = get("seed");
  const epochs = get("epochs");
  const status = String(get("status") ?? "").trim().toLowerCase();
  const canonicalAlignment = bool(get("canonical_alignment"), "canonical_alignment", errors, { optional: true });
  const randomYRotation = bool(get("random_y_rotation"), "random_y_rotation", errors, { optional: true });

  if (!runId) errors.push("run_id eksik");
  if (!protocolId) errors.push("protocol_id eksik");
  if (!dataset) errors.push("dataset eksik");
  if (split !== "session_id") errors.push("split yalnızca session_id olabilir");
  if (!trainSessions?.length) errors.push("train_session_ids eksik");
  if (!testSessions?.length) errors.push("test_session_ids eksik");
  if (trainSessions && testSessions && trainSessions.some((id) => testSessions.includes(id))) errors.push("eğitim ve test session_id kümeleri çakışıyor");
  if (!probeCamera || !galleryCamera) errors.push("probe_camera ve gallery_camera gerekli");
  if (crossView && !perPair && probeCamera && galleryCamera && probeCamera.toLocaleLowerCase() === galleryCamera.toLocaleLowerCase()) errors.push("cross_view=true için probe ve gallery kameraları farklı olmalı");
  if (perPair && (!crossView || new Set([...probeCameras, ...galleryCameras]).size < 2)) errors.push("Çok açılı politika için farklı kamera kayıtları gerekir");
  if (datasetKind && !["real", "synthetic"].includes(datasetKind)) errors.push("dataset_kind real veya synthetic olmalı");
  if (skippedQueryCount !== null && (!Number.isInteger(skippedQueryCount) || skippedQueryCount < 0)) errors.push("Atlanan sorgu sayısı negatif olamaz");
  if (runGroup && (!datasetKind || !date || !codeRef || !modelVersion || !datasetVersion ||
      chanceLevel === null || skippedQueryCount === null || seed === undefined)) errors.push("Sürümlü koşu kaydında kaynak ve kapsam alanları eksik");
  if (!modelInput) errors.push("model eksik");
  if (model === "deep" && normalizeBones === null) errors.push("derin model için normalize_bones true/false olmalı");
  if (!Number.isInteger(queryCount) || queryCount < 1) errors.push("query_count pozitif tam sayı olmalı");
  if (!sourceRef) errors.push("source_ref çalıştırma kaynağı zorunlu");
  if (!/^(completed|complete|success|succeeded|başarılı)$/i.test(status)) errors.push("status tamamlanmış koşu olarak işaretlenmeli");
  if (canonicalAlignment && randomYRotation) errors.push("kanonik hizalama ve rastgele Y döndürme aynı koşuda birlikte etkin olamaz");

  return {
    runId: runId || `satır ${index + 1}`,
    valid: errors.length === 0,
    errors,
    run: {
      runId, protocolId, dataset, split, trainSessions: trainSessions || [], testSessions: testSessions || [],
      crossView, probeCamera, galleryCamera, model, modelLabel: modelInput, normalizeBones,
      queryCount, rank1, map, sourceRef, canonicalAlignment, randomYRotation, cameraPolicy,
      datasetKind, chanceLevel, skippedQueryCount, runGroup, date, codeRef, modelVersion,
      datasetVersion, environment, seed, epochs, timeAxis,
    },
  };
}

function protocolKey(run) {
  return JSON.stringify([
    run.protocolId, run.dataset, run.split, run.trainSessions, run.testSessions, run.crossView,
    run.probeCamera.toLocaleLowerCase(), run.galleryCamera.toLocaleLowerCase(), run.queryCount,
    run.canonicalAlignment, run.randomYRotation, run.cameraPolicy, run.runGroup,
    run.datasetVersion, run.codeRef, run.seed, run.timeAxis,
  ]);
}

function findPairs(input) {
  const groups = new Map();
  for (const run of input) {
    const key = protocolKey(run);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(run);
  }
  const pairs = [];
  for (const group of groups.values()) {
    if (mode === "models") {
      const baselines = group.filter((run) => run.model === "dtw");
      const deepRuns = group.filter((run) => run.model === "deep");
      for (const baseline of baselines) for (const deep of deepRuns) {
        pairs.push({ left: baseline, right: deep, label: `${deep.modelLabel} · kemik ${deep.normalizeBones ? "açık" : "kapalı"}` });
      }
    } else {
      const byModel = new Map();
      for (const run of group.filter((item) => item.model === "deep")) {
        if (!byModel.has(run.modelLabel)) byModel.set(run.modelLabel, {});
        byModel.get(run.modelLabel)[String(run.normalizeBones)] = run;
      }
      for (const [modelLabel, variants] of byModel) {
        if (variants.true && variants.false) pairs.push({ left: variants.false, right: variants.true, label: `${modelLabel} · kapalı → açık` });
      }
    }
  }
  return pairs;
}

function setSelectOptions(select, values, firstLabel) {
  const previous = select.value;
  select.replaceChildren(new Option(firstLabel, ""));
  for (const value of values) select.add(new Option(value, value));
  select.value = values.includes(previous) ? previous : "";
}

function refreshRecords() {
  const combined = new Map(bundled.map((run) => [run.runId, run]));
  for (const run of imported) if (!combined.has(run.runId)) combined.set(run.runId, run);
  records = [...combined.values()];
  refreshFilterOptions();
  render();
}

function refreshFilterOptions() {
  setSelectOptions(elements.protocolFilter, [...new Set(records.map((run) => run.protocolId))].sort(), "Tüm protokoller");
  setSelectOptions(elements.datasetFilter, [...new Set(records.map((run) => run.dataset))].sort(), "Tümü");
  const cameraPairs = [...new Set(records.map((run) => `${run.galleryCamera} → ${run.probeCamera}`))].sort();
  setSelectOptions(elements.cameraFilter, cameraPairs, "Tüm açılar");
}

function selectedRecords() {
  const criteria = {
    kind: elements.kindFilter.value,
    protocol: elements.protocolFilter.value,
    dataset: elements.datasetFilter.value,
    camera: elements.cameraFilter.value,
    model: elements.modelFilter.value,
    bones: elements.boneFilter.value,
    view: elements.viewFilter.value,
  };
  return records.filter((run) =>
    (!criteria.kind || run.datasetKind === criteria.kind) &&
    (!criteria.protocol || run.protocolId === criteria.protocol) &&
    (!criteria.dataset || run.dataset === criteria.dataset) &&
    (!criteria.camera || `${run.galleryCamera} → ${run.probeCamera}` === criteria.camera) &&
    (!criteria.model || run.model === criteria.model) &&
    (!criteria.bones || String(run.normalizeBones) === criteria.bones) &&
    (!criteria.view || String(run.crossView) === criteria.view)
  );
}

function chartBar(run, value, sideLabel, pairLabel) {
  const row = node("div", `bar-row ${sideLabel}`);
  const label = node("div", "bar-label");
  label.append(node("strong", "", run.modelLabel), node("small", "", run.model === "dtw" ? "normalizasyon uygulanmaz" : `normalize_bones · ${run.normalizeBones ? "açık" : "kapalı"}`));
  const track = node("div", "bar-track");
  const fill = node("span", "bar-fill");
  fill.style.width = `${value * 100}%`;
  track.append(fill);
  row.append(label, track, node("strong", "bar-value", percent.format(value)));
  row.title = `${pairLabel} · ${metric === "rank1" ? "Rank-1" : "mAP"}: ${percent.format(value)}`;
  return row;
}

function renderChart(pairs) {
  elements.chart.replaceChildren();
  elements.delta.hidden = true;
  elements.delta.replaceChildren();
  elements.comparisonEmpty.hidden = pairs.length > 0;
  if (!pairs.length) {
    elements.chartSubhead.textContent = records.length
      ? "Seçili filtrelerde aynı protocol_id ve test kümesine sahip eşlenik koşu bulunamadı."
      : "Karşılaştırma için sonuç dosyası yükle.";
    elements.chart.setAttribute("aria-label", "Karşılaştırılabilir deney kaydı bulunamadı");
    return;
  }

  const uniqueProtocols = new Set(pairs.map(({ left }) => left.protocolId));
  elements.chartSubhead.textContent = uniqueProtocols.size === 1
    ? `Protokol ${[...uniqueProtocols][0]} · aynı session kümeleri · ${pairs[0].left.galleryCamera} → ${pairs[0].left.probeCamera}`
    : `${pairs.length} eşlenik karşılaştırma · her çift aynı protokol içinde`;
  elements.chart.setAttribute("aria-label", `${pairs.length} eşlenik ${metric === "rank1" ? "Rank-1" : "mAP"} karşılaştırması`);

  for (const pair of pairs) {
    const group = node("article", "pair-group");
    group.append(node("div", "pair-title", pair.label));
    const leftValue = pair.left[metric];
    const rightValue = pair.right[metric];
    group.append(chartBar(pair.left, leftValue, "bar-baseline", pair.label));
    group.append(chartBar(pair.right, rightValue, "bar-candidate", pair.label));
    const difference = rightValue - leftValue;
    const sign = difference > 0 ? "+" : "";
    const deltaText = `${sign}${(difference * 100).toLocaleString("tr-TR", { maximumFractionDigits: 1 })} yüzde puan`;
    group.append(node("div", `pair-delta ${difference < 0 ? "delta-negative" : ""}`, `${metric === "rank1" ? "Rank-1" : "mAP"} farkı · ${deltaText}`));
    elements.chart.append(group);
  }
  elements.delta.hidden = false;
  elements.delta.append(node("span", "", mode === "models" ? "Eşleşme: DTW ↔ derin model" : "Eşleşme: normalize_bones kapalı ↔ açık"));
  elements.delta.append(node("strong", "", `${pairs.length} çift`));
}

function evidenceLink(value) {
  const raw = String(value ?? "").trim();
  if (/^https?:\/\//i.test(raw)) {
    const link = node("a", "evidence-link", "Aç");
    link.href = raw;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", `Kaynak kanıtını aç: ${raw}`);
    return link;
  }
  return node("span", "evidence-text", raw || "—");
}

function renderTable(visible) {
  elements.recordRows.replaceChildren();
  elements.tableCount.textContent = `${countFormat.format(visible.length)} kayıt`;
  if (!visible.length) {
    const row = node("tr", "empty-row");
    row.append(node("td", "", emptyRowsMessage));
    row.firstChild.colSpan = 9;
    elements.recordRows.append(row);
    return;
  }
  for (const run of visible) {
    const row = node("tr");
    const identity = node("td", "record-identity");
    identity.append(node("strong", "", run.protocolId), node("small", "", run.dataset));
    const camera = node("td", "camera-pair", run.cameraPolicy === "pairwise_exclude_same" ?
      `Farklı açı · ${run.probeCamera}` : `${run.galleryCamera} → ${run.probeCamera}`);
    const query = node("td", "number-cell", `${run.queryCount} / ${run.skippedQueryCount ?? "—"}`);
    const chance = node("td", "number-cell", run.chanceLevel === null ? "—" : percent.format(run.chanceLevel));
    const model = node("td", "", run.modelLabel);
    const bone = node("td", "", run.normalizeBones === null ? "Uygulanmaz" : run.normalizeBones ? "Açık" : "Kapalı");
    const evidence = node("td");
    evidence.append(evidenceLink(run.sourceRef));
    const details = node("details", "run-details");
    details.append(node("summary", "", "Koşu bilgisi"));
    const env = run.environment && typeof run.environment === "object" ?
      Object.entries(run.environment).map(([name, value]) => `${name} ${value}`).join(" · ") : null;
    const meta = [run.runId, run.date, run.codeRef && `Commit ${run.codeRef}`,
      run.timeAxis && (run.timeAxis === "timestamp" ? "Kare zamanı" : "Kare indeksi"),
      run.modelVersion && `Model ${run.modelVersion}`, run.datasetVersion && `Veri ${run.datasetVersion}`,
      run.seed == null ? null : `Seed ${run.seed}`, run.epochs == null ? null : `${run.epochs} epoch`,
      run.crossView ? "Cross-view açık" : "Cross-view kapalı", env];
    for (const entry of meta.filter(Boolean)) details.append(node("p", "", entry));
    evidence.append(details);
    row.append(identity, camera, model, bone, node("td", "number-cell", percent.format(run.rank1)),
      node("td", "number-cell", percent.format(run.map)), query, chance, evidence);
    elements.recordRows.append(row);
  }
}

function render() {
  const visible = selectedRecords();
  const pairs = findPairs(visible);
  elements.runCount.textContent = countFormat.format(visible.length);
  elements.protocolCount.textContent = countFormat.format(new Set(visible.map((run) => run.protocolId)).size);
  elements.pairCount.textContent = countFormat.format(pairs.length);
  elements.metricLabel.textContent = metric === "rank1" ? "Rank-1" : "mAP";
  elements.metricDescription.textContent = records.length ? "Yüklenen kaynakta raporlanan değer" : "Gerçek sonuç yüklenince hesaplanır";
  renderChart(pairs);
  renderTable(visible);
  elements.resultStatus.textContent = `${visible.length} geçerli koşu, ${pairs.length} eşleşen karşılaştırma.`;
}

function showMessage(message, tone = "info") {
  elements.loadMessage.hidden = false;
  elements.loadMessage.className = `load-message message-${tone}`;
  elements.loadMessage.textContent = message;
}

function clearMessage() {
  elements.loadMessage.hidden = true;
  elements.loadMessage.textContent = "";
}

async function loadFile(file) {
  clearMessage();
  if (!file) return;
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["csv", "json"].includes(extension)) {
    showMessage("Yalnızca CSV veya JSON sonuç dosyası kabul edilir.", "error");
    return;
  }
  try {
    const text = await file.text();
    let rawRuns;
    if (extension === "json") {
      const parsed = JSON.parse(text);
      rawRuns = Array.isArray(parsed) ? parsed : parsed.runs;
      if (!Array.isArray(rawRuns)) throw new Error("JSON, satır dizisi veya { runs: [...] } biçiminde olmalı.");
    } else rawRuns = parseCsv(text);
    const checked = rawRuns.map(normalizeRun);
    const valid = checked.filter((item) => item.valid).map((item) => item.run);
    const invalid = checked.filter((item) => !item.valid);
    const seen = new Set();
    const unique = [];
    for (const run of valid) {
      if (seen.has(run.runId)) invalid.push({ runId: run.runId, errors: ["run_id dosyada yinelenmiş"] });
      else { seen.add(run.runId); unique.push(run); }
    }
    if (!unique.length) {
      imported = [];
      refreshRecords();
      const sample = invalid.slice(0, 3).map((item) => `${item.runId}: ${item.errors.join(", ")}`).join(" · ");
      showMessage(`Geçerli tamamlanmış koşu bulunamadı.${sample ? ` İlk sorunlar: ${sample}` : " Dosya boş olabilir."}`, "error");
      return;
    }
    imported = unique;
    refreshRecords();
    const rejectedText = invalid.length ? ` ${invalid.length} satır protokol/kanıt doğrulamasından geçmedi ve dışarıda bırakıldı.` : " Tüm satırlar doğrulamadan geçti.";
    const firstIssues = invalid.slice(0, 2).map((item) => `${item.runId}: ${item.errors.join(", ")}`).join(" · ");
    showMessage(`${unique.length} tamamlanmış koşu yerel belleğe alındı.${rejectedText}${firstIssues ? ` Örnek: ${firstIssues}` : ""}`, invalid.length ? "warning" : "success");
  } catch (error) {
    imported = [];
    refreshRecords();
    showMessage(`Dosya okunamadı: ${error.message}`, "error");
  }
}

function downloadTemplate() {
  const header = "run_id,protocol_id,dataset,dataset_kind,split,train_session_ids,test_session_ids,cross_view,probe_camera,gallery_camera,model,normalize_bones,query_count,skipped_query_count,rank1,map,chance_level,status,source_ref,canonical_alignment,random_y_rotation";
  const blob = new Blob([`${header}\n`], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = node("a");
  link.href = url;
  link.download = "basketbol-deney-sonuclari-bos-sablon.csv";
  link.click();
  URL.revokeObjectURL(url);
}

elements.resultFile.addEventListener("change", (event) => {
  loadFile(event.currentTarget.files?.[0]);
  event.currentTarget.value = "";
});
elements.templateButton.addEventListener("click", downloadTemplate);
elements.templateButtonBottom.addEventListener("click", downloadTemplate);
for (const filter of filters) filter.addEventListener("change", render);
elements.resetFilters.addEventListener("click", () => {
  for (const filter of filters) filter.value = "";
  render();
});
for (const button of metricButtons) button.addEventListener("click", () => {
  metric = button.dataset.metric;
  for (const candidate of metricButtons) candidate.setAttribute("aria-pressed", String(candidate === button));
  render();
});
for (const button of modeButtons) button.addEventListener("click", () => {
  mode = button.dataset.mode;
  for (const candidate of modeButtons) candidate.setAttribute("aria-pressed", String(candidate === button));
  render();
});

render();

async function loadBundledRuns() {
  try {
    const response = await fetch("./review-runs.json");
    if (!response.ok) throw new Error();
    const { runs } = await response.json();
    bundled = runs.map(normalizeRun).filter((item) => item.valid).map((item) => item.run);
    refreshRecords();
  } catch {
    if (!imported.length) showMessage("Sentetik koşu kaydı yüklenemedi. Yerel sonuç dosyası açabilirsin.", "warning");
  }
}
loadBundledRuns();
