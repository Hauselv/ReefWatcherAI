const $ = (id) => document.getElementById(id);
const labelState = {
  images: [],
  classes: [],
  activeClassId: 0,
  currentImage: null,
  boxes: [],
  imageElement: null,
  drawing: false,
  start: null,
  preview: null,
};
const sam3State = {
  images: [],
  status: null,
  currentImagePath: "",
};
const appState = {
  currentViewId: "dashboard-view",
  sam3Status: null,
};
const busyState = {
  timer: null,
  startedAt: 0,
};

function fmtTime(value) {
  if (!value) return "--";
  return new Intl.DateTimeFormat("de-DE", {
    dateStyle: "short",
    timeStyle: "short",
  }).format(new Date(value));
}

function mediaPath(path) {
  if (!path) return "";
  const normalized = path.replaceAll("\\", "/");
  if (normalized.startsWith("data/")) return `/data/${normalized.slice("data/".length)}`;
  const dataMarker = "/data/";
  const dataIndex = normalized.lastIndexOf(dataMarker);
  if (dataIndex >= 0) return `/data/${normalized.slice(dataIndex + dataMarker.length)}`;
  const marker = "/data/images/";
  const index = normalized.lastIndexOf(marker);
  if (index >= 0) return `/media/${normalized.slice(index + marker.length)}`;
  return `/media/${normalized.split("/").pop()}`;
}

function showBusy(title, detail) {
  const overlay = $("busy-overlay");
  busyState.startedAt = Date.now();
  $("busy-title").textContent = title;
  $("busy-detail").textContent = detail;
  $("busy-elapsed").textContent = "0s";
  overlay.hidden = false;
  window.clearInterval(busyState.timer);
  busyState.timer = window.setInterval(() => {
    const seconds = Math.max(0, Math.round((Date.now() - busyState.startedAt) / 1000));
    $("busy-elapsed").textContent = `${seconds}s`;
  }, 500);
}

function hideBusy() {
  window.clearInterval(busyState.timer);
  busyState.timer = null;
  $("busy-overlay").hidden = true;
}

async function withBusy(title, detail, task) {
  showBusy(title, detail);
  try {
    return await task();
  } finally {
    hideBusy();
  }
}

function showView(viewId, activeButton) {
  appState.currentViewId = viewId;
  document.querySelectorAll(".app-view").forEach((view) => {
    view.hidden = view.id !== viewId;
    view.classList.toggle("active-view", view.id === viewId);
  });
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.classList.toggle("active", button === activeButton);
  });
  const title = document.querySelector(".topbar h1");
  if (title) {
    const buttonTitle = activeButton?.querySelector("strong")?.textContent;
    title.textContent = buttonTitle || "Dashboard";
  }
  updateSam3(appState.sam3Status);
}

async function showYoloTab(tabId) {
  document.querySelectorAll("#yolo-view .import-tab").forEach((tab) => {
    tab.hidden = tab.id !== tabId;
  });
  document.querySelectorAll("#yolo-view [data-import-tab]").forEach((button) => {
    const active = button.dataset.importTab === tabId;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  if (tabId === "label-import-panel") {
    await loadLabelClasses();
    await loadLabelImages();
  }
}

function setResultRows(elementId, rows) {
  const element = $(elementId);
  element.replaceChildren();
  rows.forEach((row) => {
    const item = document.createElement("div");
    item.className = `result-row ${row.kind || ""}`.trim();
    item.textContent = row.text;
    element.appendChild(item);
  });
}

function renderImportResult(elementId, result, type) {
  const element = $(elementId);
  if (!result) {
    element.innerHTML = "";
    return;
  }
  if (type === "test") {
    const imported = result.imported || [];
    const skipped = result.skipped || [];
    element.innerHTML = `
      <div class="result-row success">${imported.length} Testbilder importiert.</div>
      <div class="result-row success">${result.analyzed_count} Bilder analysiert.</div>
      ${skipped.map((item) => `<div class="result-row warn">${item}</div>`).join("")}
    `;
    return;
  }
  const images = result.images || [];
  const labels = result.labels || [];
  const skipped = result.skipped || [];
  element.innerHTML = `
    <div class="result-row success">${images.length} Trainingsbilder importiert.</div>
    <div class="result-row success">${labels.length} Labeldateien importiert.</div>
    <div class="result-row">Manifest: ${result.manifest_path}</div>
    ${skipped.map((item) => `<div class="result-row warn">${item}</div>`).join("")}
  `;
}

function labelSummary(image) {
  const source =
    image.source ||
    (image.path.includes("/imports/") || image.path.includes("\\imports\\") ? "Testbild" : "YOLO");
  return `${source} - ${image.box_count} Box${image.box_count === 1 ? "" : "es"}`;
}

function renderLabelImageList() {
  const list = $("label-image-list");
  if (!labelState.images.length) {
    list.innerHTML = '<div class="result-row">Noch keine YOLO-Trainingsbilder importiert.</div>';
    return;
  }
  list.innerHTML = labelState.images
    .map((image, index) => {
      const active = labelState.currentImage && labelState.currentImage.path === image.path ? " active" : "";
      return `
        <button class="label-image-button${active}" type="button" data-label-index="${index}">
          <span>${image.path.split(/[\\\\/]/).pop()}</span>
          <small>${labelSummary(image)}</small>
        </button>
      `;
    })
    .join("");
  list.querySelectorAll("[data-label-index]").forEach((button) => {
    button.addEventListener("click", () => selectLabelImage(Number(button.dataset.labelIndex)));
  });
}

function setLabelActionsEnabled(enabled) {
  $("undo-label-box").disabled = !enabled;
  $("clear-label-boxes").disabled = !enabled;
  $("save-labels").disabled = !enabled;
}

async function loadLabelImages() {
  const response = await fetch("/api/labeling/images");
  const payload = await response.json();
  labelState.images = (payload.images || []).filter((image) => image.path.includes("data/training/images/"));
  renderLabelImageList();
}

function promptLines() {
  return $("sam3-prompts").value
    .split(/[\n,]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function sam3Confidence() {
  return Number($("sam3-confidence").value || sam3State.status?.confidence || 0.25);
}

function setSam3ConfidenceLabel() {
  $("sam3-confidence-value").textContent = `>= ${sam3Confidence().toFixed(2)}`;
}

function renderSam3Status() {
  const status = sam3State.status;
  if (!status) return;
  const pill = $("sam3-panel-pill");
  if (status.available) {
    pill.textContent = "Bereit";
    pill.classList.remove("warn");
  } else if (status.enabled) {
    pill.textContent = "Setup fehlt";
    pill.classList.add("warn");
  } else {
    pill.textContent = "Optional";
    pill.classList.remove("warn");
  }
  setResultRows("sam3-status-detail", [
    { text: status.reason, kind: status.available ? "success" : "warn" },
    { text: `Modell: ${status.model_path || "nicht gesetzt"}` },
    { text: `Dependency: ${status.dependency_available ? "installiert" : "fehlt"} | Geraet: ${status.device || "auto"}` },
  ]);
  if (!$("sam3-prompts").value.trim()) {
    $("sam3-prompts").value = (status.prompts && status.prompts.length ? status.prompts : ["fish"]).join("\n");
  }
  const confidenceInput = $("sam3-confidence");
  const configuredConfidence = Number(status.confidence ?? 0.25);
  confidenceInput.min = configuredConfidence.toFixed(2);
  if (!confidenceInput.dataset.touched || Number(confidenceInput.value) < configuredConfidence) {
    confidenceInput.value = configuredConfidence.toFixed(2);
  }
  setSam3ConfidenceLabel();
}

function renderSam3Images() {
  const select = $("sam3-image-select");
  const previousValue = sam3State.currentImagePath || select.value;
  select.replaceChildren();
  const canRun = Boolean(sam3State.status?.available && sam3State.images.length);
  if (!sam3State.images.length) {
    sam3State.currentImagePath = "";
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "Keine Bilder importiert";
    select.appendChild(option);
    select.disabled = true;
    $("run-sam3-preview").disabled = true;
    $("run-sam3-analyze").disabled = true;
    return;
  }
  sam3State.images.forEach((image) => {
    const option = document.createElement("option");
    option.value = image.path;
    const fileName = image.path.split(/[\\/]/).pop();
    option.textContent = `${fileName} (${labelSummary(image)})`;
    select.appendChild(option);
  });
  if (previousValue && sam3State.images.some((image) => image.path === previousValue)) {
    select.value = previousValue;
  }
  sam3State.currentImagePath = select.value;
  select.disabled = false;
  $("run-sam3-preview").disabled = !canRun;
  $("run-sam3-analyze").disabled = !canRun;
}

async function loadSam3Panel() {
  const [statusResponse, imagesResponse] = await Promise.all([
    fetch("/api/sam3/status"),
    fetch("/api/images"),
  ]);
  sam3State.status = await statusResponse.json();
  const imagesPayload = await imagesResponse.json();
  sam3State.images = (imagesPayload.images || []).filter((image) => !image.path.includes("data/training/images/"));
  renderSam3Status();
  renderSam3Images();
}

function renderSam3Boxes(boxes) {
  const list = $("sam3-box-list");
  list.replaceChildren();
  if (!boxes.length) {
    const empty = document.createElement("div");
    empty.className = "result-row";
    empty.textContent = "Keine Treffer fuer die aktuellen Prompts.";
    list.appendChild(empty);
    return;
  }
  boxes.forEach((box, index) => {
    const row = document.createElement("div");
    row.className = "sam3-box-row";
    const label = document.createElement("strong");
    label.textContent = `${index + 1}. ${box.label}`;
    const meta = document.createElement("span");
    meta.textContent = `Conf ${Number(box.confidence).toFixed(2)} | x ${Math.round(box.x)}, y ${Math.round(box.y)}`;
    row.append(label, meta);
    list.appendChild(row);
  });
}

async function runSam3Preview() {
  const imagePath = $("sam3-image-select").value;
  if (!imagePath) {
    setResultRows("sam3-result", [{ text: "Bitte zuerst ein Bild importieren oder auswaehlen.", kind: "warn" }]);
    return;
  }
  sam3State.currentImagePath = imagePath;
  $("run-sam3-preview").disabled = true;
  $("run-sam3-analyze").disabled = true;
  setResultRows("sam3-result", [{ text: "SAM3 Preview laeuft...", kind: "success" }]);
  let response;
  let payload;
  try {
    await withBusy("SAM3 wertet Bild aus", "Preview-Overlay wird mit den aktuellen Text-Prompts erzeugt.", async () => {
      response = await fetch("/api/sam3/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_path: imagePath,
          prompts: promptLines(),
          confidence: sam3Confidence(),
          save_overlay: true,
        }),
      });
      payload = await response.json();
    });
  } catch (error) {
    setResultRows("sam3-result", [{ text: `SAM3 Preview fehlgeschlagen: ${error}`, kind: "warn" }]);
    renderSam3Images();
    return;
  }
  renderSam3Images();
  if (!response.ok) {
    const detail = payload.detail || {};
    const reason = typeof detail === "string" ? detail : detail.reason || "SAM3 Preview fehlgeschlagen";
    setResultRows("sam3-result", [
      { text: reason, kind: "warn" },
      { text: typeof detail === "object" && detail.model_path ? `Erwartete Datei: ${detail.model_path}` : "Pruefe config.yaml und sam3.pt." },
    ]);
    return;
  }
  $("sam3-preview-image").src = `${payload.overlay_url || payload.image_url}?t=${Date.now()}`;
  $("sam3-count").textContent = `${payload.fish_count} Treffer`;
  renderSam3Boxes(payload.boxes || []);
  setResultRows("sam3-result", [
    { text: `${payload.fish_count} Treffer mit Prompts: ${payload.prompts.join(", ")}`, kind: "success" },
    { text: `Confidence-Schwelle: >= ${Number(payload.confidence_threshold || sam3Confidence()).toFixed(2)}` },
    { text: `Durchschnittliche Confidence: ${Number(payload.model_confidence || 0).toFixed(2)}` },
    { text: `Overlay: ${payload.overlay_path}` },
  ]);
}

async function importSam3Images(event) {
  event.preventDefault();
  const files = $("sam3-upload-images").files;
  if (!files.length) {
    setResultRows("sam3-result", [{ text: "Bitte zuerst ein oder mehrere Bilder auswaehlen.", kind: "warn" }]);
    return;
  }
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  form.append("analyze", "false");

  let response;
  let result;
  try {
    await withBusy("Bilder werden importiert", "Die Dateien werden lokal fuer SAM3 abgelegt.", async () => {
      response = await fetch("/api/import/test-images", { method: "POST", body: form });
      result = await response.json();
    });
  } catch (error) {
    setResultRows("sam3-result", [{ text: `Import fehlgeschlagen: ${error}`, kind: "warn" }]);
    return;
  }

  renderImportResult("sam3-result", result, "test");
  if (!response.ok) return;
  await loadSam3Panel();
  const firstPath = result.imported?.[0]?.stored_path;
  if (firstPath) {
    sam3State.currentImagePath = firstPath;
    $("sam3-image-select").value = firstPath;
    $("sam3-preview-image").src = `${mediaPath(firstPath)}?t=${Date.now()}`;
    $("sam3-count").textContent = "Bereit";
    renderSam3Boxes([]);
  }
  $("sam3-upload-images").value = "";
}

async function runSam3Analyze() {
  const imagePath = $("sam3-image-select").value;
  if (!imagePath) {
    setResultRows("sam3-result", [{ text: "Bitte zuerst ein Bild importieren oder auswaehlen.", kind: "warn" }]);
    return;
  }
  sam3State.currentImagePath = imagePath;
  $("run-sam3-preview").disabled = true;
  $("run-sam3-analyze").disabled = true;
  setResultRows("sam3-result", [{ text: "SAM3 Analyse laeuft und wird als Beobachtung gespeichert...", kind: "success" }]);
  let response;
  let payload;
  try {
    await withBusy("SAM3 analysiert Bild", "Die Auswertung kann auf CPU beim ersten Bild etwa 20 Sekunden dauern.", async () => {
      response = await fetch("/api/analyze-path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          path: imagePath,
          sam3_confidence: sam3Confidence(),
          sam3_prompts: promptLines(),
        }),
      });
      payload = await response.json();
    });
  } catch (error) {
    setResultRows("sam3-result", [{ text: `Analyse fehlgeschlagen: ${error}`, kind: "warn" }]);
    renderSam3Images();
    return;
  }
  renderSam3Images();
  if (!response.ok) {
    setResultRows("sam3-result", [{ text: payload.detail || "Analyse fehlgeschlagen", kind: "warn" }]);
    return;
  }
  $("sam3-preview-image").src = `${mediaPath(payload.overlay_path || payload.image_path)}?t=${Date.now()}`;
  $("sam3-count").textContent = `${payload.fish_count ?? 0} Treffer`;
  renderSam3Boxes(payload.boxes || []);
  setResultRows("sam3-result", [
    { text: `Beobachtung gespeichert: ${payload.fish_count ?? 0} Treffer`, kind: "success" },
    { text: `Confidence-Schwelle: >= ${sam3Confidence().toFixed(2)}` },
    { text: `Modell-Confidence: ${Number(payload.model_confidence || 0).toFixed(2)} | Aktivitaet: ${Number(payload.activity_index || 0).toFixed(3)}` },
    { text: `Flags: ${payload.flags && payload.flags.length ? payload.flags.join(", ") : "keine"}` },
  ]);
  await refresh();
}

function className(classId) {
  const item = labelState.classes.find((entry) => entry.id === Number(classId));
  return item ? item.name : `class_${classId}`;
}

function activeClass() {
  const item = labelState.classes.find((entry) => entry.id === Number(labelState.activeClassId));
  return item || { id: 0, name: "fish" };
}

function renderLabelClasses() {
  const select = $("label-class-select");
  select.innerHTML = labelState.classes
    .map((item) => `<option value="${item.id}">${item.id}: ${item.name}</option>`)
    .join("");
  select.value = String(labelState.activeClassId);
}

async function loadLabelClasses() {
  const response = await fetch("/api/labeling/classes");
  const payload = await response.json();
  labelState.classes = payload.classes || [{ id: 0, name: "fish" }];
  if (!labelState.classes.some((item) => item.id === Number(labelState.activeClassId))) {
    labelState.activeClassId = labelState.classes[0]?.id ?? 0;
  }
  renderLabelClasses();
}

function canvasPoint(event) {
  const canvas = $("label-canvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function normalizeBox(rawBox) {
  const canvas = $("label-canvas");
  const x1 = Math.max(0, Math.min(canvas.width, Math.min(rawBox.x1, rawBox.x2)));
  const y1 = Math.max(0, Math.min(canvas.height, Math.min(rawBox.y1, rawBox.y2)));
  const x2 = Math.max(0, Math.min(canvas.width, Math.max(rawBox.x1, rawBox.x2)));
  const y2 = Math.max(0, Math.min(canvas.height, Math.max(rawBox.y1, rawBox.y2)));
  const width = x2 - x1;
  const height = y2 - y1;
  if (width < 8 || height < 8) return null;
  return {
    class_id: activeClass().id,
    label: activeClass().name,
    x: (x1 + width / 2) / canvas.width,
    y: (y1 + height / 2) / canvas.height,
    width: width / canvas.width,
    height: height / canvas.height,
  };
}

function denormalizeBox(box) {
  const canvas = $("label-canvas");
  const width = box.width * canvas.width;
  const height = box.height * canvas.height;
  return {
    x: box.x * canvas.width - width / 2,
    y: box.y * canvas.height - height / 2,
    width,
    height,
  };
}

function drawLabelCanvas() {
  const canvas = $("label-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#f7faf9";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (labelState.imageElement) {
    ctx.drawImage(labelState.imageElement, 0, 0, canvas.width, canvas.height);
  }

  function drawBox(box, preview = false) {
    const rect = denormalizeBox(box);
    ctx.font = "14px system-ui";
    ctx.lineWidth = preview ? 2 : 3;
    ctx.strokeStyle = preview ? "#d96a4b" : "#008490";
    ctx.fillStyle = preview ? "rgba(217, 106, 75, 0.08)" : "rgba(0, 132, 144, 0.1)";
    ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
    ctx.fillStyle = preview ? "#d96a4b" : "#07545d";
    const label = box.label || className(box.class_id);
    const labelWidth = Math.max(54, ctx.measureText(label).width + 18);
    ctx.fillRect(rect.x, Math.max(0, rect.y - 22), labelWidth, 22);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, rect.x + 8, Math.max(15, rect.y - 6));
  }

  labelState.boxes.forEach((box) => drawBox(box));
  if (labelState.preview) drawBox(labelState.preview, true);
  $("label-count").textContent = `${labelState.boxes.length} Box${labelState.boxes.length === 1 ? "" : "es"}`;
}

async function selectLabelImage(index) {
  const image = labelState.images[index];
  if (!image) return;
  labelState.currentImage = image;
  setLabelActionsEnabled(true);
  $("label-current-title").textContent = image.path.split(/[\\/]/).pop();
  $("label-result").innerHTML = "";

  const labelsResponse = await fetch(`/api/labeling/labels?image_path=${encodeURIComponent(image.path)}`);
  const labels = await labelsResponse.json();
  labelState.boxes = labels.boxes || [];

  const img = new Image();
  img.onload = () => {
    const canvas = $("label-canvas");
    const maxWidth = 960;
    const scale = Math.min(1, maxWidth / img.naturalWidth);
    canvas.width = Math.max(320, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(220, Math.round(img.naturalHeight * scale));
    labelState.imageElement = img;
    drawLabelCanvas();
  };
  img.src = image.url;
  renderLabelImageList();
}

async function saveLabels() {
  if (!labelState.currentImage) {
    $("label-result").innerHTML = '<div class="result-row warn">Bitte zuerst ein Bild auswaehlen.</div>';
    return;
  }
  const response = await fetch("/api/labeling/labels", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_path: labelState.currentImage.path,
      boxes: labelState.boxes,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    $("label-result").innerHTML = `<div class="result-row warn">${payload.detail || "Speichern fehlgeschlagen"}</div>`;
    return;
  }
  $("label-result").innerHTML = `<div class="result-row success">${payload.boxes.length} Labels gespeichert: ${payload.label_path}</div>`;
  await loadLabelImages();
}

function numberOrDash(value, digits = 1) {
  if (value === null || value === undefined) return "--";
  return Number(value).toFixed(digits);
}

function setLatest(summary) {
  const latest = summary.latest;
  if (!latest) return;
  $("latest-time").textContent = fmtTime(latest.timestamp);
  $("camera-image").src = mediaPath(latest.overlay_path || latest.image_path);
  $("water-level").textContent = `${numberOrDash(latest.water_level_cm, 1)} cm`;
  $("water-confidence").textContent = `Confidence ${numberOrDash(latest.water_level_confidence, 2)}`;
  $("fish-count").textContent = latest.fish_count ?? "--";
  $("model-confidence").textContent = `Modell ${numberOrDash(latest.model_confidence, 2)}`;
  $("activity-index").textContent = numberOrDash(latest.activity_index, 3);
  $("status-flags").textContent = latest.flags.length ? latest.flags.join(", ") : "Keine Flags";
  $("camera-fish-badge").textContent = `${latest.fish_count ?? "--"} Fish`;
  $("camera-activity-badge").textContent = `Activity ${numberOrDash(latest.activity_index, 3)}`;
}

function renderTable(observations) {
  $("observations").innerHTML = observations
    .slice()
    .reverse()
    .slice(0, 12)
    .map((item) => {
      const status = item.flags.length ? item.flags.join(", ") : "ok";
      const klass = item.flags.length ? "status-warn" : "status-ok";
      return `
        <tr>
          <td>${fmtTime(item.timestamp)}</td>
          <td>${numberOrDash(item.water_level_cm, 1)} cm</td>
          <td>${item.fish_count ?? "--"}</td>
          <td>${numberOrDash(item.activity_index, 3)}</td>
          <td class="${klass}">${status}</td>
        </tr>
      `;
    })
    .join("");
}

function renderChart(observations) {
  const svg = $("trend-chart");
  const width = 420;
  const height = 220;
  const pad = { left: 42, right: 18, top: 30, bottom: 28 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const water = observations.map((item) => item.water_level_cm).filter((value) => value !== null);
  const fish = observations.map((item) => item.fish_count ?? 0);
  const activity = observations.map((item) => Number((item.activity_index * 100).toFixed(2)));
  const waterMin = Math.min(...water, 0);
  const waterMax = Math.max(...water, 1);
  const secondaryMax = Math.max(...fish, ...activity, 1);

  function points(values, min, max) {
    const span = Math.max(0.01, max - min);
    return values
      .map((value, index) => {
        const x = pad.left + (index / Math.max(1, values.length - 1)) * plotWidth;
        const y = pad.top + (1 - (value - min) / span) * plotHeight;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }

  const times = observations.map((item) =>
    new Intl.DateTimeFormat("de-DE", { hour: "2-digit", minute: "2-digit" }).format(new Date(item.timestamp))
  );
  const first = times[0] || "--";
  const middle = times[Math.floor(times.length / 2)] || "--";
  const last = times[times.length - 1] || "--";

  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.innerHTML = `
    <rect x="0" y="0" width="${width}" height="${height}" fill="white"></rect>
    <g stroke="#edf2f0" stroke-width="1">
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left + plotWidth}" y2="${pad.top}"></line>
      <line x1="${pad.left}" y1="${pad.top + plotHeight / 2}" x2="${pad.left + plotWidth}" y2="${pad.top + plotHeight / 2}"></line>
      <line x1="${pad.left}" y1="${pad.top + plotHeight}" x2="${pad.left + plotWidth}" y2="${pad.top + plotHeight}"></line>
    </g>
    <polyline points="${points(observations.map((item) => item.water_level_cm ?? waterMin), waterMin, waterMax)}"
      fill="none" stroke="#008490" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"></polyline>
    <polyline points="${points(fish, 0, secondaryMax)}"
      fill="none" stroke="#265bbe" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"></polyline>
    <polyline points="${points(activity, 0, secondaryMax)}"
      fill="none" stroke="#d96a4b" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"></polyline>
    <g font-size="12" fill="#667578">
      <rect x="${pad.left}" y="8" width="8" height="8" fill="#008490"></rect>
      <text x="${pad.left + 12}" y="16">Wasser cm</text>
      <rect x="${pad.left + 110}" y="8" width="8" height="8" fill="#265bbe"></rect>
      <text x="${pad.left + 122}" y="16">Fische</text>
      <rect x="${pad.left + 185}" y="8" width="8" height="8" fill="#d96a4b"></rect>
      <text x="${pad.left + 197}" y="16">Aktivitaet x100</text>
      <text x="${pad.left}" y="${height - 8}">${first}</text>
      <text x="${pad.left + plotWidth / 2 - 22}" y="${height - 8}">${middle}</text>
      <text x="${pad.left + plotWidth - 36}" y="${height - 8}">${last}</text>
      <text x="2" y="${pad.top + 4}">${waterMax.toFixed(1)}</text>
      <text x="2" y="${pad.top + plotHeight + 4}">${waterMin.toFixed(1)}</text>
    </g>
  `;
}

function renderReport(report) {
  $("report-status").textContent = report.status;
  $("report-headline").textContent = report.headline;
  $("report-body").textContent = report.body;
  $("report-warnings").innerHTML = report.warnings.map((item) => `<div>${item}</div>`).join("");
  $("report-uncertainties").innerHTML = report.uncertainties.map((item) => `<div>${item}</div>`).join("");
}

function updateMonitor(status) {
  const running = Boolean(status.running);
  $("monitor-dot").classList.toggle("warn", !running && Boolean(status.last_error));
  $("monitor-state").textContent = running ? "Monitor live" : "Monitor bereit";
  $("monitor-detail").textContent = status.last_error || `Intervall ${status.interval_seconds}s`;
  $("live-indicator").textContent = running ? "Live" : "Bereit";
  $("live-indicator").classList.toggle("warn", Boolean(status.last_error));
}

function updateSam3(status) {
  appState.sam3Status = status;
  if (appState.currentViewId === "yolo-view") {
    $("sam3-status").textContent = "YOLO vorbereitet";
    $("sam3-status").classList.remove("warn");
    return;
  }
  if (!status) {
    $("sam3-status").textContent = "SAM3 pruefen";
    $("sam3-status").classList.remove("warn");
    return;
  }
  if (status.available) {
    $("sam3-status").textContent = "SAM3 aktiv";
    $("sam3-status").classList.remove("warn");
  } else if (status.enabled) {
    $("sam3-status").textContent = "SAM3 Setup fehlt";
    $("sam3-status").classList.add("warn");
  } else {
    $("sam3-status").textContent = "SAM3 optional";
    $("sam3-status").classList.remove("warn");
  }
}

async function refresh() {
  const [statusResponse, reportResponse, monitorResponse, sam3Response] = await Promise.all([
    fetch("/api/status?hours=24"),
    fetch("/api/report?hours=24"),
    fetch("/api/monitor/status"),
    fetch("/api/sam3/status"),
  ]);
  const status = await statusResponse.json();
  const report = await reportResponse.json();
  const monitor = await monitorResponse.json();
  const sam3 = await sam3Response.json();
  setLatest(status.summary);
  renderTable(status.observations);
  renderChart(status.observations);
  renderReport(report);
  updateMonitor(monitor);
  updateSam3(sam3);
}

$("refresh").addEventListener("click", refresh);
$("reset-demo").addEventListener("click", async () => {
  await fetch("/api/demo/reset", { method: "POST" });
  await refresh();
});
$("start-monitor").addEventListener("click", async () => {
  const response = await fetch("/api/monitor/start", { method: "POST" });
  updateMonitor(await response.json());
});
$("stop-monitor").addEventListener("click", async () => {
  const response = await fetch("/api/monitor/stop", { method: "POST" });
  updateMonitor(await response.json());
});

document.querySelectorAll("[data-view-target]").forEach((button) => {
  button.addEventListener("click", async () => {
    showView(button.dataset.viewTarget, button);
    if (button.dataset.viewTarget === "sam3-view") {
      await loadSam3Panel();
    }
    if (button.dataset.viewTarget === "yolo-view") {
      await showYoloTab("training-import-panel");
    }
  });
});

document.querySelectorAll("[data-import-tab]").forEach((button) => {
  button.addEventListener("click", () => showYoloTab(button.dataset.importTab));
});

$("label-class-select").addEventListener("change", (event) => {
  labelState.activeClassId = Number(event.target.value);
});

$("label-class-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const name = $("new-label-class").value.trim();
  if (!name) return;
  const response = await fetch("/api/labeling/classes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  const payload = await response.json();
  if (!response.ok) {
    $("label-result").innerHTML = `<div class="result-row warn">${payload.detail || "Klasse konnte nicht gespeichert werden"}</div>`;
    return;
  }
  labelState.classes = payload.classes;
  const created = labelState.classes.find((item) => item.name === name.toLowerCase().replaceAll(" ", "_"));
  labelState.activeClassId = created ? created.id : labelState.classes[labelState.classes.length - 1].id;
  $("new-label-class").value = "";
  renderLabelClasses();
  drawLabelCanvas();
});

$("training-data-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData();
  for (const file of $("training-images").files) {
    form.append("images", file);
  }
  for (const file of $("training-labels").files) {
    form.append("labels", file);
  }
  form.append("note", $("training-note").value);
  const response = await fetch("/api/import/training-data", { method: "POST", body: form });
  const result = await response.json();
  renderImportResult("training-import-result", result, "training");
  await loadLabelImages();
});

$("reload-label-images").addEventListener("click", loadLabelImages);
$("reload-sam3").addEventListener("click", loadSam3Panel);
$("sam3-upload-form").addEventListener("submit", importSam3Images);
$("sam3-confidence").addEventListener("input", (event) => {
  event.target.dataset.touched = "true";
  setSam3ConfidenceLabel();
});
$("sam3-image-select").addEventListener("change", (event) => {
  sam3State.currentImagePath = event.target.value;
  $("sam3-preview-image").src = event.target.value ? `${mediaPath(event.target.value)}?t=${Date.now()}` : "";
  $("sam3-count").textContent = event.target.value ? "Bereit" : "0 Treffer";
  renderSam3Boxes([]);
});
$("run-sam3-preview").addEventListener("click", runSam3Preview);
$("run-sam3-analyze").addEventListener("click", runSam3Analyze);
$("undo-label-box").addEventListener("click", () => {
  labelState.boxes.pop();
  drawLabelCanvas();
});
$("clear-label-boxes").addEventListener("click", () => {
  labelState.boxes = [];
  drawLabelCanvas();
});
$("save-labels").addEventListener("click", saveLabels);

$("label-canvas").addEventListener("pointerdown", (event) => {
  if (!labelState.currentImage || !labelState.imageElement) return;
  $("label-canvas").setPointerCapture(event.pointerId);
  labelState.drawing = true;
  labelState.start = canvasPoint(event);
  labelState.preview = null;
});

$("label-canvas").addEventListener("pointermove", (event) => {
  if (!labelState.drawing || !labelState.start) return;
  const point = canvasPoint(event);
  labelState.preview = normalizeBox({
    x1: labelState.start.x,
    y1: labelState.start.y,
    x2: point.x,
    y2: point.y,
  });
  drawLabelCanvas();
});

$("label-canvas").addEventListener("pointerup", (event) => {
  if (!labelState.drawing || !labelState.start) return;
  const point = canvasPoint(event);
  const box = normalizeBox({
    x1: labelState.start.x,
    y1: labelState.start.y,
    x2: point.x,
    y2: point.y,
  });
  if (box) labelState.boxes.push(box);
  labelState.drawing = false;
  labelState.start = null;
  labelState.preview = null;
  drawLabelCanvas();
});

$("label-canvas").addEventListener("pointercancel", () => {
  labelState.drawing = false;
  labelState.start = null;
  labelState.preview = null;
  drawLabelCanvas();
});

refresh().catch((error) => {
  $("report-headline").textContent = "Dashboard konnte nicht laden";
  $("report-body").textContent = String(error);
});
