let loadedModels = false;
let currentImage = null;
let currentDetections = null;

window.addEventListener("DOMContentLoaded", async () => {
  const status = document.getElementById("statusMessage");
  status.textContent = "Status: Loading AI models...";

  try {
    await Promise.all([
      faceapi.nets.tinyFaceDetector.loadFromUri("/models"),
      faceapi.nets.faceLandmark68Net.loadFromUri("/models"),
      faceapi.nets.faceExpressionNet.loadFromUri("/models"),
      faceapi.nets.ageGenderNet.loadFromUri("/models/age_gender")
    ]);
    loadedModels = true;
    status.textContent = "Status: Models loaded. Upload an image.";
  } catch (e) {
    console.error("Model loading error:", e);
    status.textContent = "Status: Error loading models. Check /models path.";
  }

  setupUIHandlers();
});

function setupUIHandlers() {
  const imageUpload = document.getElementById("imageUpload");
  const inputImage = document.getElementById("inputImage");
  const overlay = document.getElementById("overlay");

  imageUpload.addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async () => {
      inputImage.src = reader.result;       // preview
      inputImage.onload = async () => {
        overlay.width = inputImage.width;
        overlay.height = inputImage.height;
        currentImage = inputImage;
        clearCanvas();
        document.getElementById("statusMessage").textContent =
          "Status: Detecting faces...";
        if (loadedModels) {
          await runBaseDetection();
        }
      };
    };
    reader.readAsDataURL(file);
  });

  document.getElementById("btnExpressions").addEventListener("click", onAnalyzeExpressions);
  document.getElementById("btnBeauty").addEventListener("click", onBeautyScore);
  document.getElementById("btnSymmetry").addEventListener("click", onSymmetry);
  document.getElementById("btnGoldenRatio").addEventListener("click", onGoldenRatio);
  document.getElementById("btnCountFaces").addEventListener("click", onCountFaces);

  document.getElementById("btnDownloadPDF").addEventListener("click", downloadPDF);
  document.getElementById("btnDownloadJPG").addEventListener("click", downloadJPG);
}

async function runBaseDetection() {
  if (!loadedModels || !currentImage) return;

  const options = new faceapi.TinyFaceDetectorOptions({
    inputSize: 320,
    scoreThreshold: 0.5
  });

  try {
    currentDetections = await faceapi
      .detectAllFaces(currentImage, options)
      .withFaceLandmarks()
      .withFaceExpressions();

    const overlay = document.getElementById("overlay");
    const resized = faceapi.resizeResults(currentDetections, {
      width: currentImage.width,
      height: currentImage.height
    });

    clearCanvas();
    faceapi.draw.drawDetections(overlay, resized);
    faceapi.draw.drawFaceLandmarks(overlay, resized);

    document.getElementById("facesCount").textContent =
      `Faces detected: ${currentDetections.length}`;
    document.getElementById("statusMessage").textContent =
      currentDetections.length > 0
        ? "Status: Faces detected."
        : "Status: No faces detected.";
  } catch (e) {
    console.error("Detection error:", e);
    document.getElementById("statusMessage").textContent =
      "Status: Error in detection. See console.";
  }
}

// report + buttons (same as previous answer) -------------------
function setReport(html) {
  document.getElementById("reportContent").innerHTML = html;
}

function ensureImageAndDetections() {
  if (!currentImage) {
    alert("Please upload an image first.(Image should be front-faced)");
    return false;
  }
  if (!currentDetections || currentDetections.length === 0) {
    alert("No faces detected yet.");
    return false;
  }
  return true;
}

function onAnalyzeExpressions() {
  if (!ensureImageAndDetections()) return;
  let html = "<p class='metric'><span class='metric-title'>Expressions per face</span></p>";
  currentDetections.forEach((det, i) => {
    const ex = det.expressions;
    const top = Object.keys(ex).reduce((a, b) => (ex[a] > ex[b] ? a : b));
    html += `<div class="metric">
      <div class="metric-title">Face ${i + 1}</div>
      <div class="metric-value">Dominant expression: ${top}</div>
      <div class="metric-note">${Object.entries(ex)
        .map(([k, v]) => `${k}: ${v.toFixed(2)}`)
        .join(", ")}</div>
    </div>`;
  });
  setReport(html);
}

function onBeautyScore() {
  if (!ensureImageAndDetections()) return;
  let html = "<p class='metric'><span class='metric-title'>Estimated Beauty Score (0–100)</span></p>";
  currentDetections.forEach((det, index) => {
    const lm = det.landmarks;
    const jaw = lm.getJawOutline();
    const leftJaw = jaw[0];
    const rightJaw = jaw[jaw.length - 1];
    const nose = lm.getNose()[3];
    const dxLeft = nose.x - leftJaw.x;
    const dxRight = rightJaw.x - nose.x;
    const symmetryRatio = Math.min(dxLeft, dxRight) / Math.max(dxLeft, dxRight);
    const leftEye = lm.getLeftEye();
    const rightEye = lm.getRightEye();
    const eyeDist = distance(leftEye[3], rightEye[0]);
    const faceWidth = distance(leftJaw, rightJaw);
    const prop = eyeDist / faceWidth;
    const symmetryScore = symmetryRatio * 50;
    const propScore = (1 - Math.abs(prop - 0.46)) * 50;
    let beauty = symmetryScore + propScore;
    beauty = Math.max(0, Math.min(100, beauty));
    html += `<div class="metric">
      <div class="metric-title">Face ${index + 1}</div>
      <div class="metric-value">Beauty score: ${beauty.toFixed(1)} / 100</div>
      <div class="metric-note">Simple heuristic using symmetry and proportions.</div>
    </div>`;
  });
  setReport(html);
}

function onSymmetry() {
  if (!ensureImageAndDetections()) return;
  let html = "<p class='metric'><span class='metric-title'>Face Symmetry Score (0–1)</span></p>";
  currentDetections.forEach((det, index) => {
    const lm = det.landmarks;
    const jaw = lm.getJawOutline();
    const leftJaw = jaw[0];
    const rightJaw = jaw[jaw.length - 1];
    const nose = lm.getNose()[3];
    const dxLeft = nose.x - leftJaw.x;
    const dxRight = rightJaw.x - nose.x;
    const symmetryRatio = Math.min(dxLeft, dxRight) / Math.max(dxLeft, dxRight);
    html += `<div class="metric">
      <div class="metric-title">Face ${index + 1}</div>
      <div class="metric-value">Symmetry score: ${symmetryRatio.toFixed(3)}</div>
      <div class="metric-note">Closer to 1 means more symmetric.</div>
    </div>`;
  });
  setReport(html);
}

function onGoldenRatio() {
  if (!ensureImageAndDetections()) return;
  const PHI = 1.618;
  let html = "<p class='metric'><span class='metric-title'>Golden Ratio Approximation</span></p>";
  currentDetections.forEach((det, index) => {
    const lm = det.landmarks;
    const jaw = lm.getJawOutline();
    const topNose = lm.getNose()[0];
    const chin = jaw[jaw.length - 1];
    const eyeLine = averagePoint(lm.getLeftEye()[1], lm.getRightEye()[2]);
    const faceHeight = distance(topNose, chin);
    const upperPart = distance(eyeLine, chin);
    const ratio = faceHeight / upperPart;
    const diff = Math.abs(ratio - PHI);
    html += `<div class="metric">
      <div class="metric-title">Face ${index + 1}</div>
      <div class="metric-value">Face ratio: ${ratio.toFixed(3)} (ideal ≈ ${PHI})</div>
      <div class="metric-note">Difference from golden ratio: ${diff.toFixed(3)}.</div>
    </div>`;
  });
  setReport(html);
}

function onCountFaces() {
  if (!currentImage || !currentDetections) {
    alert("Upload image and wait for detection.");
    return;
  }
  const count = currentDetections.length;
  setReport(
    `<div class="metric">
      <div class="metric-title">Faces in image</div>
      <div class="metric-value">${count} face(s) detected</div>
      <div class="metric-note">Using tiny face detector.</div>
    </div>`
  );
}

// export + helpers ---------------------------------
function downloadPDF() {
  const report = document.getElementById("report-card");
  if (!report) return;
  const opt = {
    margin: 10,
    filename: "face-analysis-report.pdf",
    image: { type: "jpeg", quality: 0.98 },
    html2canvas: { scale: 2, useCORS: true },
    jsPDF: { unit: "mm", format: "a4", orientation: "portrait" }
  };
  html2pdf().from(report).set(opt).save();
}

function downloadJPG() {
  const img = document.getElementById("inputImage");
  const overlay = document.getElementById("overlay");
  if (!img.src) {
    alert("Upload an image first.");
    return;
  }
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = img.width;
  tempCanvas.height = img.height;
  const ctx = tempCanvas.getContext("2d");
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, tempCanvas.width, tempCanvas.height);
  ctx.drawImage(img, 0, 0);
  ctx.drawImage(overlay, 0, 0);
  const link = document.createElement("a");
  link.download = "face-analysis-image.jpg";
  link.href = tempCanvas.toDataURL("image/jpeg", 0.95);
  link.click();
}

function distance(p1, p2) {
  const dx = p1.x - p2.x;
  const dy = p1.y - p2.y;
  return Math.sqrt(dx * dx + dy * dy);
}

function averagePoint(p1, p2) {
  return { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };
}

function clearCanvas() {
  const overlay = document.getElementById("overlay");
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

