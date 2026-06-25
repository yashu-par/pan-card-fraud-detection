// ── Element refs ────────────────────────────────────────────────────────────
const panImageInput   = document.getElementById("panImageInput");
const panPreview      = document.getElementById("panPreview");
const webcamVideo     = document.getElementById("webcamVideo");
const webcamCanvas    = document.getElementById("webcamCanvas");
const webcamPreview   = document.getElementById("webcamPreview");
const startCamBtn     = document.getElementById("startCamBtn");
const captureBtn      = document.getElementById("captureBtn");
const analyzeForm     = document.getElementById("analyzeForm");
const loadingMsg      = document.getElementById("loadingMsg");
const resultsPanel    = document.getElementById("resultsPanel");
const verdictBanner   = document.getElementById("verdictBanner");
const fieldsTable     = document.getElementById("fieldsTable");
const reasonsList     = document.getElementById("reasonsList");
const downloadReportBtn = document.getElementById("downloadReportBtn");
const analyzeBtn      = document.getElementById("analyzeBtn");

let webcamStream  = null;
let webcamDataUrl = null;

// ── PAN Image Preview ────────────────────────────────────────────────────────
panImageInput.addEventListener("change", () => {
  const file = panImageInput.files[0];
  if (file) {
    panPreview.src = URL.createObjectURL(file);
    panPreview.style.display = "block";
  }
});

// ── Webcam ───────────────────────────────────────────────────────────────────
startCamBtn.addEventListener("click", async () => {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcamVideo.srcObject = webcamStream;
    webcamVideo.style.display = "block";
    captureBtn.disabled = false;
    startCamBtn.textContent = "Camera On";
  } catch (e) {
    alert("Could not access webcam: " + e.message);
  }
});

captureBtn.addEventListener("click", () => {
  const ctx = webcamCanvas.getContext("2d");
  webcamCanvas.width  = webcamVideo.videoWidth  || 640;
  webcamCanvas.height = webcamVideo.videoHeight || 480;
  ctx.drawImage(webcamVideo, 0, 0);
  webcamDataUrl = webcamCanvas.toDataURL("image/jpeg", 0.9);
  webcamPreview.src = webcamDataUrl;
  webcamPreview.style.display = "block";
  captureBtn.textContent = "Recapture";
});

// ── Analyze Form Submit ──────────────────────────────────────────────────────
analyzeForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const file = panImageInput.files[0];
  if (!file) {
    alert("Please upload a PAN card image first.");
    return;
  }

  // Build FormData
  const formData = new FormData();
  formData.append("pan_image", file);
  if (webcamDataUrl) {
    formData.append("webcam_image", webcamDataUrl);
  }

  // Show loading, hide old results
  loadingMsg.style.display  = "block";
  loadingMsg.innerHTML = `
    <div style="text-align:center;padding:20px">
      <div style="font-size:1.2em;font-weight:bold;margin-bottom:10px">⏳ Analyzing PAN Card...</div>
      <div id="stepMsg" style="color:#555;font-size:0.95em">Step 1/4: Image forensics</div>
      <div style="margin-top:8px;color:#888;font-size:0.85em">
        First analysis takes 30-60 seconds (EasyOCR loading on CPU).<br>
        Subsequent scans are faster.
      </div>
    </div>
  `;
  // Cycle through step messages
  const steps = [
    'Step 1/4: Checking image authenticity...',
    'Step 2/4: Reading text with OCR...',
    'Step 3/4: Scanning QR code...',
    'Step 4/4: Finalizing results...'
  ];
  let stepIdx = 0;
  const stepEl = () => document.getElementById('stepMsg');
  const stepTimer = setInterval(() => {
    stepIdx = Math.min(stepIdx + 1, steps.length - 1);
    if (stepEl()) stepEl().textContent = steps[stepIdx];
  }, 12000);

  resultsPanel.style.display = "none";
  if (analyzeBtn) analyzeBtn.disabled = true;

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: formData });

    // Handle non-200 HTTP errors
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`Server error ${res.status}: ${errText}`);
    }

    const data = await res.json();

    clearInterval(stepTimer);
    loadingMsg.style.display = "none";
    loadingMsg.innerHTML = 'Analyzing... please wait';
    if (analyzeBtn) analyzeBtn.disabled = false;

    if (data.error) {
      alert("Analysis error: " + data.error);
      return;
    }

    renderResults(data);

    // Safe stats reload — only call if function exists (defined in main.js)
    if (typeof loadStats === "function") {
      loadStats();
    }

  } catch (err) {
    clearInterval(stepTimer);
    loadingMsg.style.display = "none";
    loadingMsg.innerHTML = 'Analyzing... please wait';
    if (analyzeBtn) analyzeBtn.disabled = false;
    console.error("Analysis failed:", err);
    alert("Analysis failed: " + err.message);
  }
});

// ── Render Results ───────────────────────────────────────────────────────────
function renderResults(data) {
  // Scroll to results
  resultsPanel.style.display = "block";
  resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });

  // ── Verdict Banner ─────────────────────────────────────────────────────────
  const score = typeof data.fraud_score === "number"
    ? Math.round(data.fraud_score)
    : data.fraud_score;

  verdictBanner.textContent  = `${data.verdict} — Fraud Score: ${score}%`;
  verdictBanner.className    = "verdict-banner " + (data.verdict || "UNKNOWN");

  // ── Fields Table ───────────────────────────────────────────────────────────
  const f   = data.extracted_fields   || {};
  const for_ = data.forensics         || {};
  const qr  = data.qr_results         || [];
  const face = data.face_result       || {};

  const faceMatchText = face.performed
    ? (face.match ? "✅ Match" : "❌ Mismatch")
    : "Not Performed";

  const faceSimilarityText = face.performed
    ? (face.similarity != null ? face.similarity.toFixed(2) : "N/A")
    : "Not Performed";

  fieldsTable.innerHTML = `
    <tr><td><strong>Verdict</strong></td>
        <td class="${data.verdict === 'FRAUD' ? 'text-danger' : 'text-success'}">
          <strong>${data.verdict}</strong></td></tr>
    <tr><td>PAN Number</td>    <td>${f.pan_number   || "Not Detected"}</td></tr>
    <tr><td>Name</td>          <td>${f.name         || "Not Detected"}</td></tr>
    <tr><td>Father's Name</td> <td>${f.father_name  || "Not Detected"}</td></tr>
    <tr><td>Date of Birth</td> <td>${f.dob          || "Not Detected"}</td></tr>
    <tr><td>Blur Score</td>    <td>${for_.blur_score != null ? for_.blur_score : "N/A"}</td></tr>
    <tr><td><strong>AI / Digital Fabrication</strong></td>
        <td class="${for_.ai_generated_suspect ? 'text-danger' : 'text-success'}" style="font-weight:bold">
          ${for_.ai_generated_suspect
            ? '🚨 YES — AI-Generated or Template Card'
            : '✅ NO — Appears to be a real photographed card'
          }</td></tr>
    <tr><td>Face Match</td>    <td>${faceMatchText}</td></tr>
    <tr><td>Face Similarity</td><td>${faceSimilarityText}</td></tr>
  `;

  // ── Reasons List ───────────────────────────────────────────────────────────
  reasonsList.innerHTML = "";
  const reasons = data.reasons || [];

  if (reasons.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No issues detected. All checks passed.";
    reasonsList.appendChild(li);
  } else {
    reasons.forEach(r => {
      const li = document.createElement("li");
      li.textContent = r;
      // Highlight actual fraud reasons (not warnings)
      const isWarning = r.toLowerCase().includes("weak signal")
        || r.toLowerCase().includes("common after")
        || r.toLowerCase().includes("not conclusive")
        || r.toLowerCase().includes("may be");
      li.style.color = isWarning ? "#b07d00" : "";  // amber for warnings
      reasonsList.appendChild(li);
    });
  }

  // ── Download Report ────────────────────────────────────────────────────────
  if (downloadReportBtn && data.scan_id) {
    downloadReportBtn.href = `/api/scan/${data.scan_id}/report`;
    downloadReportBtn.style.display = "inline-block";
  }
}