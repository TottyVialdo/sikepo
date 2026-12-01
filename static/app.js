/**
 * AutoVision AI - Client-Side Controller
 * PyTorch CNN Vehicle Detection Web App
 */

// Configuration
const API_BASE_URL = window.location.origin;
const ENDPOINTS = {
  detect: `${API_BASE_URL}/api/detect`,
  health: `${API_BASE_URL}/api/health`,
  reload: `${API_BASE_URL}/api/reload`
};

const CLASS_ICONS = {
  'Mobil': 'fa-car',
  'Sepeda Motor': 'fa-motorcycle',
  'Bus': 'fa-bus',
  'Truk': 'fa-truck',
  'car': 'fa-car',
  'motorcycle': 'fa-motorcycle',
  'bus': 'fa-bus',
  'truck': 'fa-truck'
};

const CLASS_COLORS = {
  'Mobil': 'fill-blue',
  'Sepeda Motor': 'fill-emerald',
  'Bus': 'fill-amber',
  'Truk': 'fill-purple',
  'car': 'fill-blue',
  'motorcycle': 'fill-emerald',
  'bus': 'fill-amber',
  'truck': 'fill-purple'
};

// Global State
let activeTab = 'upload-tab';
let selectedFile = null;
let isScanning = false;
let webcamStream = null;
let webcamInterval = null;
let isWebcamRunning = false;
let autoDetectEnabled = true;
let audioAlertEnabled = false;
let totalDetections = 0;
let lastFrameTime = performance.now();
let fpsCounter = 0;
let fpsTimer = null;
let facingMode = 'user'; // 'user' or 'environment'

// DOM Elements
const elements = {
  // Tabs
  tabBtns: document.querySelectorAll('.nav-tab'),
  tabPanes: document.querySelectorAll('.tab-pane'),
  
  // Status Badge
  statusBadge: document.getElementById('api-status-badge'),
  statusText: document.getElementById('api-status-text'),
  
  // Upload Tab
  dropZone: document.getElementById('drop-zone'),
  fileInput: document.getElementById('file-input'),
  browseBtn: document.getElementById('browse-btn'),
  dropZonePrompt: document.getElementById('drop-zone-prompt'),
  previewContainer: document.getElementById('preview-container'),
  imagePreview: document.getElementById('image-preview'),
  previewFilename: document.getElementById('preview-filename'),
  previewFilesize: document.getElementById('preview-filesize'),
  clearUploadBtn: document.getElementById('clear-upload-btn'),
  analyzeBtn: document.getElementById('analyze-btn'),
  sampleBtns: document.querySelectorAll('.sample-btn'),
  
  // Results Elements
  resultsEmpty: document.getElementById('results-empty'),
  resultsLoading: document.getElementById('results-loading'),
  resultsContent: document.getElementById('results-content'),
  inferenceTimeBadge: document.getElementById('inference-time-badge'),
  inferenceTime: document.getElementById('inference-time'),
  topCard: document.getElementById('top-card'),
  topIcon: document.getElementById('top-icon'),
  topIconWrapper: document.getElementById('top-icon-wrapper'),
  topClassName: document.getElementById('top-class-name'),
  topConfidenceTag: document.getElementById('top-confidence-tag'),
  topStatusIndicator: document.getElementById('top-status-indicator'),
  probList: document.getElementById('prob-list'),
  resArch: document.getElementById('res-arch'),
  resResolution: document.getElementById('res-resolution'),
  resDevice: document.getElementById('res-device'),
  resStatus: document.getElementById('res-status'),
  
  // Webcam Elements
  webcamVideo: document.getElementById('webcam-video'),
  webcamCanvas: document.getElementById('webcam-canvas'),
  overlayCanvas: document.getElementById('overlay-canvas'),
  webcamPlaceholder: document.getElementById('webcam-placeholder'),
  startWebcamBtn: document.getElementById('start-webcam-btn'),
  stopWebcamBtn: document.getElementById('stop-webcam-btn'),
  snapWebcamBtn: document.getElementById('snap-webcam-btn'),
  flipCameraBtn: document.getElementById('flip-camera-btn'),
  liveHud: document.getElementById('live-hud'),
  liveFps: document.getElementById('live-fps'),
  liveLatency: document.getElementById('live-latency'),
  hudVehicleName: document.getElementById('hud-vehicle-name'),
  hudVehicleConf: document.getElementById('hud-vehicle-conf'),
  hudVehicleIcon: document.getElementById('hud-vehicle-icon'),
  autoDetectToggle: document.getElementById('auto-detect-toggle'),
  audioAlertToggle: document.getElementById('audio-alert-toggle'),
  detectionCountBadge: document.getElementById('detection-count-badge'),
  liveProbList: document.getElementById('live-prob-list'),
  historyList: document.getElementById('history-list'),
  clearHistoryBtn: document.getElementById('clear-history-btn'),
  
  // Metrics Elements
  metricAcc: document.getElementById('metric-acc'),
  metricPrec: document.getElementById('metric-prec'),
  metricRec: document.getElementById('metric-rec'),
  metricF1: document.getElementById('metric-f1'),
};

// ─── Initialize Application ──────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  setupTabNavigation();
  setupUploadHandlers();
  setupSampleHandlers();
  setupWebcamHandlers();
  checkApiHealth();
  setInterval(checkApiHealth, 8000);
});

// ─── Tab Navigation ──────────────────────────────────────────────────────────
function setupTabNavigation() {
  elements.tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');
      
      elements.tabBtns.forEach(b => b.classList.remove('active'));
      elements.tabPanes.forEach(p => p.classList.remove('active'));
      
      btn.classList.add('active');
      const pane = document.getElementById(targetTab);
      if (pane) pane.classList.add('active');
      activeTab = targetTab;

      // Auto start webcam if switching to webcam tab
      if (targetTab === 'webcam-tab' && !isWebcamRunning) {
        // Leave placeholder until clicked
      }
    });
  });
}

// ─── API Health Check ────────────────────────────────────────────────────────
async function checkApiHealth() {
  try {
    const res = await fetch(ENDPOINTS.health);
    if (!res.ok) throw new Error('API down');
    const data = await res.json();
    
    elements.statusBadge.className = 'status-badge online';
    elements.statusText.textContent = data.model_loaded ? 'Model Aktif' : 'Memuat Model...';
    
    if (data.img_size) {
      elements.resResolution.textContent = `${data.img_size[0]} × ${data.img_size[1]}`;
    }
    if (data.device) {
      elements.resDevice.textContent = data.device.toUpperCase();
    }
    if (data.test_accuracy) {
      elements.resStatus.textContent = data.test_accuracy;
    }
    if (data.model_type) {
      elements.resArch.textContent = data.model_type;
    }

    if (data.metrics) {
      if (elements.metricAcc && data.metrics.accuracy) elements.metricAcc.textContent = data.metrics.accuracy;
      if (elements.metricPrec && data.metrics.precision) elements.metricPrec.textContent = data.metrics.precision;
      if (elements.metricRec && data.metrics.recall) elements.metricRec.textContent = data.metrics.recall;
      if (elements.metricF1 && data.metrics.f1) elements.metricF1.textContent = data.metrics.f1;
    }
  } catch (err) {
    elements.statusBadge.className = 'status-badge offline';
    elements.statusText.textContent = 'API Disconnected';
  }
}

// ─── Upload Image Handlers ───────────────────────────────────────────────────
function setupUploadHandlers() {
  elements.browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    elements.fileInput.click();
  });

  elements.dropZone.addEventListener('click', () => {
    elements.fileInput.click();
  });

  elements.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFileSelected(e.target.files[0]);
    }
  });

  // Drag & Drop
  ['dragenter', 'dragover'].forEach(name => {
    elements.dropZone.addEventListener(name, (e) => {
      e.preventDefault();
      elements.dropZone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(name => {
    elements.dropZone.addEventListener(name, (e) => {
      e.preventDefault();
      elements.dropZone.classList.remove('dragover');
    });
  });

  elements.dropZone.addEventListener('drop', (e) => {
    if (e.dataTransfer.files.length > 0) {
      handleFileSelected(e.dataTransfer.files[0]);
    }
  });

  // Clear / Reset
  elements.clearUploadBtn.addEventListener('click', resetUploadUI);

  // Analyze Button
  elements.analyzeBtn.addEventListener('click', analyzeSelectedImage);
}

function handleFileSelected(file) {
  if (!file.type.startsWith('image/')) {
    alert('Harap pilih file gambar valid (JPG, PNG, WEBP, dsb)!');
    return;
  }

  selectedFile = file;
  elements.previewFilename.textContent = file.name;
  elements.previewFilesize.textContent = formatBytes(file.size);

  const reader = new FileReader();
  reader.onload = (e) => {
    elements.imagePreview.src = e.target.result;
    elements.dropZonePrompt.classList.add('hidden');
    elements.previewContainer.classList.remove('hidden');
    elements.analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

function resetUploadUI() {
  selectedFile = null;
  elements.fileInput.value = '';
  elements.imagePreview.src = '';
  elements.previewContainer.classList.add('hidden');
  elements.dropZonePrompt.classList.remove('hidden');
  elements.analyzeBtn.disabled = true;
  
  elements.resultsEmpty.classList.remove('hidden');
  elements.resultsLoading.classList.add('hidden');
  elements.resultsContent.classList.add('hidden');
  elements.inferenceTimeBadge.classList.add('hidden');
}

// ─── Sample Image Generators ─────────────────────────────────────────────────
function setupSampleHandlers() {
  elements.sampleBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const type = btn.getAttribute('data-type');
      loadSampleVehicle(type);
    });
  });
}

function loadSampleVehicle(type) {
  // Generate sample image via Canvas drawing with realistic silhouettes/colors
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');

  // Background
  const grad = ctx.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0, '#2d3748');
  grad.addColorStop(1, '#1a202c');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 256);

  // Road
  ctx.fillStyle = '#4a5568';
  ctx.fillRect(0, 180, 256, 76);
  ctx.fillStyle = '#cbd5e0';
  ctx.fillRect(40, 220, 60, 6);
  ctx.fillRect(160, 220, 60, 6);

  if (type === 'car') {
    // Mobil Sedan Merah
    ctx.fillStyle = '#e53e3e';
    ctx.beginPath();
    ctx.roundRect(40, 120, 176, 50, 8);
    ctx.fill();
    // Cabin
    ctx.beginPath();
    ctx.moveTo(70, 120);
    ctx.lineTo(95, 80);
    ctx.lineTo(165, 80);
    ctx.lineTo(190, 120);
    ctx.closePath();
    ctx.fill();
    // Windows
    ctx.fillStyle = '#63b3ed';
    ctx.beginPath();
    ctx.moveTo(98, 85);
    ctx.lineTo(125, 85);
    ctx.lineTo(125, 115);
    ctx.lineTo(76, 115);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(132, 85);
    ctx.lineTo(162, 85);
    ctx.lineTo(182, 115);
    ctx.lineTo(132, 115);
    ctx.closePath();
    ctx.fill();
    // Wheels
    ctx.fillStyle = '#1a202c';
    ctx.beginPath(); ctx.arc(75, 170, 18, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(180, 170, 18, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath(); ctx.arc(75, 170, 8, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(180, 170, 8, 0, Math.PI * 2); ctx.fill();

  } else if (type === 'motorcycle') {
    // Sepeda Motor Sport Hijau
    ctx.fillStyle = '#38a169';
    // Body frame
    ctx.beginPath();
    ctx.moveTo(70, 140);
    ctx.lineTo(110, 110);
    ctx.lineTo(160, 110);
    ctx.lineTo(175, 130);
    ctx.lineTo(150, 150);
    ctx.lineTo(90, 150);
    ctx.closePath();
    ctx.fill();
    // Handlebar & Rider seat
    ctx.strokeStyle = '#cbd5e0';
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(150, 110); ctx.lineTo(170, 85); ctx.stroke();
    // Wheels
    ctx.fillStyle = '#1a202c';
    ctx.beginPath(); ctx.arc(65, 165, 24, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(190, 165, 24, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath(); ctx.arc(65, 165, 10, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(190, 165, 10, 0, Math.PI * 2); ctx.fill();

  } else if (type === 'bus') {
    // Bus Kuning
    ctx.fillStyle = '#d69e2e';
    ctx.beginPath();
    ctx.roundRect(25, 60, 206, 110, 12);
    ctx.fill();
    // Windows row
    ctx.fillStyle = '#2b6cb0';
    for (let x = 40; x < 210; x += 34) {
      ctx.fillRect(x, 75, 26, 32);
    }
    // Front windshield
    ctx.fillStyle = '#63b3ed';
    ctx.fillRect(195, 75, 26, 45);
    // Wheels
    ctx.fillStyle = '#1a202c';
    ctx.beginPath(); ctx.arc(70, 170, 20, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(185, 170, 20, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath(); ctx.arc(70, 170, 9, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(185, 170, 9, 0, Math.PI * 2); ctx.fill();

  } else if (type === 'truck') {
    // Truk Kontainer Biru
    // Cabin
    ctx.fillStyle = '#3182ce';
    ctx.beginPath();
    ctx.roundRect(165, 90, 65, 80, 6);
    ctx.fill();
    // Windshield
    ctx.fillStyle = '#90cdf4';
    ctx.fillRect(190, 98, 35, 30);
    // Cargo Box
    ctx.fillStyle = '#718096';
    ctx.beginPath();
    ctx.roundRect(25, 65, 135, 105, 4);
    ctx.fill();
    // Cargo Lines
    ctx.strokeStyle = '#4a5568';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(70, 65); ctx.lineTo(70, 170); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(115, 65); ctx.lineTo(115, 170); ctx.stroke();
    // Wheels
    ctx.fillStyle = '#1a202c';
    ctx.beginPath(); ctx.arc(55, 172, 18, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(115, 172, 18, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(195, 172, 18, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath(); ctx.arc(55, 172, 8, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(115, 172, 8, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(195, 172, 8, 0, Math.PI * 2); ctx.fill();
  }

  canvas.toBlob((blob) => {
    const sampleFile = new File([blob], `sample_${type}.jpg`, { type: 'image/jpeg' });
    handleFileSelected(sampleFile);
    // Auto trigger analysis for instant satisfaction
    setTimeout(() => {
      analyzeSelectedImage();
    }, 200);
  }, 'image/jpeg');
}

// ─── Image Analysis (Inference) ──────────────────────────────────────────────
async function analyzeSelectedImage() {
  if (!selectedFile) return;

  // Show loading
  elements.resultsEmpty.classList.add('hidden');
  elements.resultsContent.classList.add('hidden');
  elements.resultsLoading.classList.remove('hidden');
  elements.dropZone.classList.add('scanning');
  elements.analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append('image', selectedFile);

  const t0 = performance.now();

  try {
    const res = await fetch(ENDPOINTS.detect, {
      method: 'POST',
      body: formData
    });

    const elapsed = Math.round(performance.now() - t0);

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `Server Error ${res.status}`);
    }

    const data = await res.json();
    displayAnalysisResults(data, elapsed);

  } catch (err) {
    alert(`Gagal menganalisis gambar: ${err.message}\nPastikan backend api_server.py sedang berjalan!`);
    elements.resultsLoading.classList.add('hidden');
    elements.resultsEmpty.classList.remove('hidden');
  } finally {
    elements.dropZone.classList.remove('scanning');
    elements.analyzeBtn.disabled = false;
  }
}

function displayAnalysisResults(data, elapsedMs) {
  elements.resultsLoading.classList.add('hidden');
  elements.resultsContent.classList.remove('hidden');
  elements.inferenceTimeBadge.classList.remove('hidden');
  elements.inferenceTime.textContent = elapsedMs;

  const top = data.top || {};
  const topConfidence = (top.confidence * 100).toFixed(1);

  // Top Card
  elements.topClassName.textContent = `${top.label}`;
  elements.topConfidenceTag.textContent = `${topConfidence}%`;

  const iconClass = CLASS_ICONS[top.label] || 'fa-car';
  elements.topIcon.className = `fa-solid ${iconClass}`;

  if (top.confidence >= 0.70) {
    elements.topStatusIndicator.innerHTML = '<i class="fa-solid fa-circle-check text-success"></i> Keyakinan Tinggi (&ge; 70%)';
  } else if (top.confidence >= 0.45) {
    elements.topStatusIndicator.innerHTML = '<i class="fa-solid fa-triangle-exclamation text-amber"></i> Keyakinan Sedang (45% - 70%)';
  } else {
    elements.topStatusIndicator.innerHTML = '<i class="fa-solid fa-circle-question text-purple"></i> Ketidakpastian Tinggi (&lt; 45%)';
  }

  // Probabilities breakdown
  elements.probList.innerHTML = '';
  const predictions = data.all || [];

  predictions.forEach(item => {
    const pct = (item.confidence * 100).toFixed(1);
    const fillClass = CLASS_COLORS[item.label] || 'fill-blue';
    const icon = CLASS_ICONS[item.label] || 'fa-car';

    const div = document.createElement('div');
    div.className = 'prob-item';
    div.innerHTML = `
      <div class="prob-info">
        <span class="prob-name"><i class="fa-solid ${icon}"></i> ${item.label}</span>
        <span class="prob-pct">${pct}%</span>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill ${fillClass}" style="width: 0%"></div>
      </div>
    `;
    elements.probList.appendChild(div);

    // Animate bar width
    setTimeout(() => {
      div.querySelector('.prob-bar-fill').style.width = `${pct}%`;
    }, 50);
  });
}

// ─── Realtime Webcam Handlers ────────────────────────────────────────────────
function setupWebcamHandlers() {
  elements.startWebcamBtn.addEventListener('click', startWebcam);
  elements.stopWebcamBtn.addEventListener('click', stopWebcam);
  elements.snapWebcamBtn.addEventListener('click', snapAndAnalyzeWebcam);
  elements.flipCameraBtn.addEventListener('click', flipCamera);
  elements.clearHistoryBtn.addEventListener('click', () => {
    elements.historyList.innerHTML = '<div class="history-empty">Riwayat deteksi telah dibersihkan.</div>';
    totalDetections = 0;
    elements.detectionCountBadge.textContent = '0 Deteksi';
  });

  elements.autoDetectToggle.addEventListener('change', (e) => {
    autoDetectEnabled = e.target.checked;
  });

  elements.audioAlertToggle.addEventListener('change', (e) => {
    audioAlertEnabled = e.target.checked;
  });
}

async function startWebcam() {
  try {
    const constraints = {
      video: {
        facingMode: facingMode,
        width: { ideal: 640 },
        height: { ideal: 480 }
      },
      audio: false
    };

    webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
    elements.webcamVideo.srcObject = webcamStream;
    elements.webcamPlaceholder.classList.add('hidden');
    elements.liveHud.classList.remove('hidden');
    elements.stopWebcamBtn.classList.remove('hidden');
    elements.snapWebcamBtn.disabled = false;
    isWebcamRunning = true;

    // Start FPS timer
    startFpsMonitor();

    // Start stream detection interval (every 300ms)
    webcamInterval = setInterval(processWebcamFrame, 300);

  } catch (err) {
    alert(`Tidak dapat mengakses webcam: ${err.message}\nPastikan browser memiliki izin kamera.`);
  }
}

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(track => track.stop());
    webcamStream = null;
  }
  if (webcamInterval) {
    clearInterval(webcamInterval);
    webcamInterval = null;
  }
  if (fpsTimer) {
    clearInterval(fpsTimer);
    fpsTimer = null;
  }

  elements.webcamVideo.srcObject = null;
  elements.webcamPlaceholder.classList.remove('hidden');
  elements.liveHud.classList.add('hidden');
  elements.stopWebcamBtn.classList.add('hidden');
  elements.snapWebcamBtn.disabled = true;
  elements.liveFps.textContent = '0';
  isWebcamRunning = false;
}

function flipCamera() {
  facingMode = facingMode === 'user' ? 'environment' : 'user';
  if (isWebcamRunning) {
    stopWebcam();
    startWebcam();
  }
}

function startFpsMonitor() {
  let frameCount = 0;
  fpsTimer = setInterval(() => {
    elements.liveFps.textContent = frameCount * 2;
    frameCount = 0;
  }, 500);

  function countLoop() {
    if (isWebcamRunning) {
      frameCount++;
      requestAnimationFrame(countLoop);
    }
  }
  requestAnimationFrame(countLoop);
}

// Capture frame and send to API
let isProcessingFrame = false;

async function processWebcamFrame() {
  if (!isWebcamRunning || !autoDetectEnabled || isProcessingFrame) return;

  const video = elements.webcamVideo;
  if (video.readyState !== video.HAVE_ENOUGH_DATA) return;

  isProcessingFrame = true;
  const canvas = elements.webcamCanvas;
  canvas.width = 160; // Lightweight frame for low latency
  canvas.height = 160;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, 160, 160);

  const base64Image = canvas.toDataURL('image/jpeg', 0.7);
  const t0 = performance.now();

  try {
    const res = await fetch(ENDPOINTS.detect, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: base64Image })
    });

    const elapsed = Math.round(performance.now() - t0);
    elements.liveLatency.textContent = elapsed;

    if (res.ok) {
      const data = await res.json();
      updateLiveHud(data);
    }
  } catch (e) {
    // Silently continue for stream resilience
  } finally {
    isProcessingFrame = false;
  }
}

function updateLiveHud(data) {
  const top = data.top;
  if (!top) return;

  const confPct = (top.confidence * 100).toFixed(0);
  elements.hudVehicleName.textContent = top.label;
  elements.hudVehicleConf.textContent = `Confidence: ${confPct}%`;

  const icon = CLASS_ICONS[top.label] || 'fa-car';
  elements.hudVehicleIcon.className = `fa-solid ${icon}`;

  // Update live probability bars
  if (data.all) {
    data.all.forEach(item => {
      const pct = (item.confidence * 100).toFixed(0);
      const items = elements.liveProbList.querySelectorAll('.prob-item');
      items.forEach(el => {
        if (el.textContent.includes(item.label)) {
          el.querySelector('.prob-pct').textContent = `${pct}%`;
          el.querySelector('.prob-bar-fill').style.width = `${pct}%`;
        }
      });
    });
  }

  // If high confidence detection, add to history log
  if (top.confidence >= 0.75) {
    addDetectionLog(top.label, confPct);
    if (audioAlertEnabled) {
      playBeep();
    }
  }
}

function snapAndAnalyzeWebcam() {
  if (!isWebcamRunning) return;

  const video = elements.webcamVideo;
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob((blob) => {
    const snapshotFile = new File([blob], `webcam_snap_${Date.now()}.jpg`, { type: 'image/jpeg' });
    
    // Switch to upload tab and analyze
    document.getElementById('tab-btn-upload').click();
    handleFileSelected(snapshotFile);
    setTimeout(() => {
      analyzeSelectedImage();
    }, 150);
  }, 'image/jpeg');
}

let lastLoggedClass = '';
let lastLogTime = 0;

function addDetectionLog(label, confPct) {
  const now = Date.now();
  // Debounce duplicate logs within 2 seconds
  if (lastLoggedClass === label && (now - lastLogTime < 2000)) return;
  lastLoggedClass = label;
  lastLogTime = now;

  totalDetections++;
  elements.detectionCountBadge.textContent = `${totalDetections} Deteksi`;

  const timeStr = new Date().toLocaleTimeString();
  const icon = CLASS_ICONS[label] || 'fa-car';

  const emptyEl = elements.historyList.querySelector('.history-empty');
  if (emptyEl) emptyEl.remove();

  const item = document.createElement('div');
  item.className = 'history-item';
  item.innerHTML = `
    <span><i class="fa-solid ${icon}"></i> <strong>${label}</strong> (${confPct}%)</span>
    <span class="text-subtle">${timeStr}</span>
  `;

  elements.historyList.prepend(item);

  // Keep max 10 logs
  if (elements.historyList.children.length > 10) {
    elements.historyList.removeChild(elements.historyList.lastChild);
  }
}

// Subtle Audio Beep
function playBeep() {
  try {
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, audioCtx.currentTime); // A5 note
    gain.gain.setValueAtTime(0.05, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.15);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.15);
  } catch (e) {}
}

// ─── Utilities ───────────────────────────────────────────────────────────────
function formatBytes(bytes, decimals = 1) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}
