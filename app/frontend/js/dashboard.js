// ChronosForensics Dashboard Interaction Controller

// Global state variables
let activeFile = null;
let analysisData = null;
let timelineChart = null;
let currentPreviewIdx = -1;

// Color theme variables (Stealth Tactical Operator Palette)
const COLOR_CYAN = '#00e676';     // Tactical Radar Green
const COLOR_BLUE = '#00b0ff';     // Diagnostic Blue
const COLOR_MAGENTA = '#ff5722';  // Warning Orange-Red
const COLOR_GREEN = '#00e676';    // Clean Signal Green
const COLOR_ORANGE = '#ff9800';   // Alert Amber-Orange
const COLOR_RED = '#ff1744';      // Critical Violation Red
const COLOR_SLATE = '#90a4ae';    // Technical Slate Gray

// DOM elements
const uploadZone = document.getElementById('uploadZone');
const videoFileInput = document.getElementById('videoFileInput');
const fileNameDisplay = document.getElementById('fileNameDisplay');
const fileInfoBadge = document.getElementById('fileInfoBadge');
const uploadProgressContainer = document.getElementById('uploadProgressContainer');
const uploadProgressBar = document.getElementById('uploadProgressBar');
const uploadPercent = document.getElementById('uploadPercent');
const analyzeBtn = document.getElementById('analyzeBtn');

const simulateFakeToggle = document.getElementById('simulateFakeToggle');
const simulationSliders = document.getElementById('simulationSliders');
const fakeStartSlider = document.getElementById('fakeStartSlider');
const fakeEndSlider = document.getElementById('fakeEndSlider');
const fakeStartVal = document.getElementById('fakeStartVal');
const fakeEndVal = document.getElementById('fakeEndVal');

const videoPlaceholder = document.getElementById('videoPlaceholder');
const videoWrapper = document.getElementById('videoWrapper');
const evidenceVideo = document.getElementById('evidenceVideo');
const faceOverlayCanvas = document.getElementById('faceOverlayCanvas');
const playbackBadge = document.getElementById('playbackBadge');

const spatialCropImg = document.getElementById('spatialCropImg');
const freqSpectrogramImg = document.getElementById('freqSpectrogramImg');

const verdictTitle = document.getElementById('verdictTitle');
const verdictBanner = document.getElementById('verdictBanner');
const verdictColorBar = document.getElementById('verdictColorBar');
const integrityValue = document.getElementById('integrityValue');
const integrityCircleFill = document.getElementById('integrityCircleFill');

const metaDuration = document.getElementById('metaDuration');
const metaFrames = document.getElementById('metaFrames');
const metaFps = document.getElementById('metaFps');
const metaFaceRate = document.getElementById('metaFaceRate');

const segmentsTableBody = document.getElementById('segmentsTableBody');
const downloadReportBtn = document.getElementById('downloadReportBtn');

// 1. INGESTION & UPLOAD PIPELINE
uploadZone.addEventListener('click', () => videoFileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = COLOR_CYAN;
    uploadZone.style.background = 'rgba(0, 242, 254, 0.05)';
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.style.borderColor = 'rgba(255, 255, 255, 0.07)';
    uploadZone.style.background = 'rgba(255, 255, 255, 0.02)';
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = 'rgba(255, 255, 255, 0.07)';
    uploadZone.style.background = 'rgba(255, 255, 255, 0.02)';
    
    if (e.dataTransfer.files.length > 0) {
        handleFileSelection(e.dataTransfer.files[0]);
    }
});

videoFileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
    }
});

function handleFileSelection(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    const validExts = ['mp4', 'avi', 'mov', 'mkv'];
    
    if (!validExts.includes(ext)) {
        alert('Unsupported video format! Please ingest MP4, AVI, MOV, or MKV.');
        return;
    }
    
    activeFile = file;
    fileNameDisplay.textContent = file.name;
    fileInfoBadge.style.display = 'inline-block';
    analyzeBtn.removeAttribute('disabled');
    
    // Reset dashboard elements to Standby
    resetDashboard();
    
    // Auto upload video
    uploadFile(file);
}

function uploadFile(file) {
    uploadProgressContainer.style.display = 'block';
    uploadProgressBar.style.width = '0%';
    uploadPercent.textContent = '0%';
    
    const formData = new FormData();
    formData.append('file', file);
    
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload', true);
    
    xhr.upload.onprogress = function(e) {
        if (e.lengthComputable) {
            const percent = Math.round((e.loaded / e.total) * 100);
            uploadProgressBar.style.width = percent + '%';
            uploadPercent.textContent = percent + '%';
        }
    };
    
    xhr.onload = function() {
        if (xhr.status === 200) {
            const resp = JSON.parse(xhr.responseText);
            console.log('Upload complete:', resp);
            uploadPercent.textContent = 'STAGED';
            uploadProgressBar.style.background = 'linear-gradient(90deg, ' + COLOR_GREEN + ', ' + COLOR_CYAN + ')';
            
            // Show video in source feed
            const fileURL = URL.createObjectURL(file);
            evidenceVideo.src = fileURL;
            videoPlaceholder.style.display = 'none';
            videoWrapper.style.display = 'flex';
        } else {
            alert('Upload failed: ' + xhr.statusText);
            uploadPercent.textContent = 'ERROR';
        }
    };
    
    xhr.send(formData);
}

// 2. DEMO CONTROLS INTERACTIVE REACTION
simulationSliders.style.display = simulateFakeToggle.checked ? 'flex' : 'none';

simulateFakeToggle.addEventListener('change', (e) => {
    if (e.target.checked) {
        simulationSliders.style.display = 'flex';
    } else {
        simulationSliders.style.display = 'none';
    }
});

fakeStartSlider.addEventListener('input', (e) => {
    const val = parseInt(e.target.value);
    const endVal = parseInt(fakeEndSlider.value);
    if (val >= endVal) {
        fakeEndSlider.value = val + 1;
        fakeEndVal.textContent = val + 1;
    }
    fakeStartVal.textContent = val;
});

fakeEndSlider.addEventListener('input', (e) => {
    const val = parseInt(e.target.value);
    const startVal = parseInt(fakeStartSlider.value);
    if (val <= startVal) {
        fakeStartSlider.value = val - 1;
        fakeStartVal.textContent = val - 1;
    }
    fakeEndVal.textContent = val;
});

// 3. CORE FORENSIC ANALYSIS INITIATION
analyzeBtn.addEventListener('click', async () => {
    if (!activeFile) return;
    
    analyzeBtn.setAttribute('disabled', 'true');
    analyzeBtn.innerHTML = '<i class="fa-solid fa-gear fa-spin"></i> Processing Neural Layers...';
    
    const requestData = {
        file_name: activeFile.name,
        simulate_fake: simulateFakeToggle.checked,
        fake_start_percent: parseFloat(fakeStartSlider.value),
        fake_end_percent: parseFloat(fakeEndSlider.value)
    };
    
    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(requestData)
        });
        
        if (!response.ok) {
            throw new Error(response.statusText);
        }
        
        analysisData = await response.json();
        console.log('Analysis Complete:', analysisData);
        
        renderDossier(analysisData);
        renderTimelineLogs(analysisData);
        drawTimelineChart(analysisData);
        
        playbackBadge.textContent = 'INTEGRITY OK';
        playbackBadge.className = 'badge-pulse active-real';
        
        downloadReportBtn.removeAttribute('disabled');
        
    } catch (err) {
        alert('Analysis Error: ' + err.message);
    } finally {
        analyzeBtn.removeAttribute('disabled');
        analyzeBtn.innerHTML = '<i class="fa-solid fa-magnifying-glass-chart"></i> Run Forensic Analysis';
    }
});

// 4. GUI DOSSIER RENDER
function renderDossier(data) {
    const meta = data.metadata;
    
    // Verdict Text & Banner Glows
    verdictTitle.textContent = meta.global_verdict;
    if (meta.global_verdict === 'FAKE') {
        verdictTitle.style.color = COLOR_MAGENTA;
        verdictBanner.style.borderColor = COLOR_MAGENTA;
        verdictBanner.style.boxShadow = '0 0 15px rgba(255, 0, 127, 0.15)';
        verdictColorBar.style.backgroundColor = COLOR_MAGENTA;
        playbackBadge.textContent = 'MANIPULATION WARNING';
        playbackBadge.className = 'badge-pulse active-fake';
    } else {
        verdictTitle.style.color = COLOR_GREEN;
        verdictBanner.style.borderColor = COLOR_GREEN;
        verdictBanner.style.boxShadow = '0 0 15px rgba(0, 245, 212, 0.15)';
        verdictColorBar.style.backgroundColor = COLOR_GREEN;
        playbackBadge.textContent = 'INTEGRITY EXCELLENT';
        playbackBadge.className = 'badge-pulse active-real';
    }
    
    // Integrity Circular Gauge
    const integrityPercent = Math.round(meta.integrity_index * 100);
    integrityValue.textContent = integrityPercent + '%';
    
    // Adjust radial offset (circumference = 283)
    const offset = 283 - (integrityPercent / 100) * 283;
    integrityCircleFill.style.strokeDashoffset = offset;
    
    if (integrityPercent < 60) {
        integrityCircleFill.style.stroke = COLOR_RED;
    } else if (integrityPercent < 85) {
        integrityCircleFill.style.stroke = COLOR_ORANGE;
    } else {
        integrityCircleFill.style.stroke = COLOR_GREEN;
    }
    
    // Metadata stats
    metaDuration.textContent = meta.duration.toFixed(2) + 's';
    metaFrames.textContent = meta.total_frames;
    metaFps.textContent = meta.fps.toFixed(1);
    metaFaceRate.textContent = Math.round(meta.face_detection_rate * 100) + '%';
}

// 5. TIMELINE ANOMALY LOG TABLE
function renderTimelineLogs(data) {
    const segments = data.flagged_segments;
    segmentsTableBody.innerHTML = '';
    
    if (segments.length === 0) {
        segmentsTableBody.innerHTML = `
            <tr>
                <td colspan="5" class="table-placeholder" style="color: var(--color-green);">
                    <i class="fa-solid fa-circle-check"></i> No suspicious manipulation segments located.
                </td>
            </tr>
        `;
        return;
    }
    
    segments.forEach(s => {
        const row = document.createElement('tr');
        const badgeClass = s.risk_level === 'CRITICAL' ? 'critical' : 'suspicious';
        
        row.innerHTML = `
            <td style="font-family: var(--font-mono); color: var(--color-cyan); font-weight: 600;">
                <i class="fa-solid fa-clock"></i> ${s.start_time_fmt} - ${s.end_time_fmt}
            </td>
            <td>${s.duration.toFixed(2)}s</td>
            <td>F# ${s.start_frame} - ${s.end_frame}</td>
            <td style="font-family: var(--font-mono); font-weight: 600;">${(s.avg_confidence * 100).toFixed(1)}%</td>
            <td><span class="risk-badge ${badgeClass}">${s.risk_level}</span></td>
        `;
        
        // Clicking a row jumps video seeker to segment start
        row.addEventListener('click', () => {
            evidenceVideo.currentTime = s.start_time;
            evidenceVideo.play();
        });
        
        segmentsTableBody.appendChild(row);
    });
}

// 6. CHART.JS TIMELINE RENDER WITH SEEK POINTER
function drawTimelineChart(data) {
    if (typeof Chart === 'undefined') {
        console.warn('Chart.js library is not loaded. Timeline chart rendering skipped.');
        const container = document.querySelector('.chart-container');
        if (container) {
            container.innerHTML = `
                <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; color: var(--color-orange); font-family: var(--font-mono); font-size: 14px; text-align: center; gap: 8px;">
                    <div><i class="fa-solid fa-triangle-exclamation" style="font-size: 24px; color: var(--color-magenta);"></i></div>
                    <div>Chart.js Library Not Loaded</div>
                    <div style="font-size: 11px; color: var(--color-slate);">Timeline chart cannot be displayed. Rest of the forensic report is fully functional.</div>
                </div>
            `;
        }
        return;
    }

    if (timelineChart) {
        timelineChart.destroy();
    }
    
    const frames = data.frames;
    const labels = frames.map(f => f.timestamp.toFixed(2));
    const rawScores = frames.map(f => f.prob);
    const smoothedScores = frames.map(f => f.smoothed_prob);
    
    const ctx = document.getElementById('timelineChart').getContext('2d');
    
    // Custom vertical bar alignment plugin
    const playbackLinePlugin = {
        id: 'playbackLine',
        afterDraw: (chart) => {
            if (evidenceVideo.paused && evidenceVideo.currentTime === 0) return;
            
            const activeTime = evidenceVideo.currentTime;
            const duration = evidenceVideo.duration || 1;
            
            // Find proportional horizontal position on chart canvas
            const xAxis = chart.scales.x;
            const yAxis = chart.scales.y;
            
            const totalItems = xAxis.ticks.length;
            const percentPlayed = activeTime / duration;
            
            // Map percentage to pixels
            const xPos = xAxis.left + (xAxis.width * percentPlayed);
            
            if (xPos >= xAxis.left && xPos <= xAxis.right) {
                const ctx2d = chart.ctx;
                ctx2d.save();
                ctx2d.beginPath();
                ctx2d.moveTo(xPos, yAxis.top);
                ctx2d.lineTo(xPos, yAxis.bottom);
                ctx2d.lineWidth = 2;
                ctx2d.strokeStyle = COLOR_CYAN;
                ctx2d.shadowColor = COLOR_CYAN;
                ctx2d.shadowBlur = 8;
                ctx2d.stroke();
                ctx2d.restore();
            }
        }
    };

    timelineChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Frame-wise Anomaly Score',
                    data: smoothedScores,
                    borderColor: (context) => {
                        // Dynamic gradient coloring line based on values
                        const chart = context.chart;
                        const {ctx, chartArea} = chart;
                        if (!chartArea) return null;
                        
                        const gradient = ctx.createLinearGradient(0, chartArea.bottom, 0, chartArea.top);
                        gradient.addColorStop(0, COLOR_GREEN);
                        gradient.addColorStop(0.5, COLOR_ORANGE);
                        gradient.addColorStop(1, COLOR_RED);
                        return gradient;
                    },
                    borderWidth: 2.5,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    pointHoverBackgroundColor: COLOR_CYAN,
                    fill: 'start',
                    backgroundColor: 'rgba(255, 0, 127, 0.04)',
                    tension: 0.25
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    callbacks: {
                        title: (tooltipItems) => `Time: ${tooltipItems[0].label}s`,
                        label: (tooltipItem) => `Confidence: ${(tooltipItem.raw * 100).toFixed(1)}%`
                    }
                }
            },
            scales: {
                x: {
                    grid: {
                        color: 'rgba(255, 255, 255, 0.03)',
                        borderColor: 'transparent'
                    },
                    ticks: {
                        color: COLOR_SLATE,
                        maxTicksLimit: 12,
                        font: {
                            family: 'Fira Code',
                            size: 10
                        }
                    }
                },
                y: {
                    min: 0.0,
                    max: 1.0,
                    grid: {
                        color: 'rgba(255, 255, 255, 0.05)',
                        borderColor: 'transparent'
                    },
                    ticks: {
                        color: COLOR_SLATE,
                        font: {
                            family: 'Fira Code',
                            size: 10
                        },
                        callback: (value) => (value * 100) + '%'
                    }
                }
            },
            onClick: (event, activeElements) => {
                // Seek video to proportional clicked location
                if (activeElements.length > 0) {
                    const activeIdx = activeElements[0].index;
                    const timestamp = frames[activeIdx].timestamp;
                    evidenceVideo.currentTime = timestamp;
                } else {
                    // Proportional chart seek fallback
                    const xAxis = timelineChart.scales.x;
                    const clickX = event.x;
                    if (clickX >= xAxis.left && clickX <= xAxis.right) {
                        const pct = (clickX - xAxis.left) / xAxis.width;
                        evidenceVideo.currentTime = pct * evidenceVideo.duration;
                    }
                }
            }
        },
        plugins: [playbackLinePlugin]
    });
}

// 7. REAL-TIME MEDIA SYNCHRONIZER
evidenceVideo.addEventListener('timeupdate', () => {
    if (!analysisData) return;
    
    const currentTime = evidenceVideo.currentTime;
    
    // Draw seek point tracker on chart
    if (timelineChart) {
        timelineChart.draw();
    }
    
    // Retrieve frame data for active time
    const frames = analysisData.frames;
    const closestFrame = frames.reduce((prev, curr) => {
        return Math.abs(curr.timestamp - currentTime) < Math.abs(prev.timestamp - currentTime) ? curr : prev;
    });
    
    if (closestFrame) {
        // Redraw diagnostic preview thumbnail if changed
        const previews = analysisData.previews;
        if (previews && previews.length > 0) {
            // Find closest compiled preview frame
            const closestPreview = previews.reduce((prev, curr) => {
                return Math.abs(curr.timestamp - currentTime) < Math.abs(prev.timestamp - currentTime) ? curr : prev;
            });
            
            if (closestPreview && closestPreview.frame_idx !== currentPreviewIdx) {
                currentPreviewIdx = closestPreview.frame_idx;
                
                // Update Base64 feeds
                spatialCropImg.src = `data:image/jpeg;base64,${closestPreview.face_b64}`;
                freqSpectrogramImg.src = `data:image/jpeg;base64,${closestPreview.dct_b64}`;
            }
        }
        
        // Dynamically adjust video playback alert badge based on real-time segment score
        if (closestFrame.smoothed_prob >= 0.5) {
            playbackBadge.textContent = `ALERT: FORGERY DETECTION (${(closestFrame.smoothed_prob * 100).toFixed(0)}%)`;
            playbackBadge.className = 'badge-pulse active-fake';
        } else {
            playbackBadge.textContent = `INTEGRITY INTEGRAL (${(closestFrame.smoothed_prob * 100).toFixed(0)}%)`;
            playbackBadge.className = 'badge-pulse active-real';
        }
    }
});

// 8. FORENSIC CERTIFICATE REPORT DOWNLOAD
downloadReportBtn.addEventListener('click', () => {
    if (!analysisData || !activeFile) return;
    window.location.href = `/api/report/download/${activeFile.name}`;
});

// Helper: Reset dashboard state
function resetDashboard() {
    analysisData = null;
    currentPreviewIdx = -1;
    downloadReportBtn.setAttribute('disabled', 'true');
    playbackBadge.textContent = 'STANDBY';
    playbackBadge.className = 'badge-pulse';
    
    verdictTitle.textContent = 'AWAITING';
    verdictTitle.style.color = 'var(--color-text-main)';
    verdictBanner.style.borderColor = 'var(--card-border)';
    verdictBanner.style.boxShadow = 'none';
    verdictColorBar.style.backgroundColor = 'var(--color-dim-slate)';
    
    integrityValue.textContent = '--';
    integrityCircleFill.style.strokeDashoffset = 283;
    integrityCircleFill.style.stroke = 'var(--color-green)';
    
    metaDuration.textContent = '--s';
    metaFrames.textContent = '--';
    metaFps.textContent = '-- FPS';
    metaFaceRate.textContent = '--%';
    
    spatialCropImg.src = '/css/placeholder_crop.jpg';
    freqSpectrogramImg.src = '/css/placeholder_dct.jpg';
    
    segmentsTableBody.innerHTML = `
        <tr>
            <td colspan="5" class="table-placeholder">No video has been analyzed yet.</td>
        </tr>
    `;
    
    // Restore canvas if it was replaced by offline placeholder
    const container = document.querySelector('.chart-container');
    if (container && !document.getElementById('timelineChart')) {
        container.innerHTML = '<canvas id="timelineChart"></canvas>';
    }

    if (timelineChart) {
        timelineChart.destroy();
        timelineChart = null;
    }
}
