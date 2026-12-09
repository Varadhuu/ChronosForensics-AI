import React, { useRef, useState } from 'react';

export default function ReelOverlayView({
  videoUrl,
  reelMeta,
  analysisData,
  simulateFake,
  onToggleSimulate,
  onFetchUrlAndScan,
  onRunScanOnCurrent,
  isBusy,
  busyLabel,
  urlError,
}) {
  const reelVideoRef = useRef(null);
  const [urlInput, setUrlInput] = useState('');
  const [popupOpen, setPopupOpen] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [isMuted, setIsMuted] = useState(true);

  const reel = analysisData?.reel_overlay;
  const duration = analysisData?.metadata?.duration || reelVideoRef.current?.duration || 1;
  const frames = analysisData?.frames || [];
  const activeFrame = frames.length
    ? frames.reduce((prev, curr) =>
        Math.abs(curr.timestamp - currentTime) < Math.abs(prev.timestamp - currentTime) ? curr : prev
      )
    : null;

  const inFake = activeFrame && activeFrame.smoothed_prob >= 0.5;
  const bbox = activeFrame?.face_detected ? activeFrame.bbox_norm : null;
  const flaggedSegments = analysisData?.flagged_segments || [];

  const togglePlay = () => {
    const vid = reelVideoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.play();
      setIsPlaying(true);
    } else {
      vid.pause();
      setIsPlaying(false);
    }
  };

  const toggleMute = (e) => {
    e.stopPropagation();
    const vid = reelVideoRef.current;
    if (!vid) return;
    vid.muted = !vid.muted;
    setIsMuted(vid.muted);
  };

  const seekTo = (sec) => {
    const vid = reelVideoRef.current;
    if (!vid) return;
    vid.currentTime = sec;
    setCurrentTime(sec);
    vid.play();
    setIsPlaying(true);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!urlInput.trim() || isBusy) return;
    onFetchUrlAndScan(urlInput.trim());
  };

  return (
    <div className="reel-page">
      {/* URL Fetch & Scan Bar */}
      <form className="glass-card url-bar-card" onSubmit={handleSubmit}>
        <div className="url-bar-row">
          <div className="url-input-wrap">
            <span className="url-icon">LINK</span>
            <input
              type="url"
              className="url-input"
              placeholder="Paste Instagram Reel, YouTube Short, or MP4 video URL (https://...)"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              disabled={isBusy}
            />
          </div>
          <button type="submit" className="btn btn-fetch" disabled={!urlInput.trim() || isBusy}>
            {isBusy ? busyLabel : 'Fetch & Check Reel'}
          </button>
          {videoUrl && (
            <button
              type="button"
              className="btn btn-secondary"
              disabled={isBusy}
              onClick={onRunScanOnCurrent}
            >
              Re-Scan Current
            </button>
          )}
        </div>
        <div className="url-bar-sub">
          <label className="toggle-row" style={{ fontSize: 12, color: 'var(--text-dim)' }}>
            <input
              type="checkbox"
              checked={simulateFake}
              onChange={(e) => onToggleSimulate(e.target.checked)}
            />
            <span>Simulate localized AI segment (35%–70%) for live presentation testing</span>
          </label>
          {urlError && <span className="url-error">{urlError}</span>}
        </div>
      </form>

      {/* Main Realistic Reel Player + Analysis Breakdown */}
      <div className="reel-stage-grid">
        {/* Realistic Mobile Reel Device */}
        <div className="real-phone-shell">
          <div className="phone-notch" />
          <div className="phone-statusbar">
            <span>9:41</span>
            <span style={{ letterSpacing: 1 }}>5G &bull; 94%</span>
          </div>

          <div className="reels-topbar">
            <span className="reels-wordmark">Reels</span>
            <span className="reels-platform-chip">{reelMeta?.platform || 'Video Feed'}</span>
          </div>

          <div className="real-reel-viewport" onClick={togglePlay}>
            {!videoUrl ? (
              <div className="reel-empty-state">
                <div className="reel-empty-ring">PLAY</div>
                <p>Paste a Reel link above or upload a video in Forensic Lab to watch &amp; scan here.</p>
              </div>
            ) : (
              <>
                <video
                  ref={reelVideoRef}
                  src={videoUrl}
                  autoPlay
                  loop
                  muted={isMuted}
                  playsInline
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onTimeUpdate={() => setCurrentTime(reelVideoRef.current?.currentTime || 0)}
                />

                {!isPlaying && <div className="reel-play-badge">&#9654;</div>}

                {/* Live Face Tracking Box */}
                {bbox && (
                  <div
                    className={`reel-face-box ${inFake ? 'fake' : 'real'}`}
                    style={{
                      left: `${bbox[0] * 100}%`,
                      top: `${bbox[1] * 100}%`,
                      width: `${bbox[2] * 100}%`,
                      height: `${bbox[3] * 100}%`,
                    }}
                  >
                    <span className="reel-face-tag">
                      {inFake
                        ? `AI ALTERED • ${Math.round(activeFrame.smoothed_prob * 100)}%`
                        : 'REAL FACE'}
                    </span>
                  </div>
                )}

                {/* Top AI Detection Pill */}
                {reel && (
                  <button
                    type="button"
                    className={`reel-trust-pill ${reel.is_authentic ? 'authentic' : 'altered'}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      setPopupOpen((v) => !v);
                    }}
                  >
                    <span className="pill-dot" />
                    {reel.is_authentic
                      ? 'Authentic • 0% AI'
                      : `${reel.ai_duration_percent}% AI Altered • Details`}
                  </button>
                )}

                {/* Right-side Realistic Reels Action Rail */}
                <div className="reels-action-rail" onClick={(e) => e.stopPropagation()}>
                  <div className="rail-btn">
                    <span className="rail-ico">&#9829;</span>
                    <span>12.4K</span>
                  </div>
                  <div className="rail-btn">
                    <span className="rail-ico">&#128172;</span>
                    <span>482</span>
                  </div>
                  <div className="rail-btn">
                    <span className="rail-ico">&#10148;</span>
                    <span>Share</span>
                  </div>
                  <button type="button" className="rail-btn mute-btn" onClick={toggleMute}>
                    <span className="rail-ico">{isMuted ? 'MUTE' : 'SND'}</span>
                  </button>
                </div>

                {/* Bottom Creator Caption + Audio */}
                <div className="reels-bottom-meta">
                  <div className="reels-handle">
                    <span className="handle-avatar">
                      {(reelMeta?.uploader || '@R')[1]?.toUpperCase() || 'R'}
                    </span>
                    <strong>{reelMeta?.uploader || '@uploaded_reel'}</strong>
                  </div>
                  <div className="reels-caption">
                    {reelMeta?.title || 'Analyzing uploaded reel stream for facial manipulation'}
                  </div>
                </div>

                {/* Tap-to-Inspect Drawer */}
                {popupOpen && reel && (
                  <div className="reel-sheet" onClick={(e) => e.stopPropagation()}>
                    <div className="reel-sheet-head">
                      <strong style={{ color: reel.is_authentic ? 'var(--accent-green)' : 'var(--accent-red)' }}>
                        {reel.headline}
                      </strong>
                      <button type="button" onClick={() => setPopupOpen(false)}>
                        Close
                      </button>
                    </div>
                    <p>{reel.plain_summary}</p>
                  </div>
                )}

                {/* Bottom Color-Coded AI Timeline Bar */}
                <div className="reel-scrubber-wrap" onClick={(e) => e.stopPropagation()}>
                  <div
                    className="reel-zones-bar"
                    title="Click anywhere on bar to jump to timestamp"
                    onClick={(e) => {
                      const rect = e.currentTarget.getBoundingClientRect();
                      const pct = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
                      seekTo(pct * duration);
                    }}
                  >
                    {(reel?.timeline_zones || [{ kind: 'authentic', width_pct: 100 }]).map((z, idx) => (
                      <div
                        key={idx}
                        style={{
                          width: `${z.width_pct}%`,
                          background: z.kind === 'ai_altered' ? '#ff1744' : '#00e676',
                        }}
                      />
                    ))}
                  </div>
                  <div
                    className="reel-playhead-dot"
                    style={{ left: `${Math.min(100, Math.max(0, (currentTime / duration) * 100))}%` }}
                  />
                </div>
              </>
            )}
          </div>
        </div>

        {/* Right Side: Clean Breakdown Panel */}
        <div className="glass-card breakdown-panel">
          <div className="card-header">
            <h2>Reel AI Analysis Breakdown</h2>
            {reel && (
              <span className={`badge-pill ${reel.is_authentic ? 'real' : 'fake'}`}>
                {reel.is_authentic ? 'AUTHENTIC' : 'AI DETECTED'}
              </span>
            )}
          </div>
          <div className="card-body reel-breakdown-body">
            {!reel ? (
              <div className="breakdown-placeholder">
                {isBusy
                  ? 'Fetching video and running Dual-Domain CNN-BiLSTM inspection...'
                  : 'Paste a Reel link or analyze a clip to see exact AI percentage, tampered timestamps, and altered regions.'}
              </div>
            ) : (
              <>
                <div
                  className="breakdown-hero"
                  style={{
                    borderColor: reel.is_authentic ? 'rgba(0,230,118,0.4)' : 'rgba(255,23,68,0.45)',
                  }}
                >
                  <div className="hero-kicker">VERDICT SUMMARY</div>
                  <h3>{reel.headline}</h3>
                  <p>{reel.plain_summary}</p>
                </div>

                <div className="kpi-row">
                  <div className="kpi-box">
                    <span>AI Duration</span>
                    <strong style={{ color: reel.is_authentic ? 'var(--accent-green)' : 'var(--accent-red)' }}>
                      {reel.ai_duration_percent}%
                    </strong>
                  </div>
                  <div className="kpi-box">
                    <span>AI Confidence</span>
                    <strong>{reel.confidence_percent}%</strong>
                  </div>
                  <div className="kpi-box">
                    <span>Altered Area</span>
                    <strong style={{ fontSize: 13 }}>{reel.altered_region}</strong>
                  </div>
                </div>

                <div className="timestamps-card">
                  <div className="timestamps-title">Where AI Appears in This Reel (Click to Jump)</div>
                  {flaggedSegments.length === 0 ? (
                    <div className="timestamps-clean">
                      No manipulated timestamp windows detected across the entire Reel.
                    </div>
                  ) : (
                    <div className="timestamps-list">
                      {flaggedSegments.map((seg, i) => (
                        <button
                          key={i}
                          type="button"
                          className="ts-chip"
                          onClick={() => seekTo(seg.start_time)}
                        >
                          <span className="ts-range">
                            {seg.start_time_fmt} – {seg.end_time_fmt}
                          </span>
                          <span className="ts-conf">
                            {(seg.avg_confidence * 100).toFixed(1)}% AI ({seg.duration.toFixed(1)}s)
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
