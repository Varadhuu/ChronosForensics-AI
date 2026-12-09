import React from 'react';

export default function VideoPlayer({ videoUrl, videoRef, activeFrame, onTimeUpdate }) {
  const isFakeFrame = activeFrame && activeFrame.smoothed_prob >= 0.5;
  const probPct = activeFrame ? Math.round(activeFrame.smoothed_prob * 100) : 0;

  let badgeClass = 'badge-pill';
  let badgeText = 'STANDBY';
  if (activeFrame) {
    badgeClass = `badge-pill ${isFakeFrame ? 'fake' : 'real'}`;
    badgeText = isFakeFrame
      ? `ALERT: FORGERY (${probPct}%)`
      : `INTEGRITY OK (${probPct}%)`;
  }

  const bbox = activeFrame?.face_detected ? activeFrame.bbox_norm : null;

  return (
    <div className="glass-card">
      <div className="card-header">
        <h2>Evidence Feed Playback</h2>
        <span className={badgeClass}>{badgeText}</span>
      </div>
      <div className="card-body">
        <div className="video-stage">
          {!videoUrl ? (
            <span style={{ color: 'var(--text-dim)', fontFamily: 'var(--font-mono)', fontSize: 12 }}>
              Awaiting video ingestion
            </span>
          ) : (
            <div style={{ position: 'relative', width: '100%' }}>
              <video
                ref={videoRef}
                src={videoUrl}
                controls
                onTimeUpdate={onTimeUpdate}
              />
              {bbox && (
                <div
                  className={`bbox-overlay ${isFakeFrame ? 'fake' : ''}`}
                  style={{
                    left: `${bbox[0] * 100}%`,
                    top: `${bbox[1] * 100}%`,
                    width: `${bbox[2] * 100}%`,
                    height: `${bbox[3] * 100}%`,
                  }}
                />
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
