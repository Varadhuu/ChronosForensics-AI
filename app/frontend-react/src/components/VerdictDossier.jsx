import React from 'react';

export default function VerdictDossier({ metadata }) {
  const verdict = metadata ? metadata.global_verdict : 'AWAITING';
  const isFake = verdict === 'FAKE';
  const integrityPct = metadata ? Math.round(metadata.integrity_index * 100) : null;
  const offset = integrityPct !== null ? 283 - (integrityPct / 100) * 283 : 283;

  let strokeColor = 'var(--accent-green)';
  if (integrityPct !== null) {
    if (integrityPct < 60) strokeColor = 'var(--accent-red)';
    else if (integrityPct < 85) strokeColor = 'var(--accent-orange)';
  }

  return (
    <div className="glass-card panel-verdict">
      <div className="card-header">
        <h2>Forensic Verdict Dossier</h2>
      </div>
      <div className="card-body verdict-grid">
        <div
          className="verdict-banner"
          style={{
            borderColor: metadata ? (isFake ? 'var(--accent-red)' : 'var(--accent-green)') : 'var(--card-border)',
          }}
        >
          <div style={{ fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-dim)' }}>
            SYSTEM DECISION VERDICT
          </div>
          <h3 style={{ color: metadata ? (isFake ? 'var(--accent-red)' : 'var(--accent-green)') : 'var(--text-main)' }}>
            {verdict}
          </h3>
        </div>

        <div className="integrity-circle">
          <svg viewBox="0 0 100 100">
            <circle cx="50" cy="50" r="45" fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="6" />
            <circle
              cx="50"
              cy="50"
              r="45"
              fill="none"
              stroke={strokeColor}
              strokeWidth="6"
              strokeDasharray="283"
              strokeDashoffset={offset}
              style={{ transition: 'stroke-dashoffset 0.5s ease' }}
            />
          </svg>
          <div className="circle-text">
            <strong>{integrityPct !== null ? `${integrityPct}%` : '--'}</strong>
            <span>Integrity Index</span>
          </div>
        </div>

        <div className="meta-list">
          <div className="meta-row">
            <span>File Duration</span>
            <strong>{metadata ? `${metadata.duration.toFixed(2)}s` : '--s'}</strong>
          </div>
          <div className="meta-row">
            <span>Frame Count</span>
            <strong>{metadata ? metadata.total_frames : '--'}</strong>
          </div>
          <div className="meta-row">
            <span>Sampling Speed</span>
            <strong>{metadata ? `${metadata.fps.toFixed(1)} FPS` : '-- FPS'}</strong>
          </div>
          <div className="meta-row">
            <span>Face Capture Rate</span>
            <strong>{metadata ? `${Math.round(metadata.face_detection_rate * 100)}%` : '--%'}</strong>
          </div>
        </div>
      </div>
    </div>
  );
}
