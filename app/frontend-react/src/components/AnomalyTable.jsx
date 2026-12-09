import React from 'react';
import { getReportDownloadUrl } from '../api/client';

export default function AnomalyTable({ fileName, segments, onSeekSegment }) {
  return (
    <div className="glass-card">
      <div className="card-header">
        <h2>Localized Anomaly Blocks</h2>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={!fileName || !segments}
          onClick={() => {
            if (fileName) window.location.href = getReportDownloadUrl(fileName);
          }}
        >
          Save Report
        </button>
      </div>
      <div className="card-body" style={{ maxHeight: 215, overflowY: 'auto' }}>
        <table className="segments-table">
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Duration</th>
              <th>Avg</th>
              <th>Severity</th>
            </tr>
          </thead>
          <tbody>
            {!segments ? (
              <tr>
                <td colSpan={4} style={{ color: 'var(--text-dim)', textAlign: 'center', padding: 18 }}>
                  No video analyzed yet.
                </td>
              </tr>
            ) : segments.length === 0 ? (
              <tr>
                <td colSpan={4} style={{ color: 'var(--accent-green)', textAlign: 'center', padding: 18 }}>
                  No suspicious segments located.
                </td>
              </tr>
            ) : (
              segments.map((s, idx) => (
                <tr key={idx} onClick={() => onSeekSegment(s.start_time)}>
                  <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-blue)' }}>
                    {s.start_time_fmt} - {s.end_time_fmt}
                  </td>
                  <td>{s.duration.toFixed(2)}s</td>
                  <td style={{ fontFamily: 'var(--font-mono)' }}>{(s.avg_confidence * 100).toFixed(1)}%</td>
                  <td>
                    <span className={`badge-pill ${s.risk_level === 'CRITICAL' ? 'fake' : 'real'}`}>
                      {s.risk_level}
                    </span>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
