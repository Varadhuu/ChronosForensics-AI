import React, { useRef, useState } from 'react';

export default function UploadControls({
  activeFile,
  uploadStatus,
  uploadPercent,
  simulateFake,
  fakeStart,
  fakeEnd,
  isAnalyzing,
  onFileSelected,
  onToggleSimulate,
  onChangeStart,
  onChangeEnd,
  onAnalyze,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files) => {
    if (files && files.length > 0) {
      onFileSelected(files[0]);
    }
  };

  return (
    <div className="glass-card">
      <div className="card-header">
        <h2>System Input &amp; Controls</h2>
      </div>
      <div className="card-body">
        <div
          className={`upload-zone ${dragging ? 'dragging' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
        >
          <div className="upload-title">Staged Video Ingest</div>
          <div className="upload-subtitle">Drag &amp; Drop or Click to Browse (MP4, AVI, MOV, MKV)</div>
          <input
            ref={inputRef}
            type="file"
            accept="video/mp4,video/avi,video/mov,video/mkv"
            style={{ display: 'none' }}
            onChange={(e) => handleFiles(e.target.files)}
          />
          {activeFile && <div className="file-info-badge">{activeFile.name}</div>}
        </div>

        {uploadStatus && (
          <div className="progress-container">
            <div className="progress-labels">
              <span>Ingesting stream...</span>
              <span>{uploadStatus === 'STAGED' ? 'STAGED' : `${uploadPercent}%`}</span>
            </div>
            <div className="progress-bar-bg">
              <div className="progress-bar-fill" style={{ width: `${uploadPercent}%` }} />
            </div>
          </div>
        )}

        <div className="simulation-section">
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={simulateFake}
              onChange={(e) => onToggleSimulate(e.target.checked)}
            />
            <span>Inject Simulated Forgery (Demo Mode)</span>
          </label>

          {simulateFake && (
            <div className="slider-group">
              <label>
                Anomaly Start: <strong>{fakeStart}%</strong>
                <input
                  type="range"
                  min="0"
                  max="98"
                  value={fakeStart}
                  onChange={(e) => onChangeStart(Number(e.target.value))}
                />
              </label>
              <label>
                Anomaly End: <strong>{fakeEnd}%</strong>
                <input
                  type="range"
                  min="2"
                  max="100"
                  value={fakeEnd}
                  onChange={(e) => onChangeEnd(Number(e.target.value))}
                />
              </label>
            </div>
          )}
        </div>

        <button
          type="button"
          className="btn btn-primary"
          disabled={!activeFile || uploadStatus !== 'STAGED' || isAnalyzing}
          onClick={onAnalyze}
        >
          {isAnalyzing ? 'Processing Neural Layers...' : 'Run Forensic Analysis'}
        </button>
      </div>
    </div>
  );
}
