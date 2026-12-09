import React from 'react';

export default function DualDiagnostics({ activePreview }) {
  const spatialSrc = activePreview
    ? `data:image/jpeg;base64,${activePreview.face_b64}`
    : '/css/placeholder_crop.jpg';
  const freqSrc = activePreview
    ? `data:image/jpeg;base64,${activePreview.dct_b64}`
    : '/css/placeholder_dct.jpg';

  return (
    <div className="glass-card">
      <div className="card-header">
        <h2>Dual-Branch Diagnostics</h2>
      </div>
      <div className="card-body diag-grid">
        <div>
          <div className="diag-label">
            <span>Spatial Branch (RGB Face Crop)</span>
            <span>224 x 224</span>
          </div>
          <div className="diag-frame">
            <img src={spatialSrc} alt="RGB Face Crop" />
          </div>
        </div>

        <div>
          <div className="diag-label">
            <span>Frequency Branch (Block-DCT)</span>
            <span>88 x 88</span>
          </div>
          <div className="diag-frame">
            <img src={freqSrc} alt="DCT Spectrogram" />
          </div>
        </div>
      </div>
    </div>
  );
}
