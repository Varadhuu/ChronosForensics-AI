import React from 'react';

export default function Header({ activeMode, onModeChange, hasAnalysis }) {
  return (
    <header className="main-header">
      <div className="logo-area">
        <div className="logo-badge">CF</div>
        <div className="logo-text">
          <h1>
            CYBER<span>FORENSIC</span>
          </h1>
          <p>Hybrid Dual-Domain CNN-BiLSTM Deepfake Localization &amp; Reel Scanner</p>
        </div>
      </div>

      <div className="header-right">
        <div className="mode-tabs" role="tablist">
          <button
            type="button"
            className={`mode-tab ${activeMode === 'forensic' ? 'active' : ''}`}
            onClick={() => onModeChange('forensic')}
          >
            Forensic Lab
          </button>
          <button
            type="button"
            className={`mode-tab ${activeMode === 'reel' ? 'active' : ''}`}
            onClick={() => onModeChange('reel')}
          >
            Social Reel Scanner {hasAnalysis ? '●' : ''}
          </button>
        </div>

        <div className="status-indicator">
          <span className="pulse-dot" />
          <span>SYSTEM ONLINE</span>
        </div>
      </div>
    </header>
  );
}
