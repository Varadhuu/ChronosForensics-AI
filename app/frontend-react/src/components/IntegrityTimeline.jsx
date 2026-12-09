import React, { useEffect, useRef } from 'react';

export default function IntegrityTimeline({ frames, currentTime, duration, onSeek }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const padL = 42;
    const padR = 14;
    const padT = 14;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.clearRect(0, 0, w, h);

    // Horizontal grid & Y labels
    ctx.font = '10px Consolas, monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    [0, 0.5, 1].forEach((val) => {
      const y = padT + plotH * (1 - val);
      ctx.strokeStyle = val === 0.5 ? 'rgba(255, 152, 0, 0.45)' : 'rgba(255, 255, 255, 0.06)';
      ctx.setLineDash(val === 0.5 ? [5, 4] : []);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(`${Math.round(val * 100)}%`, padL - 6, y);
    });

    if (!frames || frames.length === 0) {
      ctx.fillStyle = '#64748b';
      ctx.textAlign = 'center';
      ctx.fillText('Run analysis to render rolling integrity timeline', w / 2, h / 2);
      return;
    }

    const grad = ctx.createLinearGradient(0, padT + plotH, 0, padT);
    grad.addColorStop(0, '#00e676');
    grad.addColorStop(0.5, '#ff9800');
    grad.addColorStop(1, '#ff1744');

    ctx.beginPath();
    frames.forEach((f, idx) => {
      const x = padL + (idx / Math.max(1, frames.length - 1)) * plotW;
      const y = padT + plotH * (1 - Math.min(1, Math.max(0, f.smoothed_prob)));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Fill area
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.lineTo(padL, padT + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 23, 68, 0.08)';
    ctx.fill();

    // X-axis time ticks
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    const maxT = duration || frames[frames.length - 1]?.timestamp || 1;
    for (let i = 0; i <= 5; i++) {
      const pct = i / 5;
      ctx.fillText(`${(maxT * pct).toFixed(1)}s`, padL + pct * plotW, h - 8);
    }

    // Playhead
    if (maxT > 0) {
      const playX = padL + Math.min(1, Math.max(0, currentTime / maxT)) * plotW;
      ctx.strokeStyle = '#00e676';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(playX, padT);
      ctx.lineTo(playX, padT + plotH);
      ctx.stroke();
    }
  }, [frames, currentTime, duration]);

  const handleClick = (e) => {
    if (!frames || frames.length === 0 || !duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const padL = 42;
    const padR = 14;
    const pct = Math.min(1, Math.max(0, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
    onSeek(pct * duration);
  };

  return (
    <div className="glass-card panel-timeline">
      <div className="card-header">
        <h2>Rolling Integrity Timeline</h2>
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-dim)' }}>
          Click timeline to seek video position
        </span>
      </div>
      <div className="card-body">
        <canvas
          ref={canvasRef}
          onClick={handleClick}
          style={{ width: '100%', height: 155, display: 'block', cursor: 'pointer' }}
        />
      </div>
    </div>
  );
}
