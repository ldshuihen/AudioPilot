import React, { useEffect, useRef } from "react";
import type { EnginePhase, WaveformPeak } from "../types/audio";

interface WaveformCanvasProps {
  peaks: WaveformPeak[];
  phase: EnginePhase;
  durationMs: number;
  sampleRate: number;
  channels: number;
  deviceName: string | null;
  silenceElapsedMs?: number;
  silenceTimeoutMs?: number;
  inspectingLabel?: string | null;
  onClearInspect?: () => void;
  playheadRatio?: number | null;
  onSeekRatio?: (ratio: number) => void;
}

export function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((ms % 1000) / 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

const PHASE_LABEL: Record<EnginePhase, string> = {
  idle: "就绪",
  listening: "请说话（停顿自动回复）",
  recording: "实时录音中",
  trailing_silence: "静音停顿检测中...",
  finalizing: "收尾并编码...",
};

export const WaveformCanvas: React.FC<WaveformCanvasProps> = ({
  peaks,
  phase,
  durationMs,
  sampleRate,
  channels,
  deviceName,
  silenceElapsedMs = 0,
  silenceTimeoutMs = 3000,
  inspectingLabel,
  onClearInspect,
  playheadRatio = null,
  onSeekRatio,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));

    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const midY = height / 2;

    // Subtle DAW gridlines
    ctx.strokeStyle = "rgba(38, 50, 72, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.moveTo(0, height * 0.25);
    ctx.lineTo(width, height * 0.25);
    ctx.moveTo(0, height * 0.75);
    ctx.lineTo(width, height * 0.75);
    ctx.stroke();

    if (peaks.length === 0) {
      return;
    }

    // Show the latest window during live recording or entire summary when inspecting
    const maxColumns = Math.max(1, Math.floor(width / 2));
    const visiblePeaks =
      peaks.length > maxColumns && !inspectingLabel
        ? peaks.slice(peaks.length - maxColumns)
        : peaks;

    const barStep = width / Math.max(visiblePeaks.length, 1);
    const ampScale = height * 0.44;

    // Outer Min/Max Peak envelope (Audacity blue/indigo style)
    ctx.fillStyle =
      phase === "recording"
        ? "rgba(56, 189, 248, 0.42)"
        : "rgba(129, 140, 248, 0.42)";
    for (let i = 0; i < visiblePeaks.length; i++) {
      const p = visiblePeaks[i];
      const x = i * barStep;
      const topY = midY - Math.min(1, Math.max(0.015, p.max)) * ampScale;
      const botY = midY - Math.max(-1, Math.min(-0.015, p.min)) * ampScale;
      ctx.fillRect(x, topY, Math.max(1.2, barStep - 0.5), Math.max(1.5, botY - topY));
    }

    // Inner bright RMS core (Audacity dual-shade waveform)
    ctx.fillStyle = phase === "recording" ? "#38bdf8" : "#a5b4fc";
    for (let i = 0; i < visiblePeaks.length; i++) {
      const p = visiblePeaks[i];
      const x = i * barStep;
      const halfH = Math.min(1, p.rms) * ampScale;
      ctx.fillRect(x, midY - halfH, Math.max(1.2, barStep - 0.5), Math.max(1, halfH * 2));
    }

    // Playback progress tint + glowing playhead cursor
    if (playheadRatio !== null && Number.isFinite(playheadRatio)) {
      const clamped = Math.max(0, Math.min(1, playheadRatio));
      const px = clamped * width;
      ctx.fillStyle = "rgba(56, 189, 248, 0.11)";
      ctx.fillRect(0, 0, px, height);

      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }
  }, [peaks, phase, inspectingLabel, playheadRatio]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSeekRatio) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeekRatio(ratio);
  };

  return (
    <div className="waveform-box">
      <canvas
        ref={canvasRef}
        className="waveform-canvas"
        onClick={handleCanvasClick}
        style={onSeekRatio ? { cursor: "pointer" } : undefined}
        title={onSeekRatio ? "点击波形任意位置跳转播放进度" : undefined}
      />
      <div className="waveform-overlay">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className={`status-badge ${phase}`}>
            <span className="status-dot" />
            {inspectingLabel
              ? `波形查看: ${inspectingLabel}`
              : phase === "trailing_silence"
                ? `停顿 ${(silenceElapsedMs / 1000).toFixed(1)}s / ${(silenceTimeoutMs / 1000).toFixed(1)}s，即将自动回复...`
                : phase === "listening"
                  ? `请说话（停顿 ${(silenceTimeoutMs / 1000).toFixed(1)}s 自动回复）`
                  : PHASE_LABEL[phase]}
          </span>
          {deviceName && (
            <span style={{ opacity: 0.8 }}>
              {deviceName} · {(sampleRate / 1000).toFixed(1)} kHz / {channels}ch / 32-bit float
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, pointerEvents: "auto" }}>
          <span
            style={{
              fontFamily: "ui-monospace, Consolas, monospace",
              fontSize: 13,
              fontWeight: 600,
              color: "var(--text-primary)",
            }}
          >
            {formatDuration(durationMs)}
          </span>
          {inspectingLabel && onClearInspect && (
            <button className="icon-chip" onClick={onClearInspect}>
              返回实时
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
