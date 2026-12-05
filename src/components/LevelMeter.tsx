import React from "react";
import type { LevelMeterSnapshot, VadTelemetryPayload } from "../types/audio";

interface LevelMeterProps {
  meter: LevelMeterSnapshot;
  vad: VadTelemetryPayload | null;
  vadEnabled: boolean;
  echoSuppressed: boolean;
  overrunCount: number;
}

function dbToPercent(db: number): number {
  // Maps [-60 dB, 0 dB] -> [0%, 100%]
  const clamped = Math.max(-60, Math.min(0, db));
  return ((clamped + 60) / 60) * 100;
}

export const LevelMeter: React.FC<LevelMeterProps> = ({
  meter,
  vad,
  vadEnabled,
  echoSuppressed,
  overrunCount,
}) => {
  const rmsPct = dbToPercent(meter.db_rms);
  const peakPct = dbToPercent(meter.db_peak);
  const vadPct = vad ? Math.round(Math.max(0, Math.min(1, vad.probability)) * 100) : 0;
  const silencePct =
    vad && vad.silence_timeout_ms > 0
      ? Math.min(100, Math.round((vad.silence_elapsed_ms / vad.silence_timeout_ms) * 100))
      : 0;

  return (
    <div className="meter-panel" aria-label="实时音频电平与VAD状态">
      <div className="meter-row">
        <span style={{ width: 42 }}>电平</span>
        <div className="meter-track">
          <div className="meter-fill-rms" style={{ width: `${rmsPct.toFixed(1)}%` }} />
          <div className="meter-peak-marker" style={{ left: `${peakPct.toFixed(1)}%` }} />
        </div>
        <span
          style={{
            width: 58,
            textAlign: "right",
            color: meter.clipping ? "var(--accent-red)" : "var(--text-secondary)",
            fontVariantNumeric: "tabular-nums",
          }}
        >
          {meter.db_peak <= -119 ? "-∞ dB" : `${meter.db_peak.toFixed(1)} dB`}
        </span>
      </div>

      {vadEnabled && (
        <div className="meter-row">
          <span style={{ width: 42 }}>VAD</span>
          <div className="meter-track">
            {vad?.phase === "trailing_silence" ? (
              <div
                style={{
                  position: "absolute",
                  inset: "0 auto 0 0",
                  width: `${silencePct}%`,
                  background: "var(--accent-amber)",
                  transition: "width 60ms linear",
                }}
              />
            ) : (
              <div className="vad-fill" style={{ width: `${vadPct}%` }} />
            )}
          </div>
          <span
            style={{
              width: 58,
              textAlign: "right",
              fontVariantNumeric: "tabular-nums",
              color: echoSuppressed
                ? "var(--accent-amber)"
                : vad?.phase === "trailing_silence"
                  ? "var(--accent-amber)"
                  : "var(--accent-cyan)",
            }}
          >
            {echoSuppressed
              ? "回声锁"
              : vad?.phase === "trailing_silence"
                ? `${(vad.silence_elapsed_ms / 1000).toFixed(1)}s`
                : `${vadPct}%`}
          </span>
        </div>
      )}

      {overrunCount > 0 && (
        <div style={{ fontSize: 11, color: "var(--accent-rose)" }}>
          RingBuffer Overrun 计数: {overrunCount}
        </div>
      )}
    </div>
  );
};
