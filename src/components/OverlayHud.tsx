import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  ArrowUpToLine,
  Check,
  Copy,
  Droplets,
  Eye,
  EyeOff,
  GripHorizontal,
  Maximize,
  Maximize2,
  Minimize,
  Minimize2,
  MousePointerClick,
  X,
} from "lucide-react";
import { api, events, isTauriRuntime } from "../api/tauri";
import type { OverlayState } from "../types/audio";

const INITIAL_STATE: OverlayState = {
  visible: true,
  enabled: true,
  hide_on_capture: false,
  click_through: false,
  opacity: 0.62,
  scale: 1.0,
  maximized: false,
  hotkey_toggle_click_through: "Ctrl+Shift+P",
  model_name: null,
  user_transcript: null,
  reply_content: "",
  status: "idle",
  error_message: null,
  ttft_ms: null,
  total_ms: null,
};

const OPACITY_STEPS = [0.62, 0.45, 0.30, 0.80];

export const OverlayHud: React.FC = () => {
  const [state, setState] = useState<OverlayState>(INITIAL_STATE);
  const [copied, setCopied] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const latestScaleRef = useRef<number>(INITIAL_STATE.scale);
  const scaleInFlightRef = useRef<boolean>(false);
  const pendingScaleRef = useRef<number | null>(null);
  const lastWheelTsRef = useRef<number>(0);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | null = null;

    api
      .getOverlayState()
      .then((st) => {
        latestScaleRef.current = st.scale || 1.0;
        setState(st);
      })
      .catch(() => {});

    events
      .onOverlayState((st) => {
        // Avoid stale scale echo overwriting an in-flight local zoom gesture
        if (scaleInFlightRef.current || pendingScaleRef.current !== null) {
          setState((prev) => ({ ...st, scale: prev.scale }));
        } else {
          latestScaleRef.current = st.scale || 1.0;
          setState(st);
        }
      })
      .then((fn) => {
        unlisten = fn;
      });

    return () => {
      if (unlisten) unlisten();
    };
  }, []);

  // Auto-scroll smoothly as tokens stream in
  useEffect(() => {
    if (bodyRef.current) {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [state.reply_content]);

  const flushScaleQueue = async () => {
    if (scaleInFlightRef.current) return;
    scaleInFlightRef.current = true;
    try {
      while (pendingScaleRef.current !== null) {
        const target = pendingScaleRef.current;
        pendingScaleRef.current = null;
        await api.setOverlayScale(target).catch(() => {});
      }
    } finally {
      scaleInFlightRef.current = false;
    }
  };

  const applyScale = (nextScale: number) => {
    const clamped = Math.round(Math.max(0.6, Math.min(1.8, nextScale)) * 10) / 10;
    if (Math.abs(clamped - latestScaleRef.current) < 0.001) return;
    latestScaleRef.current = clamped;
    setState((prev) => ({ ...prev, scale: clamped }));
    if (isTauriRuntime()) {
      pendingScaleRef.current = clamped;
      void flushScaleQueue();
    }
  };

  const handleCycleOpacity = () => {
    const cur = state.opacity;
    const idx = OPACITY_STEPS.findIndex((v) => Math.abs(v - cur) < 0.06);
    const next = OPACITY_STEPS[(idx + 1) % OPACITY_STEPS.length];
    setState((prev) => ({ ...prev, opacity: next }));
    if (isTauriRuntime()) {
      api.setOverlayOpacity(next).catch(() => {});
    }
  };

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!e.ctrlKey) return;
    e.preventDefault();
    const now = performance.now();
    if (now - lastWheelTsRef.current < 50) return;
    lastWheelTsRef.current = now;
    applyScale(latestScaleRef.current + (e.deltaY < 0 ? 0.1 : -0.1));
  };

  const handleToggleMaximize = () => {
    const next = !state.maximized;
    setState((prev) => ({ ...prev, maximized: next }));
    if (isTauriRuntime()) {
      api.setOverlayMaximized(next).catch(() => {});
    }
  };

  const handleDragStart = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0 || state.maximized) return;
    if ((e.target as HTMLElement).closest("button")) return;
    if (!isTauriRuntime()) return;
    getCurrentWindow()
      .startDragging()
      .catch(() => {});
  };

  const handleCopy = async () => {
    if (!state.reply_content) return;
    try {
      await navigator.clipboard.writeText(state.reply_content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  const statusText =
    state.status === "streaming"
      ? "正在生成回复..."
      : state.status === "done"
        ? state.total_ms !== null
          ? `已完成 · ${(state.total_ms / 1000).toFixed(1)}s`
          : "回复完成"
        : state.status === "cancelled"
          ? "已打断"
          : state.status === "error"
            ? "回复出错"
            : "顶部浮窗就绪（可拖动 / 放大缩小）";

  const baseOpacity = Math.max(0.25, Math.min(0.95, state.opacity || 0.62));
  const cardAlpha = state.click_through ? Math.max(0.22, baseOpacity * 0.8) : baseOpacity;
  const headerAlpha = Math.min(0.88, cardAlpha + 0.1);
  const scale = Math.max(0.6, Math.min(1.8, state.scale || 1.0));
  // Use a compact base font and gentle growth curve so enlarging the window shows more text
  // instead of oversized headings/paragraphs (100% -> 12px, 150% -> 14px, 180% -> 16px).
  const fontScale = 1 + (scale - 1) * 0.45;
  const bodyFontPx = Math.max(10, Math.min(16, Math.round(12 * fontScale)));
  const transcriptFontPx = Math.max(9.5, Math.min(13, Math.round(10.5 * fontScale * 2) / 2));

  return (
    <div className="overlay-root" onWheel={handleWheelZoom}>
      <div
        className={`overlay-card ${state.status === "streaming" ? "is-streaming" : ""} ${
          state.click_through ? "is-passthrough" : ""
        }`}
        style={{ background: `rgba(236, 240, 245, ${cardAlpha.toFixed(2)})` }}
      >
        {/* Draggable Top Control Bar */}
        <div
          className="overlay-header"
          data-tauri-drag-region
          onMouseDown={handleDragStart}
          onDoubleClick={(e) => {
            if ((e.target as HTMLElement).closest("button")) return;
            handleToggleMaximize();
          }}
          style={{ background: `rgba(226, 232, 240, ${headerAlpha.toFixed(2)})` }}
        >
          <div className="overlay-title-group" data-tauri-drag-region>
            <GripHorizontal size={14} style={{ color: "#64748b", flexShrink: 0 }} />
            <span
              className={`overlay-dot ${
                state.status === "streaming"
                  ? "streaming"
                  : state.status === "error"
                    ? "error"
                    : "ready"
              }`}
            />
            <span className="overlay-brand">AudioPilot</span>
            {state.model_name && <span className="overlay-meta">{state.model_name}</span>}
            <span className="overlay-meta">· {statusText}</span>

            {state.hide_on_capture && (
              <span className="overlay-pill emerald">共享已隐身</span>
            )}
            {state.click_through && (
              <span className="overlay-pill amber">
                鼠标穿透中 · Ctrl+Shift+P 解锁
              </span>
            )}
          </div>

          <div className="overlay-actions">
            {/* Window Enlarge / Reset / Shrink Controls (top-right anchored) */}
            <div className="overlay-zoom-group" title="以右上角为固定点缩放浮窗（放大向左下扩大，也支持 Ctrl + 滚轮）">
              <button
                className="overlay-btn"
                onClick={() => applyScale(scale - 0.1)}
                disabled={scale <= 0.61}
                aria-label="缩小浮窗"
                title="缩小浮窗窗口（右上角固定）"
              >
                <Minimize2 size={12} />
              </button>
              <button
                className="overlay-btn"
                onClick={() => applyScale(1.0)}
                title="点击复位 100% 默认窗口大小（右上角固定）"
                style={{ minWidth: 38, justifyContent: "center", fontVariantNumeric: "tabular-nums" }}
              >
                {Math.round(scale * 100)}%
              </button>
              <button
                className="overlay-btn"
                onClick={() => applyScale(scale + 0.1)}
                disabled={scale >= 1.79}
                aria-label="放大浮窗"
                title="放大浮窗窗口（右上角固定，向左下方扩大）"
              >
                <Maximize2 size={12} />
              </button>
            </div>

            <button
              className={`overlay-btn ${state.maximized ? "active-emerald" : ""}`}
              onClick={handleToggleMaximize}
              aria-label={state.maximized ? "还原浮窗" : "最大化浮窗"}
              title={state.maximized ? "还原浮窗至原大小与位置（双击标题栏亦可切换）" : "最大化浮窗铺满当前屏幕工作区（双击标题栏亦可切换）"}
            >
              {state.maximized ? <Minimize size={12} /> : <Maximize size={12} />}
            </button>

            <button
              className="overlay-btn"
              onClick={handleCycleOpacity}
              title={`切换浮窗透明度（当前不透明度 ${Math.round(baseOpacity * 100)}%）`}
            >
              <Droplets size={12} />
              <span>{Math.round(baseOpacity * 100)}%</span>
            </button>

            <button
              className={`overlay-btn ${state.hide_on_capture ? "active-emerald" : ""}`}
              onClick={() => api.setOverlayHideOnCapture(!state.hide_on_capture)}
              title="一键切换：共享屏幕/录屏时隐藏此浮窗（仅本机屏幕可见）"
            >
              {state.hide_on_capture ? <EyeOff size={12} /> : <Eye size={12} />}
              <span>共享隐藏</span>
            </button>

            <button
              className={`overlay-btn ${state.click_through ? "active-amber" : ""}`}
              onClick={() => api.setOverlayClickThrough(!state.click_through)}
              title="一键切换鼠标穿透（全局快捷键 Ctrl+Shift+P 可随时开启或关闭）"
            >
              <MousePointerClick size={12} />
              <span>穿透</span>
            </button>

            {state.reply_content && (
              <button
                className="overlay-btn"
                onClick={handleCopy}
                title="复制回复内容"
              >
                {copied ? <Check size={12} color="#059669" /> : <Copy size={12} />}
              </button>
            )}

            <button
              className="overlay-btn"
              onClick={() => api.resetOverlayPosition()}
              title="重置到屏幕顶部居中"
            >
              <ArrowUpToLine size={12} />
            </button>

            <button
              className="overlay-btn close"
              onClick={() => api.setOverlayVisible(false)}
              title="关闭浮窗（下次新回复将自动重新弹出）"
            >
              <X size={13} />
            </button>
          </div>
        </div>

        {/* Reply Body */}
        <div className="overlay-body" ref={bodyRef}>
          {state.user_transcript && (
            <div className="overlay-transcript" style={{ fontSize: `${transcriptFontPx}px` }}>
              你：{state.user_transcript}
            </div>
          )}

          {state.status === "error" && state.error_message ? (
            <div className="overlay-error" style={{ fontSize: `${bodyFontPx}px` }}>
              {state.error_message}
            </div>
          ) : state.reply_content ? (
            <div
              className="markdown-body overlay-markdown"
              style={{ fontSize: `${bodyFontPx}px` }}
            >
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {state.reply_content}
              </ReactMarkdown>
              {state.status === "streaming" && <span className="streaming-cursor" />}
            </div>
          ) : state.status === "streaming" ? (
            <div className="overlay-placeholder" style={{ fontSize: `${bodyFontPx}px` }}>
              正在分析语音并生成回复...
              <span className="streaming-cursor" />
            </div>
          ) : (
            <div className="overlay-placeholder" style={{ fontSize: `${Math.max(12, bodyFontPx - 1)}px` }}>
              等待语音回复……开始录音说完停顿后，回复会实时显示在这里，并一直停留直到下一次回复覆盖。
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default OverlayHud;
