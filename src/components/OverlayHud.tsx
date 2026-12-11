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
  MessageSquare,
  MessageSquareOff,
  Minimize,
  Minimize2,
  MousePointerClick,
  RefreshCw,
  X,
  Zap,
} from "lucide-react";
import { api, events, isTauriRuntime } from "../api/tauri";
import type { OverlayBounds, OverlayState } from "../types/audio";

type ResizeDir = "n" | "s" | "e" | "w" | "ne" | "nw" | "se" | "sw";

interface DragResizeSession {
  pointerId: number;
  dir: ResizeDir;
  startScreenX: number;
  startScreenY: number;
  bounds: OverlayBounds | null;
  lastTarget: { x: number; y: number; width: number; height: number } | null;
  cancelled: boolean;
}

const RESIZE_HANDLES: Array<{ dir: ResizeDir; label: string }> = [
  { dir: "n", label: "向上拉伸调整浮窗高度" },
  { dir: "s", label: "向下拉伸调整浮窗高度" },
  { dir: "w", label: "向左拉伸调整浮窗宽度" },
  { dir: "e", label: "向右拉伸调整浮窗宽度" },
  { dir: "nw", label: "左上角拉伸调整浮窗宽高" },
  { dir: "ne", label: "右上角拉伸调整浮窗宽高" },
  { dir: "sw", label: "左下角拉伸调整浮窗宽高" },
  { dir: "se", label: "右下角拉伸调整浮窗宽高" },
];

const INITIAL_STATE: OverlayState = {
  visible: true,
  enabled: true,
  hide_on_capture: false,
  click_through: false,
  show_question: true,
  opacity: 0.62,
  scale: 1.0,
  maximized: false,
  hotkey_toggle_click_through: "Ctrl+Shift+P",
  model_name: null,
  last_recording_id: null,
  quick_buttons: [],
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
  const [isResizing, setIsResizing] = useState(false);
  const [dismissedHitQuestion, setDismissedHitQuestion] = useState(false);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const latestScaleRef = useRef<number>(INITIAL_STATE.scale);
  const scaleInFlightRef = useRef<boolean>(false);
  const pendingScaleRef = useRef<number | null>(null);
  const lastWheelTsRef = useRef<number>(0);
  const dragResizeRef = useRef<DragResizeSession | null>(null);
  const boundsInFlightRef = useRef<boolean>(false);
  const pendingBoundsRef = useRef<{
    x: number;
    y: number;
    width: number;
    height: number;
    persist: boolean;
  } | null>(null);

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

  const isQuickQaHit = Boolean(state.model_name?.startsWith("quick-qa:"));
  const matchedRuleTitle = isQuickQaHit
    ? state.model_name!.slice("quick-qa:".length)
    : null;
  const shouldShowQuestion =
    Boolean(state.user_transcript) &&
    (state.show_question || (isQuickQaHit && !dismissedHitQuestion));

  // Reset per-hit manual dismissal whenever a new turn/reply starts
  useEffect(() => {
    setDismissedHitQuestion(false);
  }, [state.last_recording_id, state.model_name, state.user_transcript]);

  // Start fixed Q&A scripts from the top so opening sentences aren't scrolled past;
  // auto-scroll to bottom only during live token streaming.
  useEffect(() => {
    if (!bodyRef.current) return;
    if (isQuickQaHit) {
      bodyRef.current.scrollTop = 0;
    } else if (state.status === "streaming") {
      bodyRef.current.scrollTop = bodyRef.current.scrollHeight;
    }
  }, [state.reply_content, state.status, isQuickQaHit]);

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

  const handleSetShowQuestion = (next: boolean) => {
    setDismissedHitQuestion(!next);
    setState((prev) => ({ ...prev, show_question: next }));
    if (isTauriRuntime()) {
      api.setOverlayShowQuestion(next).catch(() => {});
    }
  };

  const flushBoundsQueue = async () => {
    if (boundsInFlightRef.current) return;
    boundsInFlightRef.current = true;
    try {
      while (pendingBoundsRef.current !== null) {
        const target = pendingBoundsRef.current;
        pendingBoundsRef.current = null;
        await api.setOverlayBounds(target).catch(() => {});
      }
    } finally {
      boundsInFlightRef.current = false;
    }
  };

  const handleResizePointerDown = (
    dir: ResizeDir,
    e: React.PointerEvent<HTMLDivElement>
  ) => {
    if (e.button !== 0 || state.maximized || state.click_through) return;
    e.preventDefault();
    e.stopPropagation();
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore if capture unavailable in tests
    }

    const session: DragResizeSession = {
      pointerId: e.pointerId,
      dir,
      startScreenX: e.screenX,
      startScreenY: e.screenY,
      bounds: null,
      lastTarget: null,
      cancelled: false,
    };
    dragResizeRef.current = session;
    setIsResizing(true);

    if (isTauriRuntime()) {
      api
        .getOverlayBounds()
        .then((bounds) => {
          if (!session.cancelled && dragResizeRef.current === session) {
            session.bounds = bounds;
          }
        })
        .catch(() => {});
    }
  };

  const handleResizePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const session = dragResizeRef.current;
    if (!session || session.pointerId !== e.pointerId || !session.bounds) return;
    e.preventDefault();
    e.stopPropagation();

    const { dir, startScreenX, startScreenY, bounds } = session;
    const dx = e.screenX - startScreenX;
    const dy = e.screenY - startScreenY;

    const minW = 360;
    const minH = 160;
    const maxW = Math.max(minW, bounds.work_width);
    const maxH = Math.max(minH, bounds.work_height);

    let x = bounds.x;
    let y = bounds.y;
    let width = bounds.width;
    let height = bounds.height;

    if (dir.includes("e")) {
      const availW = Math.max(minW, bounds.work_x + bounds.work_width - bounds.x);
      width = Math.max(minW, Math.min(Math.min(maxW, availW), bounds.width + dx));
    } else if (dir.includes("w")) {
      const rightEdge = bounds.x + bounds.width;
      const availW = Math.max(minW, rightEdge - bounds.work_x);
      width = Math.max(minW, Math.min(Math.min(maxW, availW), bounds.width - dx));
      x = rightEdge - width;
    }

    if (dir.includes("s")) {
      const availH = Math.max(minH, bounds.work_y + bounds.work_height - bounds.y);
      height = Math.max(minH, Math.min(Math.min(maxH, availH), bounds.height + dy));
    } else if (dir.includes("n")) {
      const bottomEdge = bounds.y + bounds.height;
      const availH = Math.max(minH, bottomEdge - bounds.work_y);
      height = Math.max(minH, Math.min(Math.min(maxH, availH), bounds.height - dy));
      y = bottomEdge - height;
    }

    const nextTarget = {
      x: Math.round(x),
      y: Math.round(y),
      width: Math.round(width),
      height: Math.round(height),
    };
    if (
      session.lastTarget &&
      session.lastTarget.x === nextTarget.x &&
      session.lastTarget.y === nextTarget.y &&
      session.lastTarget.width === nextTarget.width &&
      session.lastTarget.height === nextTarget.height
    ) {
      return;
    }
    session.lastTarget = nextTarget;
    if (isTauriRuntime()) {
      pendingBoundsRef.current = { ...nextTarget, persist: false };
      void flushBoundsQueue();
    }
  };

  const handleResizePointerEnd = (e: React.PointerEvent<HTMLDivElement>) => {
    const session = dragResizeRef.current;
    if (!session || session.pointerId !== e.pointerId) return;
    e.preventDefault();
    e.stopPropagation();
    session.cancelled = true;
    dragResizeRef.current = null;
    setIsResizing(false);

    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore
    }

    if (session.lastTarget && isTauriRuntime()) {
      pendingBoundsRef.current = { ...session.lastTarget, persist: true };
      void flushBoundsQueue();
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
      {/* Custom 8-direction frameless resize handles (avoids Windows WS_THICKFRAME transparent artifacts) */}
      {!state.maximized &&
        !state.click_through &&
        RESIZE_HANDLES.map(({ dir, label }) => (
          <div
            key={dir}
            className={`overlay-resize-handle overlay-resize-${dir}`}
            aria-label={label}
            title={label}
            onPointerDown={(e) => handleResizePointerDown(dir, e)}
            onPointerMove={handleResizePointerMove}
            onPointerUp={handleResizePointerEnd}
            onPointerCancel={handleResizePointerEnd}
          />
        ))}
      <div
        className={`overlay-card ${state.status === "streaming" ? "is-streaming" : ""} ${
          state.click_through ? "is-passthrough" : ""
        } ${isResizing ? "is-resizing" : ""}`}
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
            {state.model_name && (
              <span className="overlay-meta">
                {state.model_name.startsWith("quick-qa:")
                  ? `⚡ 固定问答 · ${state.model_name.slice("quick-qa:".length)}`
                  : state.model_name}
              </span>
            )}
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
              className={`overlay-btn ${state.show_question ? "active-cyan" : ""}`}
              onClick={() => handleSetShowQuestion(!state.show_question)}
              aria-label={state.show_question ? "隐藏提问内容" : "显示提问内容"}
              title={
                state.show_question
                  ? "浮窗顶部正在显示提问者的问题，点击可关闭显示"
                  : "已关闭提问者问题显示，点击可重新开启"
              }
            >
              {state.show_question ? <MessageSquare size={12} /> : <MessageSquareOff size={12} />}
              <span>提问</span>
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

        {/* Pinned Top Strip: Quick Q&A Hit Badge + Question (fixed above scrollable answer body) */}
        {(isQuickQaHit || shouldShowQuestion) && (
          <div className="overlay-pinned-top">
            {isQuickQaHit && (
              <div className="overlay-quick-hit-bar">
                <span>
                  <Zap size={11} /> 已命中固定问答
                  {matchedRuleTitle ? ` · ${matchedRuleTitle}` : ""}
                </span>
                {state.last_recording_id && (
                  <button
                    className="overlay-btn"
                    onClick={() => {
                      if (isTauriRuntime() && state.last_recording_id) {
                        api.retryAiReply(state.last_recording_id, true).catch(() => {});
                      }
                    }}
                    title="如果误命中了固定问答，点此立即改用大模型重新回答这段录音"
                  >
                    <RefreshCw size={11} /> 改用大模型重答
                  </button>
                )}
              </div>
            )}

            {shouldShowQuestion && state.user_transcript && (
              <div className="overlay-transcript" style={{ fontSize: `${transcriptFontPx}px` }}>
                <div className="overlay-transcript-text">
                  <span className="overlay-transcript-label">提问：</span>
                  <span>
                    {state.status === "streaming" && state.user_transcript.startsWith("[语音 ")
                      ? `${state.user_transcript}（正在识别提问...）`
                      : state.user_transcript}
                  </span>
                </div>
                <button
                  className="overlay-transcript-close"
                  onClick={() => {
                    if (isQuickQaHit) {
                      setDismissedHitQuestion(true);
                    }
                    if (state.show_question) {
                      handleSetShowQuestion(false);
                    }
                  }}
                  aria-label="关闭提问显示"
                  title="隐藏提问栏（点击顶部「提问」按钮可随时重新开启）"
                >
                  <X size={11} />
                </button>
              </div>
            )}
          </div>
        )}

        {/* Reply Body */}
        <div className="overlay-body" ref={bodyRef}>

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
