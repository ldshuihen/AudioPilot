import React, { useEffect, useRef } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity,
  Bot,
  Download,
  Mic,
  RefreshCw,
  Square,
  VolumeX,
  Zap,
} from "lucide-react";
import type { MessageRecord } from "../types/audio";

interface ChatStreamViewProps {
  messages: MessageRecord[];
  isStreaming: boolean;
  onInspectWaveform: (recordingId: string) => void;
  onExportWav: (recordingId: string) => void;
  onRetryRecording: (recordingId: string, skipQuickQa?: boolean) => void;
  onCancelStream: () => void;
  onStopTts: () => void;
}

export const ChatStreamView: React.FC<ChatStreamViewProps> = ({
  messages,
  isStreaming,
  onInspectWaveform,
  onExportWav,
  onRetryRecording,
  onCancelStream,
  onStopTts,
}) => {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="chat-scroll">
        <div className="empty-state">
          <h2>点击开始录音，或导入音频「边播边录答」</h2>
          <p>
            底层采用 <strong>无锁 SPSC RingBuffer + SQLite WAL 块存储</strong> 实时采集，
            支持 <strong>麦克风 / Windows WASAPI 系统内录</strong>、<strong>Earshot 神经网络 VAD 停顿自动回复</strong> 与{" "}
            <strong>手动立即切句（Alt+Shift+S）</strong>。
            <br />
            接入 <strong>Qwen3.8 Omni / DeepSeek / Gemini / 离线 Ollama</strong>，自动融合你的{" "}
            <strong>系统提示词 + 专属简历画像 + Skills 技能</strong>，同步在顶部可共享隐身浮窗中流式展示；
            也支持导入 <strong>.aup4 / .aup3 / WAV / MP3</strong> 倍速回放并边播边答。
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-scroll">
      {messages.map((m) => {
        const isUser = m.role === "user";
        const isQuickQa = !isUser && Boolean(m.model_name?.startsWith("quick-qa:"));
        const displayModel = isQuickQa
          ? `固定问答 · ${m.model_name!.slice("quick-qa:".length)}`
          : m.model_name || "AI 自动回复";
        return (
          <div key={m.id} className={`msg-card ${isUser ? "user" : "assistant"}`}>
            <div className="msg-header">
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                {isUser ? (
                  <Mic size={13} color="#38bdf8" />
                ) : isQuickQa ? (
                  <Zap size={13} color="#f59e0b" />
                ) : (
                  <Bot size={13} color="#818cf8" />
                )}
                <span style={{ fontWeight: 600, color: isQuickQa ? "#fcd34d" : "var(--text-primary)" }}>
                  {isUser ? "录音输入" : displayModel}
                </span>
                {!isUser && m.ttft_ms !== null && (
                  <span>· 首字 {m.ttft_ms}ms</span>
                )}
                {!isUser && m.total_ms !== null && (
                  <span>· 共 {(m.total_ms / 1000).toFixed(2)}s</span>
                )}
                {!isUser && m.output_tokens !== null && (
                  <span>· {m.output_tokens} tok</span>
                )}
              </div>

              <div className="msg-actions">
                {m.recording_id && (
                  <>
                    <button
                      className="icon-chip"
                      onClick={() => onInspectWaveform(m.recording_id!)}
                      title="查看 SQLite 波形摘要"
                    >
                      <Activity size={11} /> 波形
                    </button>
                    <button
                      className="icon-chip"
                      onClick={() => onExportWav(m.recording_id!)}
                      title="导出 WAV（选择保存位置）"
                    >
                      <Download size={11} /> WAV
                    </button>
                    <button
                      className="icon-chip"
                      onClick={() => onRetryRecording(m.recording_id!, isQuickQa)}
                      title={isQuickQa ? "跳过固定问答规则，改用大模型重新回答此录音" : "重新调用大模型"}
                    >
                      <RefreshCw size={11} /> {isQuickQa ? "改用大模型" : "重试"}
                    </button>
                  </>
                )}
                {!isUser && m.status === "streaming" && (
                  <button className="btn-danger" onClick={onCancelStream} style={{ padding: "3px 8px", fontSize: 11 }}>
                    <Square size={10} /> 打断
                  </button>
                )}
              </div>
            </div>

            <div className="markdown-body">
              {isUser ? (
                <div>{m.transcript || m.content}</div>
              ) : (
                <>
                  {m.content ? (
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                  ) : m.status === "streaming" ? (
                    <span style={{ color: "var(--text-muted)" }}>大模型正在分析音频并生成回复...</span>
                  ) : null}
                  {m.status === "streaming" && <span className="streaming-cursor" />}
                </>
              )}
            </div>

            {m.status === "error" && m.error_message && (
              <div
                style={{
                  fontSize: 12,
                  color: "#fca5a5",
                  background: "rgba(239, 68, 68, 0.12)",
                  padding: "7px 10px",
                  borderRadius: 7,
                  border: "1px solid rgba(239, 68, 68, 0.3)",
                }}
              >
                调用失败：{m.error_message}（音频已安全保存在 SQLite 中，可点击右上角「重试」）
              </div>
            )}

            {m.status === "cancelled" && (
              <div style={{ fontSize: 11.5, color: "var(--accent-amber)" }}>
                ⚡ 已被新的录音打断（Barge-in）
              </div>
            )}
          </div>
        );
      })}

      {isStreaming && (
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn-danger" onClick={onCancelStream}>
            <Square size={12} /> 立即中止回复 (Barge-in)
          </button>
          <button className="btn-ghost" onClick={onStopTts}>
            <VolumeX size={13} /> 停止语音朗读
          </button>
        </div>
      )}

      <div ref={endRef} />
    </div>
  );
};
