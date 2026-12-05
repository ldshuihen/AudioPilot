import React from "react";
import {
  AudioWaveform,
  Plus,
  Settings,
  Trash2,
  AlertTriangle,
  Download,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Upload,
} from "lucide-react";
import type {
  RecoveredRecording,
  RecordingRecord,
  SessionRecord,
} from "../types/audio";
import { formatDuration } from "./WaveformCanvas";

interface SessionSidebarProps {
  sessions: SessionRecord[];
  activeSessionId: string | null;
  recordings: RecordingRecord[];
  recoveredRecordings: RecoveredRecording[];
  onSelectSession: (id: string) => void;
  onCreateSession: () => void;
  onDeleteSession: (id: string) => void;
  onInspectRecording: (rec: RecordingRecord) => void;
  onPlayRecording?: (rec: RecordingRecord, recordWhilePlaying: boolean) => void;
  activePlaybackId?: string | null;
  isPlaying?: boolean;
  onImportAudio?: () => void;
  importingAudio?: boolean;
  onExportWav: (recordingId: string) => void;
  onDeleteRecording?: (rec: RecordingRecord) => void;
  deletingRecordingId?: string | null;
  onRetryRecording: (recordingId: string) => void;
  onOpenSettings: () => void;
}

export const SessionSidebar: React.FC<SessionSidebarProps> = ({
  sessions,
  activeSessionId,
  recordings,
  recoveredRecordings,
  onSelectSession,
  onCreateSession,
  onDeleteSession,
  onInspectRecording,
  onPlayRecording,
  activePlaybackId = null,
  isPlaying = false,
  onImportAudio,
  importingAudio = false,
  onExportWav,
  onDeleteRecording,
  deletingRecordingId = null,
  onRetryRecording,
  onOpenSettings,
}) => {
  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-icon">
            <AudioWaveform size={18} />
          </div>
          <div>
            <div className="brand-title">AudioPilot</div>
            <div className="brand-sub">Audacity 实时引擎 + AI</div>
          </div>
        </div>
        <button
          className="btn-primary"
          onClick={onCreateSession}
          title="新建对话会话"
        >
          <Plus size={14} />
          新建
        </button>
      </div>

      {recoveredRecordings.length > 0 && (
        <div
          style={{
            margin: "10px 10px 0",
            padding: "9px 10px",
            borderRadius: 9,
            background: "rgba(245, 158, 11, 0.12)",
            border: "1px solid rgba(245, 158, 11, 0.35)",
            fontSize: 11.5,
            color: "#fde68a",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
            <AlertTriangle size={13} />
            已崩溃恢复 {recoveredRecordings.length} 段录音
          </div>
          <div style={{ marginTop: 4, opacity: 0.85 }}>
            SQLite 块存储已自动保全异常退出前的音频，可导出或补发大模型。
          </div>
        </div>
      )}

      <div className="sidebar-section-label">
        <span>会话列表</span>
        <span>{sessions.length}</span>
      </div>

      <div className="session-list">
        {sessions.map((s) => (
          <div
            key={s.id}
            className={`session-item ${s.id === activeSessionId ? "active" : ""}`}
            onClick={() => onSelectSession(s.id)}
            role="button"
            tabIndex={0}
          >
            <span
              style={{
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                flex: 1,
              }}
            >
              {s.title}
            </span>
            {sessions.length > 1 && (
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onDeleteSession(s.id);
                }}
                title="删除会话"
                style={{ color: "var(--text-muted)", padding: 3 }}
              >
                <Trash2 size={13} />
              </button>
            )}
          </div>
        ))}
      </div>

      <div className="sidebar-section-label">
        <span>本会话录音块 ({recordings.length})</span>
        {onImportAudio && (
          <button
            className="icon-chip"
            onClick={onImportAudio}
            disabled={importingAudio}
            title="导入本地音频或 Audacity 工程（支持 WAV / MP3 / M4A / FLAC / OGG / AUP4 / AUP3）"
            style={{ padding: "2px 7px", fontSize: 10.5 }}
          >
            <Upload size={10} />
            {importingAudio ? "导入中" : "导入"}
          </button>
        )}
      </div>

      <div
        style={{
          maxHeight: 190,
          overflowY: "auto",
          padding: "0 10px 8px",
          display: "flex",
          flexDirection: "column",
          gap: 5,
        }}
      >
        {recordings.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "var(--text-muted)", padding: "6px 8px" }}>
            暂无录音片段
          </div>
        ) : (
          recordings.slice(0, 12).map((rec) => (
            <div
              key={rec.id}
              style={{
                background: "var(--bg-elevated)",
                border: "1px solid var(--border-subtle)",
                borderRadius: 8,
                padding: "7px 9px",
                fontSize: 11.5,
                display: "flex",
                flexDirection: "column",
                gap: 5,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <button
                  onClick={() => onInspectRecording(rec)}
                  style={{ color: "var(--accent-cyan)", fontWeight: 600, fontSize: 11.5 }}
                  title={rec.device_name}
                >
                  {formatDuration(rec.duration_ms)} ·{" "}
                  {rec.source_type === "loopback"
                    ? "内录"
                    : rec.source_type === "import"
                      ? "导入"
                      : "麦"}
                </button>
                <span style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
                  {rec.status}
                </span>
              </div>
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                {onPlayRecording && (
                  <>
                    <button
                      className="icon-chip"
                      onClick={() => onPlayRecording(rec, false)}
                      title="播放此音频"
                      style={
                        activePlaybackId === rec.id && isPlaying
                          ? { borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }
                          : undefined
                      }
                    >
                      {activePlaybackId === rec.id && isPlaying ? (
                        <Pause size={11} />
                      ) : (
                        <Play size={11} />
                      )}{" "}
                      播放
                    </button>
                    <button
                      className="icon-chip"
                      onClick={() => onPlayRecording(rec, true)}
                      title="播放该音频同时开启系统内录与 VAD，自动分段回答里面的每个问题"
                      style={{ color: "#34d399", borderColor: "rgba(52, 211, 153, 0.35)" }}
                    >
                      <Radio size={11} /> 边播边答
                    </button>
                  </>
                )}
                <button
                  className="icon-chip"
                  onClick={() => onRetryRecording(rec.id)}
                  title="从 SQLite 块重新发送整段给大模型"
                >
                  <RefreshCw size={11} /> 发给AI
                </button>
                <button
                  className="icon-chip"
                  onClick={() => onExportWav(rec.id)}
                  title="导出无损 WAV（选择保存位置）"
                >
                  <Download size={11} /> WAV
                </button>
                {onDeleteRecording && (
                  <button
                    className="icon-chip"
                    disabled={deletingRecordingId === rec.id}
                    onClick={() => onDeleteRecording(rec)}
                    title="删除此音频块并回收本地 SQLite 磁盘空间（不会删除原文件）"
                    style={{
                      color: "#fca5a5",
                      borderColor: "rgba(248, 113, 113, 0.35)",
                    }}
                  >
                    <Trash2 size={11} /> {deletingRecordingId === rec.id ? "删除中" : "删除"}
                  </button>
                )}
              </div>
            </div>
          ))
        )}
      </div>

      <div className="sidebar-footer">
        <button className="btn-ghost" onClick={onOpenSettings} style={{ justifyContent: "center" }}>
          <Settings size={14} />
          引擎、模型与密钥设置
        </button>
      </div>
    </aside>
  );
};
