import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Eye,
  EyeOff,
  FileText,
  Headphones,
  Layers,
  Mic,
  MousePointerClick,
  Pause,
  Play,
  Radio,
  RefreshCw,
  Scissors,
  Settings,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  XCircle,
  Zap,
} from "lucide-react";
import { api, events, isTauriRuntime } from "./api/tauri";
import { ChatStreamView } from "./components/ChatStreamView";
import { LevelMeter } from "./components/LevelMeter";
import { SessionSidebar } from "./components/SessionSidebar";
import { SettingsModal, type SettingsTabKey } from "./components/SettingsModal";
import { formatDuration, WaveformCanvas } from "./components/WaveformCanvas";
import {
  isQwenRealtimeModel,
  QWEN_MODEL_OPTIONS,
  type AiPipelineEvent,
  type AppConfig,
  type AudioDeviceInfo,
  type AudioSourceType,
  type EngineStatusSnapshot,
  type LevelMeterSnapshot,
  type LocalServiceHealth,
  type MessageRecord,
  type OverlayState,
  type PlaybackStateSnapshot,
  type QuickQaConfig,
  type RecordingRecord,
  type RecoveredRecording,
  type ResumeProfile,
  type SecretStatus,
  type SessionRecord,
  type SkillRecord,
  type TriggerMode,
  type VadTelemetryPayload,
  type WaveformPeak,
} from "./types/audio";

const EMPTY_METER: LevelMeterSnapshot = {
  peak: 0,
  rms: 0,
  db_peak: -120,
  db_rms: -120,
  clipping: false,
};

const EMPTY_PLAYBACK: PlaybackStateSnapshot = {
  recording_id: null,
  label: null,
  playing: false,
  paused: false,
  position_ms: 0,
  duration_ms: 0,
  record_while_playing: false,
  speed: 1.0,
  volume: 1.0,
};

const EMPTY_RESUME: ResumeProfile = {
  enabled_in_prompt: false,
  source_file_name: null,
  target_role: "",
  target_jd: "",
  raw_text: "",
  profile_markdown: "",
  enhanced_markdown: "",
  last_model_used: null,
  updated_at: 0,
};

const EMPTY_QUICK_QA: QuickQaConfig = {
  auto_match_enabled: true,
  match_mode: "semantic_router",
  asr_precheck_mode: "auto",
  rules: [],
};

const EMPTY_STATUS: EngineStatusSnapshot = {
  phase: "idle",
  active_session_id: null,
  active_recording_id: null,
  device_name: null,
  source_type: "mic",
  trigger_mode: "manual",
  sample_rate: 48000,
  channels: 1,
  duration_ms: 0,
  vad_probability: 0,
  silence_elapsed_ms: 0,
  silence_timeout_ms: 1500,
  echo_suppressed: false,
  ring_metrics: {
    capacity_samples: 0,
    overrun_count: 0,
    samples_written: 0,
    samples_read: 0,
  },
};

const MAX_LIVE_PEAKS = 1200;

const BROWSER_PREVIEW_CONFIG: AppConfig = {
  input_device_name: null,
  source_type: "mic",
  trigger_mode: "vad",
  vad_engine: "neural_earshot",
  vad_threshold: 0.4,
  vad_pre_roll_ms: 400,
  vad_min_speech_ms: 250,
  vad_silence_timeout_ms: 3000,
  max_recording_sec: 300,
  prefer_opus_encoding: false,
  auto_reply_enabled: true,
  ai_mode: "qwen",
  qwen_base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
  qwen_model: "qwen3.8-omni-flash",
  qwen_enable_thinking: false,
  deepseek_base_url: "https://api.deepseek.com/v1",
  deepseek_model: "DeepSeek-V4.1-Flash-1017",
  deepseek_reasoning_effort: "low",
  native_vendor: "gemini",
  native_base_url: "https://generativelanguage.googleapis.com/v1beta",
  native_model: "gemini-2.5-flash",
  asr_base_url: "https://api.openai.com/v1",
  asr_model: "whisper-1",
  asr_language: "zh",
  llm_base_url: "https://api.openai.com/v1",
  llm_model: "gpt-4o-mini",
  system_prompt: "你是 AudioPilot 智能语音助手。",
  active_skill_ids: [],
  context_window_messages: 12,
  keep_history_messages: false,
  tts_enabled: true,
  tts_mode: "qwen_dash_scope",
  qwen_tts_base_url: "https://dashscope.aliyuncs.com",
  qwen_tts_model: "qwen-audio-3.1-tts-flash",
  qwen_tts_voice: "longanhuan_v3.1",
  tts_base_url: "https://api.openai.com/v1",
  tts_model: "tts-1",
  tts_voice: "alloy",
  tts_rate: 1.0,
  tts_echo_cooldown_ms: 350,
  continuous_vad_after_reply: false,
  hotkey_toggle_record: "Alt+Shift+R",
  overlay_enabled: true,
  overlay_hide_on_capture: false,
  overlay_click_through: false,
  overlay_show_question: true,
  overlay_opacity: 0.62,
  overlay_scale: 1.0,
  hotkey_toggle_click_through: "Ctrl+Shift+P",
};

export const App: React.FC = () => {
  const inTauri = isTauriRuntime();
  const [devices, setDevices] = useState<AudioDeviceInfo[]>([]);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [secrets, setSecrets] = useState<SecretStatus[]>([]);
  const [localHealth, setLocalHealth] = useState<LocalServiceHealth | null>(null);
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [recordings, setRecordings] = useState<RecordingRecord[]>([]);
  const [recoveredRecordings, setRecoveredRecordings] = useState<RecoveredRecording[]>([]);
  const [messages, setMessages] = useState<MessageRecord[]>([]);

  const [engineStatus, setEngineStatus] = useState<EngineStatusSnapshot>(EMPTY_STATUS);
  const [meter, setMeter] = useState<LevelMeterSnapshot>(EMPTY_METER);
  const [vad, setVad] = useState<VadTelemetryPayload | null>(null);
  const [livePeaks, setLivePeaks] = useState<WaveformPeak[]>([]);
  const [overrunCount, setOverrunCount] = useState<number>(0);

  const [inspectedPeaks, setInspectedPeaks] = useState<WaveformPeak[] | null>(null);
  const [inspectedLabel, setInspectedLabel] = useState<string | null>(null);
  const [loadedRecording, setLoadedRecording] = useState<RecordingRecord | null>(null);
  const [playback, setPlayback] = useState<PlaybackStateSnapshot>(EMPTY_PLAYBACK);
  const [overlayState, setOverlayState] = useState<OverlayState | null>(null);
  const [skills, setSkills] = useState<SkillRecord[]>([]);
  const [skillsDir, setSkillsDir] = useState<string>("");
  const [resumeProfile, setResumeProfile] = useState<ResumeProfile>(EMPTY_RESUME);
  const [quickQaConfig, setQuickQaConfig] = useState<QuickQaConfig>(EMPTY_QUICK_QA);
  const [importingAudio, setImportingAudio] = useState(false);
  const [deletingRecordingId, setDeletingRecordingId] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<SettingsTabKey>("ai");
  const [notice, setNotice] = useState<{ kind: "info" | "warn" | "error"; text: string } | null>(
    null
  );

  const showNotice = useCallback((kind: "info" | "warn" | "error", text: string) => {
    setNotice({ kind, text });
  }, []);

  const loadSessionData = useCallback(async (sessionId: string) => {
    if (!isTauriRuntime()) return;
    const [recs, msgs] = await Promise.all([
      api.listRecordings(sessionId),
      api.listMessages(sessionId),
    ]);
    setRecordings(recs);
    setMessages(msgs);
    const imported = recs.find((r) => r.source_type === "import") ?? null;
    setLoadedRecording((prev) =>
      prev && recs.some((r) => r.id === prev.id) ? prev : imported
    );
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const list = await api.listDevices();
      setDevices(list);
    } catch (e) {
      showNotice("error", `枚举音频设备失败: ${String(e)}`);
    }
  }, [showNotice]);

  // Initial bootstrap
  useEffect(() => {
    if (!isTauriRuntime()) {
      const now = Date.now();
      setConfig(BROWSER_PREVIEW_CONFIG);
      setSessions([
        {
          id: "browser-preview",
          title: "界面预览会话",
          system_prompt: BROWSER_PREVIEW_CONFIG.system_prompt,
          ai_mode: "native_audio",
          created_at: now,
          updated_at: now,
        },
      ]);
      setActiveSessionId("browser-preview");
      setSecrets([
        { slot: "qwen_api_key", is_set: false, masked_preview: null, source: "none" },
        { slot: "deepseek_api_key", is_set: false, masked_preview: null, source: "none" },
        { slot: "native_api_key", is_set: false, masked_preview: null, source: "none" },
        { slot: "asr_api_key", is_set: false, masked_preview: null, source: "none" },
        { slot: "llm_api_key", is_set: false, masked_preview: null, source: "none" },
        { slot: "tts_api_key", is_set: false, masked_preview: null, source: "none" },
      ]);
      return;
    }
    let mounted = true;
    (async () => {
      try {
        const [devs, cfg, sess, secs, recov, st, ov, sks, skDir, pb, resProf, qaCfg] =
          await Promise.all([
            api.listDevices(),
            api.getConfig(),
            api.listSessions(),
            api.getSecretStatuses(),
            api.getRecoveredRecordings(),
            api.getEngineStatus(),
            api.getOverlayState(),
            api.listSkills(),
            api.getSkillsDir(),
            api.getPlaybackState(),
            api.getResumeProfile(),
            api.getQuickQaConfig(),
          ]);
        if (!mounted) return;
        setDevices(devs);
        setConfig(cfg);
        setSessions(sess);
        setSecrets(secs);
        setRecoveredRecordings(recov);
        setEngineStatus(st);
        setOverlayState(ov);
        setSkills(sks);
        setSkillsDir(skDir);
        setPlayback(pb);
        setResumeProfile(resProf);
        setQuickQaConfig(qaCfg);
        if (sess.length > 0) {
          setActiveSessionId(sess[0].id);
          await loadSessionData(sess[0].id);
        }
      } catch (e) {
        if (mounted) {
          showNotice("error", `初始化失败: ${String(e)}`);
        }
      }
    })();
    return () => {
      mounted = false;
    };
  }, [loadSessionData, showNotice]);

  // Subscribe to backend Tauri push events
  useEffect(() => {
    if (!isTauriRuntime()) return;
    const unlisteners: Array<() => void> = [];

    const bind = async () => {
      unlisteners.push(
        await events.onStatus((snap) => {
          setEngineStatus(snap);
          if (snap.phase === "idle") {
            setMeter(EMPTY_METER);
            setVad(null);
          } else if (snap.phase === "listening") {
            setVad(null);
          } else if (snap.phase === "recording") {
            setInspectedPeaks(null);
            setInspectedLabel(null);
          }
        })
      );

      unlisteners.push(await events.onMeter((m) => setMeter(m)));
      unlisteners.push(await events.onVad((v) => setVad(v)));
      unlisteners.push(await events.onPlayback((pb) => setPlayback(pb)));

      unlisteners.push(
        await events.onWaveformDelta((delta) => {
          setOverrunCount(delta.overrun_count);
          setEngineStatus((prev) => ({ ...prev, duration_ms: delta.duration_ms }));
          setLivePeaks((prev) => {
            const merged = prev.concat(delta.peaks);
            return merged.length > MAX_LIVE_PEAKS
              ? merged.slice(merged.length - MAX_LIVE_PEAKS)
              : merged;
          });
        })
      );

      unlisteners.push(
        await events.onRecordingCompleted(async (done) => {
          if (done.session_id) {
            const recs = await api.listRecordings(done.session_id);
            setRecordings(recs);
          }
        })
      );

      unlisteners.push(
        await events.onDiscarded((reason) => {
          showNotice("warn", reason);
        })
      );

      unlisteners.push(
        await events.onAudioError((err) => {
          showNotice("error", err);
        })
      );

      unlisteners.push(
        await events.onOverlayState((ov) => {
          setOverlayState(ov);
          setConfig((prev) =>
            prev
              ? {
                  ...prev,
                  overlay_enabled: ov.enabled,
                  overlay_hide_on_capture: ov.hide_on_capture,
                  overlay_click_through: ov.click_through,
                  overlay_show_question: ov.show_question ?? prev.overlay_show_question,
                  overlay_opacity: ov.opacity,
                  overlay_scale: ov.scale,
                }
              : prev
          );
        })
      );

      unlisteners.push(
        await events.onQuickQaUpdated((qaCfg) => {
          setQuickQaConfig(qaCfg);
        })
      );

      unlisteners.push(
        await events.onAiEvent((ev: AiPipelineEvent) => {
          switch (ev.type) {
            case "processing_started":
              setMessages((prev) =>
                ev.replaced_previous
                  ? [ev.user_message, ev.assistant_message]
                  : [...prev, ev.user_message, ev.assistant_message]
              );
              if (ev.replaced_previous && isTauriRuntime()) {
                api
                  .listRecordings(ev.session_id)
                  .then((recs) => setRecordings(recs))
                  .catch(() => {});
              }
              break;
            case "transcript_ready":
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === ev.user_message_id
                    ? { ...m, transcript: ev.transcript, content: ev.transcript }
                    : m
                )
              );
              break;
            case "token_delta":
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === ev.assistant_message_id
                    ? { ...m, content: m.content + ev.delta }
                    : m
                )
              );
              break;
            case "reply_completed":
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === ev.assistant_message_id
                    ? {
                        ...m,
                        content: ev.full_text,
                        model_name: ev.model_name ?? m.model_name,
                        status: "done",
                        ttft_ms: ev.ttft_ms,
                        total_ms: ev.total_ms,
                        prompt_tokens: ev.prompt_tokens,
                        output_tokens: ev.output_tokens,
                      }
                    : m
                )
              );
              break;
            case "reply_cancelled":
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === ev.assistant_message_id ? { ...m, status: "cancelled" } : m
                )
              );
              break;
            case "reply_error":
              if (ev.assistant_message_id) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === ev.assistant_message_id
                      ? { ...m, status: "error", error_message: ev.error }
                      : m
                  )
                );
              } else {
                showNotice("error", ev.error);
              }
              break;
          }
        })
      );
    };

    bind();
    return () => {
      unlisteners.forEach((fn) => fn());
    };
  }, [showNotice]);

  const filteredDevices = useMemo(() => {
    const src = config?.source_type ?? "mic";
    return devices.filter((d) => d.source_type === src);
  }, [devices, config?.source_type]);

  const isCapturing = engineStatus.phase !== "idle";
  const isStreamingReply = useMemo(
    () => messages.some((m) => m.status === "streaming"),
    [messages]
  );

  const persistConfigPatch = async (patch: Partial<AppConfig>) => {
    if (!config) return;
    const next = { ...config, ...patch };
    setConfig(next);
    if (isTauriRuntime()) {
      await api.saveConfig(next);
    }
  };

  const handleToggleCapture = async () => {
    if (!isTauriRuntime()) {
      showNotice(
        "warn",
        "当前在普通浏览器中仅支持界面预览，无法调用 Rust 音频采集内核。请切换到桌面上已打开的 AudioPilot 桌面窗口使用录音功能。"
      );
      return;
    }
    if (!activeSessionId) return;
    try {
      if (isCapturing) {
        await api.stopRecording();
      } else {
        setLivePeaks([]);
        setOverrunCount(0);
        setInspectedPeaks(null);
        setInspectedLabel(null);
        setNotice(null);
        await api.startRecording(activeSessionId);
      }
    } catch (e) {
      showNotice("error", String(e));
    }
  };

  const handleAbortCapture = async () => {
    try {
      await api.abortRecording();
      setLivePeaks([]);
      showNotice("info", "已取消本次录音，未发送给大模型");
    } catch (e) {
      showNotice("error", String(e));
    }
  };

  const handleSelectSession = async (id: string) => {
    setActiveSessionId(id);
    setInspectedPeaks(null);
    setInspectedLabel(null);
    await loadSessionData(id);
  };

  const handleCreateSession = async () => {
    if (!isTauriRuntime()) {
      showNotice("warn", "普通浏览器预览模式不连接本地 SQLite，请在 AudioPilot 桌面窗口中操作。");
      return;
    }
    const title = `新会话 ${sessions.length + 1}`;
    const created = await api.createSession(title);
    setSessions((prev) => [created, ...prev]);
    setActiveSessionId(created.id);
    setRecordings([]);
    setMessages([]);
  };

  const handleDeleteSession = async (id: string) => {
    if (!isTauriRuntime()) return;
    await api.deleteSession(id);
    const next = sessions.filter((s) => s.id !== id);
    setSessions(next);
    if (activeSessionId === id && next.length > 0) {
      setActiveSessionId(next[0].id);
      await loadSessionData(next[0].id);
    }
  };

  const handleInspectWaveform = async (recordingId: string, label?: string) => {
    if (!isTauriRuntime()) return;
    try {
      const peaks = await api.getRecordingWaveform(recordingId, 600);
      setInspectedPeaks(peaks);
      setInspectedLabel(label || recordingId.slice(0, 8));
    } catch (e) {
      showNotice("error", `加载波形失败: ${String(e)}`);
    }
  };

  const handleExportWav = async (recordingId: string) => {
    if (!isTauriRuntime()) return;
    try {
      const path = await api.exportRecordingWav(recordingId, false);
      if (path) {
        setConfig(await api.getConfig());
        showNotice("info", `已导出无损 WAV: ${path}`);
      }
    } catch (e) {
      showNotice("error", `导出 WAV 失败: ${String(e)}`);
    }
  };

  const handleImportAudio = async () => {
    if (!isTauriRuntime()) {
      showNotice("warn", "导入本地音频请在 AudioPilot 桌面窗口中操作。");
      return;
    }
    if (!activeSessionId || importingAudio) return;
    setImportingAudio(true);
    try {
      const rec = await api.importAudioFile(activeSessionId, false);
      if (rec) {
        const [recs, nextCfg] = await Promise.all([
          api.listRecordings(activeSessionId),
          api.getConfig(),
        ]);
        setRecordings(recs);
        setConfig(nextCfg);
        setLoadedRecording(rec);
        await handleInspectWaveform(
          rec.id,
          `${rec.device_name} (${(rec.duration_ms / 1000).toFixed(1)}s)`
        );
        showNotice(
          "info",
          `已导入「${rec.device_name}」（${(rec.duration_ms / 1000).toFixed(1)}s）。可直接点击「播放」「边播边录答」或「整段发给AI」。`
        );
      }
    } catch (e) {
      showNotice("error", `导入音频失败: ${String(e)}`);
    } finally {
      setImportingAudio(false);
    }
  };

  const handlePlayRecording = async (
    rec: RecordingRecord,
    recordWhilePlaying: boolean,
    startMs = 0
  ) => {
    if (!isTauriRuntime()) {
      showNotice("warn", "音频播放与边播边录请在 AudioPilot 桌面窗口中使用。");
      return;
    }
    try {
      setLoadedRecording(rec);
      // Toggle pause/resume when clicking plain Play on the currently loaded active track
      if (
        !recordWhilePlaying &&
        playback.recording_id === rec.id &&
        (playback.playing || playback.paused) &&
        startMs === 0
      ) {
        const nextPb = playback.playing
          ? await api.pausePlayback()
          : await api.resumePlayback();
        setPlayback(nextPb);
        return;
      }

      if (!recordWhilePlaying) {
        await handleInspectWaveform(
          rec.id,
          rec.source_type === "import"
            ? `${rec.device_name} (${(rec.duration_ms / 1000).toFixed(1)}s)`
            : `${(rec.duration_ms / 1000).toFixed(1)}s`
        );
      } else {
        setLivePeaks([]);
        setOverrunCount(0);
      }

      const nextPb = await api.playRecording(rec.id, recordWhilePlaying, startMs);
      setPlayback(nextPb);
      if (recordWhilePlaying) {
        const sec = ((config?.vad_silence_timeout_ms ?? 3000) / 1000).toFixed(1);
        showNotice(
          "info",
          `正在边播边录答「${rec.device_name}」：已自动开启系统内录，每停顿 ${sec}s 自动分段回答问题。`
        );
      }
    } catch (e) {
      showNotice("error", `播放音频失败: ${String(e)}`);
    }
  };

  const handleSeekPlayback = async (positionMs: number) => {
    if (!isTauriRuntime() || !loadedRecording) return;
    try {
      if (
        playback.recording_id === loadedRecording.id &&
        (playback.playing || playback.paused)
      ) {
        setPlayback(await api.seekPlayback(positionMs));
      } else {
        setPlayback(await api.playRecording(loadedRecording.id, false, positionMs));
      }
    } catch (e) {
      showNotice("error", `跳转播放进度失败: ${String(e)}`);
    }
  };

  const handleStopPlayback = async () => {
    if (!isTauriRuntime()) return;
    try {
      setPlayback(await api.stopPlayback(true));
    } catch (e) {
      showNotice("error", `停止播放失败: ${String(e)}`);
    }
  };

  const handleSetPlaybackSpeed = async (speed: number) => {
    setPlayback((prev) => ({ ...prev, speed }));
    if (!isTauriRuntime()) return;
    try {
      setPlayback(await api.setPlaybackSpeed(speed));
    } catch (e) {
      showNotice("error", `切换播放倍速失败: ${String(e)}`);
    }
  };

  const handleSetPlaybackVolume = async (volume: number) => {
    const clamped = Math.max(0, Math.min(1.5, volume));
    setPlayback((prev) => ({ ...prev, volume: clamped }));
    if (!isTauriRuntime()) return;
    try {
      setPlayback(await api.setPlaybackVolume(clamped));
    } catch (e) {
      showNotice("error", `调节播放音量失败: ${String(e)}`);
    }
  };

  const handleForceCutUtterance = async () => {
    if (!isTauriRuntime()) return;
    try {
      const triggered = await api.forceCutUtterance();
      if (triggered) {
        showNotice("info", "已手动切分当前问题并立即发送给 AI，同时继续监听下一句");
      } else {
        showNotice("warn", "当前尚未捕捉到正在录制的语音片段，请待说话开始后再切分");
      }
    } catch (e) {
      showNotice("error", `手动切句失败: ${String(e)}`);
    }
  };

  const handleDeleteRecording = async (rec: RecordingRecord) => {
    if (!isTauriRuntime() || deletingRecordingId) return;
    setDeletingRecordingId(rec.id);
    try {
      const dbBytes = await api.deleteRecording(rec.id, true);
      const nextRecs = activeSessionId ? await api.listRecordings(activeSessionId) : [];
      setRecordings(nextRecs);

      if (loadedRecording?.id === rec.id) {
        const nextImported = nextRecs.find((r) => r.source_type === "import") ?? null;
        setLoadedRecording(nextImported);
        setInspectedPeaks(null);
        setInspectedLabel(null);
      }
      if (playback.recording_id === rec.id) {
        setPlayback(EMPTY_PLAYBACK);
      }

      const mbText = dbBytes > 0 ? `（当前本地音频库 ${(dbBytes / (1024 * 1024)).toFixed(1)} MB）` : "";
      showNotice("info", `已删除「${rec.device_name}」并回收磁盘空间${mbText}`);
    } catch (e) {
      showNotice("error", `删除音频失败: ${String(e)}`);
    } finally {
      setDeletingRecordingId(null);
    }
  };

  const handleRetryRecording = async (recordingId: string, skipQuickQa = false) => {
    if (!isTauriRuntime()) return;
    try {
      await api.retryAiReply(recordingId, skipQuickQa);
    } catch (e) {
      showNotice("error", `重试大模型调用失败: ${String(e)}`);
    }
  };

  const quickButtonsMain = useMemo(
    () =>
      [...quickQaConfig.rules]
        .filter((r) => r.show_quick_button && r.title.trim() && r.answer.trim())
        .sort((a, b) => b.priority - a.priority),
    [quickQaConfig.rules]
  );

  return (
    <div className="app-shell">
      <SessionSidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        recordings={recordings}
        recoveredRecordings={recoveredRecordings}
        onSelectSession={handleSelectSession}
        onCreateSession={handleCreateSession}
        onDeleteSession={handleDeleteSession}
        onInspectRecording={(rec) => {
          setLoadedRecording(rec);
          handleInspectWaveform(
            rec.id,
            rec.source_type === "import"
              ? `${rec.device_name} (${(rec.duration_ms / 1000).toFixed(1)}s)`
              : `${(rec.duration_ms / 1000).toFixed(1)}s`
          );
        }}
        onPlayRecording={(rec, rwp) => handlePlayRecording(rec, rwp)}
        activePlaybackId={playback.recording_id}
        isPlaying={playback.playing}
        onImportAudio={handleImportAudio}
        importingAudio={importingAudio}
        onExportWav={handleExportWav}
        onDeleteRecording={handleDeleteRecording}
        deletingRecordingId={deletingRecordingId}
        onRetryRecording={handleRetryRecording}
        onOpenSettings={() => {
          setSettingsTab("ai");
          setSettingsOpen(true);
        }}
      />

      <main className="main-pane">
        {/* Top Audio Device & Mode Bar */}
        <header className="topbar">
          <div className="toolbar-group">
            <div className="pill-toggle" title="选择音频采集源">
              <button
                className={(config?.source_type ?? "mic") === "mic" ? "active" : ""}
                disabled={isCapturing}
                onClick={() =>
                  persistConfigPatch({
                    source_type: "mic" as AudioSourceType,
                    input_device_name: null,
                  })
                }
              >
                <Mic size={13} /> 麦克风
              </button>
              <button
                className={config?.source_type === "loopback" ? "active" : ""}
                disabled={isCapturing}
                onClick={() =>
                  persistConfigPatch({
                    source_type: "loopback" as AudioSourceType,
                    input_device_name: null,
                  })
                }
              >
                <Headphones size={13} /> 系统内录 (WASAPI)
              </button>
            </div>

            <select
              className="select-control"
              style={{ maxWidth: 250 }}
              disabled={isCapturing}
              value={config?.input_device_name ?? ""}
              onChange={(e) =>
                persistConfigPatch({ input_device_name: e.target.value || null })
              }
            >
              <option value="">默认设备（自动选择）</option>
              {filteredDevices.map((d) => (
                <option key={`${d.source_type}-${d.name}`} value={d.name}>
                  {d.name} ({Math.round(d.default_sample_rate / 1000)}kHz)
                </option>
              ))}
            </select>

            <button
              className="btn-ghost"
              onClick={refreshDevices}
              disabled={isCapturing}
              title="刷新音频设备列表"
            >
              <RefreshCw size={13} />
            </button>
          </div>

          <div className="toolbar-group">
            <div className="pill-toggle" title="录音结束触发方式">
              <button
                className={(config?.trigger_mode ?? "vad") === "vad" ? "active" : ""}
                disabled={isCapturing}
                onClick={() => persistConfigPatch({ trigger_mode: "vad" as TriggerMode })}
              >
                <Radio size={13} /> 停顿自动回复
              </button>
              <button
                className={config?.trigger_mode === "manual" ? "active" : ""}
                disabled={isCapturing}
                onClick={() => persistConfigPatch({ trigger_mode: "manual" as TriggerMode })}
              >
                仅手动停止
              </button>
            </div>

            {(config?.trigger_mode ?? "vad") === "vad" && (
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  fontSize: 12,
                  color: "var(--text-secondary)",
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  padding: "3px 8px",
                }}
                title="设置停止说话后等待几秒自动发送回复（0.5 ~ 30 秒）"
              >
                <span>静音</span>
                <input
                  type="number"
                  min={0.5}
                  max={30}
                  step={0.5}
                  disabled={isCapturing}
                  value={Number(((config?.vad_silence_timeout_ms ?? 3000) / 1000).toFixed(1))}
                  onChange={(e) => {
                    const sec = parseFloat(e.target.value);
                    if (!Number.isNaN(sec)) {
                      const clampedMs = Math.round(Math.max(0.5, Math.min(30, sec)) * 1000);
                      persistConfigPatch({ vad_silence_timeout_ms: clampedMs });
                    }
                  }}
                  style={{
                    width: 48,
                    background: "var(--bg-base)",
                    border: "1px solid var(--border)",
                    borderRadius: 5,
                    padding: "2px 5px",
                    fontSize: 12,
                    textAlign: "center",
                    color: "var(--accent-cyan)",
                    fontWeight: 600,
                  }}
                />
                <span>秒回复</span>
              </label>
            )}

            <div className="pill-toggle" title="对话记录保留策略">
              <button
                className={!(config?.keep_history_messages ?? false) ? "active" : ""}
                onClick={() => persistConfigPatch({ keep_history_messages: false })}
                title="默认：下一个回复出现时自动删除上一个回复记录"
              >
                仅留当前
              </button>
              <button
                className={config?.keep_history_messages ? "active" : ""}
                onClick={() => persistConfigPatch({ keep_history_messages: true })}
                title="保留所有历史回复记录并作为多轮上下文"
              >
                保留历史
              </button>
            </div>

            <button
              className="btn-ghost"
              onClick={async () => {
                if (!isTauriRuntime()) {
                  showNotice("warn", "屏幕浮窗仅在桌面端应用中可用");
                  return;
                }
                const nextVis = !(overlayState?.visible ?? false);
                const updated = await api.setOverlayVisible(nextVis);
                setOverlayState(updated);
              }}
              title="立即显示或隐藏屏幕顶部回复浮窗"
              style={
                overlayState?.visible
                  ? { borderColor: "rgba(56, 189, 248, 0.55)", color: "var(--accent-cyan)" }
                  : undefined
              }
            >
              <Layers size={13} />
              {overlayState?.visible ? "浮窗显示中" : "屏幕浮窗"}
            </button>

            <button
              className="btn-ghost"
              onClick={async () => {
                if (!isTauriRuntime()) return;
                const next = !(overlayState?.hide_on_capture ?? config?.overlay_hide_on_capture ?? false);
                const updated = await api.setOverlayHideOnCapture(next);
                setOverlayState(updated);
                showNotice(
                  "info",
                  next
                    ? "已开启「共享屏幕时隐藏」：浮窗在录屏/腾讯会议/Zoom 共享画面中隐形，仅自己屏幕可见"
                    : "已关闭「共享屏幕时隐藏」"
                );
              }}
              title="一键切换：共享屏幕或录屏时自动隐藏桌面浮窗（仅本机屏幕可见）"
              style={
                (overlayState?.hide_on_capture ?? config?.overlay_hide_on_capture)
                  ? { borderColor: "rgba(52, 211, 153, 0.55)", color: "#6ee7b7" }
                  : undefined
              }
            >
              {(overlayState?.hide_on_capture ?? config?.overlay_hide_on_capture) ? (
                <EyeOff size={13} />
              ) : (
                <Eye size={13} />
              )}
              共享隐藏
            </button>

            <button
              className="btn-ghost"
              onClick={async () => {
                if (!isTauriRuntime()) return;
                const next = !(overlayState?.click_through ?? config?.overlay_click_through ?? false);
                const updated = await api.setOverlayClickThrough(next);
                setOverlayState(updated);
                showNotice(
                  "info",
                  next
                    ? "已开启「鼠标穿透」：点击浮窗会穿透到底层应用，按 Ctrl+Shift+P 或点此按钮即可随时关闭"
                    : "已关闭「鼠标穿透」，现在可直接拖动浮窗（按 Ctrl+Shift+P 可再次开启）"
                );
              }}
              title="一键切换浮窗鼠标穿透（全局快捷键：Ctrl+Shift+P）"
              style={
                (overlayState?.click_through ?? config?.overlay_click_through)
                  ? { borderColor: "rgba(251, 191, 36, 0.6)", color: "#fde68a" }
                  : undefined
              }
            >
              <MousePointerClick size={13} />
              鼠标穿透
            </button>

            <button
              className="btn-ghost"
              onClick={() => persistConfigPatch({ tts_enabled: !config?.tts_enabled })}
              title="切换回复自动语音播报 (TTS)"
            >
              {config?.tts_enabled ? (
                <>
                  <Volume2 size={13} color="#34d399" /> TTS 开
                </>
              ) : (
                <>
                  <VolumeX size={13} /> TTS 关
                </>
              )}
            </button>

            <button
              className="btn-ghost"
              onClick={() => {
                setSettingsTab("resume");
                setSettingsOpen(true);
              }}
              title="上传 PDF/Word 简历生成专属画像（自动注入系统提示词），并使用 DeepSeek 深度完善简历"
              style={
                resumeProfile.enabled_in_prompt && resumeProfile.profile_markdown.trim()
                  ? { borderColor: "rgba(56, 189, 248, 0.65)", color: "#7dd3fc" }
                  : undefined
              }
            >
              <FileText size={13} />
              {resumeProfile.enabled_in_prompt && resumeProfile.profile_markdown.trim()
                ? "简历 ✓"
                : "简历"}
            </button>

            <button
              className="btn-ghost"
              onClick={() => {
                setSettingsTab("quick_qa");
                setSettingsOpen(true);
              }}
              title="管理固定问答规则（自动语音命中跳过大模型 + 快捷按钮/热键 0ms 秒出）"
              style={
                quickQaConfig.rules.some((r) => r.enabled || r.show_quick_button)
                  ? { borderColor: "rgba(251, 191, 36, 0.6)", color: "#fde68a" }
                  : undefined
              }
            >
              <Zap size={13} />
              {quickQaConfig.rules.some((r) => r.enabled || r.show_quick_button)
                ? `固定问答 (${
                    quickQaConfig.rules.filter((r) => r.enabled || r.show_quick_button).length
                  })`
                : "固定问答"}
            </button>

            <button
              className="btn-ghost"
              onClick={() => {
                setSettingsTab("skills");
                setSettingsOpen(true);
              }}
              title="管理与切换 SKILL.md 专项技能"
              style={
                skills.some((s) => s.enabled)
                  ? { borderColor: "rgba(129, 140, 248, 0.65)", color: "#c7d2fe" }
                  : undefined
              }
            >
              <Sparkles size={13} />
              {skills.some((s) => s.enabled)
                ? `Skills (${skills.filter((s) => s.enabled).length})`
                : "Skills"}
            </button>

            {config?.ai_mode === "qwen" && (
              <select
                className="select-control"
                aria-label="快速切换 Qwen 模型"
                title="快速切换 Qwen 语音模型（HTTP 多模态直连 / Realtime WebSocket）"
                disabled={isCapturing}
                value={config.qwen_model}
                onChange={async (e) => {
                  const nextModel = e.target.value;
                  await persistConfigPatch({ qwen_model: nextModel });
                  showNotice(
                    "info",
                    `已切换 Qwen 模型：${nextModel}（${
                      isQwenRealtimeModel(nextModel) ? "Realtime WebSocket" : "HTTP 多模态直连"
                    }）`
                  );
                }}
                style={{
                  maxWidth: 230,
                  padding: "5px 8px",
                  fontSize: 12,
                  borderColor: isQwenRealtimeModel(config.qwen_model)
                    ? "rgba(56, 189, 248, 0.55)"
                    : "var(--border)",
                  color: isQwenRealtimeModel(config.qwen_model) ? "#7dd3fc" : "var(--text-primary)",
                }}
              >
                {QWEN_MODEL_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label} ({opt.protocol === "realtime" ? "Realtime" : "HTTP"})
                  </option>
                ))}
                {!QWEN_MODEL_OPTIONS.some((opt) => opt.id === config.qwen_model) && (
                  <option value={config.qwen_model}>{config.qwen_model}</option>
                )}
              </select>
            )}

            <button
              className="btn-ghost"
              onClick={() => {
                setSettingsTab("ai");
                setSettingsOpen(true);
              }}
            >
              <Settings size={13} />
              {config?.ai_mode === "qwen"
                ? "设置"
                : config?.ai_mode === "deep_seek"
                  ? config.deepseek_model
                  : config?.ai_mode === "native_audio"
                    ? config.native_model
                    : config?.llm_model || "模型设置"}
            </button>
          </div>
        </header>

        {!inTauri && (
          <div className="banner warn">
            <span>
              当前正在普通浏览器（localhost:1420）中预览，浏览器无法访问 Rust 录音引擎（WASAPI / SQLite / 系统凭据库）。请切换到已打开的{" "}
              <strong>AudioPilot 桌面应用窗口</strong> 使用完整功能。
            </span>
          </div>
        )}

        {notice && (
          <div className={`banner ${notice.kind}`}>
            <span>{notice.text}</span>
            <button onClick={() => setNotice(null)} style={{ color: "inherit" }}>
              <XCircle size={15} />
            </button>
          </div>
        )}

        {/* M1 + M2 + M3 Real-time Audio Deck */}
        <section className="audio-deck">
          <WaveformCanvas
            peaks={inspectedPeaks ?? livePeaks}
            phase={engineStatus.phase}
            durationMs={
              inspectedPeaks && loadedRecording
                ? playback.recording_id === loadedRecording.id && (playback.playing || playback.paused)
                  ? playback.position_ms
                  : loadedRecording.duration_ms
                : engineStatus.duration_ms
            }
            sampleRate={engineStatus.sample_rate}
            channels={engineStatus.channels}
            deviceName={engineStatus.device_name}
            silenceElapsedMs={vad?.silence_elapsed_ms ?? engineStatus.silence_elapsed_ms}
            silenceTimeoutMs={
              vad?.silence_timeout_ms ??
              config?.vad_silence_timeout_ms ??
              engineStatus.silence_timeout_ms
            }
            inspectingLabel={inspectedLabel}
            onClearInspect={() => {
              setInspectedPeaks(null);
              setInspectedLabel(null);
            }}
            playheadRatio={
              inspectedPeaks &&
              loadedRecording &&
              playback.recording_id === loadedRecording.id &&
              playback.duration_ms > 0
                ? playback.position_ms / playback.duration_ms
                : null
            }
            onSeekRatio={
              inspectedPeaks && loadedRecording && loadedRecording.duration_ms > 0
                ? (ratio) =>
                    handleSeekPlayback(
                      Math.round(ratio * (playback.duration_ms || loadedRecording.duration_ms))
                    )
                : undefined
            }
          />

          {loadedRecording && (() => {
            const isActiveTrack = playback.recording_id === loadedRecording.id;
            const totalMs =
              (isActiveTrack && playback.duration_ms > 0
                ? playback.duration_ms
                : loadedRecording.duration_ms) || 1;
            const posMs = isActiveTrack ? Math.min(playback.position_ms, totalMs) : 0;
            const isPlayingThis = isActiveTrack && playback.playing;
            const isPausedThis = isActiveTrack && playback.paused;
            const isRwpThis = isActiveTrack && playback.record_while_playing && (isPlayingThis || isPausedThis);

            return (
              <div className={`player-bar ${isRwpThis ? "is-rwp" : ""}`}>
                <div className="player-meta" title={loadedRecording.device_name}>
                  <Volume2 size={14} color={isRwpThis ? "#34d399" : "#38bdf8"} style={{ flexShrink: 0 }} />
                  <span className="player-meta-name">{loadedRecording.device_name}</span>
                </div>

                {isRwpThis && (
                  <span className="player-badge">
                    <Radio size={11} /> 边播边录答中
                  </span>
                )}

                <button
                  className="btn-ghost"
                  onClick={() => handlePlayRecording(loadedRecording, false)}
                  title={isPlayingThis ? "暂停播放" : isPausedThis ? "继续播放" : "播放音频"}
                  style={{ padding: "5px 10px" }}
                >
                  {isPlayingThis ? <Pause size={13} /> : <Play size={13} />}
                  {isPlayingThis ? "暂停" : isPausedThis ? "继续" : "播放"}
                </button>

                <button
                  className={`btn-play-rwp ${isRwpThis ? "active" : ""}`}
                  onClick={() => {
                    if (isRwpThis) {
                      handleStopPlayback();
                    } else {
                      handlePlayRecording(loadedRecording, true, isPausedThis ? posMs : 0);
                    }
                  }}
                  title="播放该音频并同时开启系统内录 + 停顿自动分段回复，边听边自动回答每个问题"
                >
                  {isRwpThis ? <Square size={12} fill="currentColor" /> : <Radio size={13} />}
                  {isRwpThis ? "停止录答" : "边播边录答"}
                </button>

                {isRwpThis && (
                  <button
                    className="btn-cut-now"
                    onClick={handleForceCutUtterance}
                    disabled={
                      engineStatus.phase !== "recording" &&
                      engineStatus.phase !== "trailing_silence"
                    }
                    title={`立即切分当前正在听的问题并发送给 AI 回答，同时继续监听下一句（全局快捷键：${config?.hotkey_force_cut ?? "Alt+Shift+S"}）`}
                  >
                    <Scissors size={12} /> 切分并立刻回答
                  </button>
                )}

                {(isPlayingThis || isPausedThis) && !isRwpThis && (
                  <button
                    className="btn-ghost"
                    onClick={handleStopPlayback}
                    title="停止播放"
                    style={{ padding: "5px 9px" }}
                  >
                    <Square size={12} /> 停止
                  </button>
                )}

                <div className="player-seek-wrap">
                  <input
                    type="range"
                    className="player-seek"
                    min={0}
                    max={totalMs}
                    step={100}
                    value={posMs}
                    onChange={(e) => handleSeekPlayback(Number(e.target.value))}
                    aria-label="播放进度"
                  />
                  <span className="player-time">
                    {formatDuration(posMs)} / {formatDuration(totalMs)}
                  </span>
                </div>

                {/* Pitch-preserving playback speed selector */}
                <select
                  className="select-control player-speed"
                  value={Number((playback.speed || 1.0).toFixed(2))}
                  onChange={(e) => handleSetPlaybackSpeed(parseFloat(e.target.value))}
                  title="变速不变调（WSOLA 语音保真倍速，支持 0.75x ~ 2.0x）"
                  aria-label="播放倍速"
                >
                  <option value={0.75}>0.75x</option>
                  <option value={1}>1.0x</option>
                  <option value={1.25}>1.25x</option>
                  <option value={1.5}>1.5x</option>
                  <option value={2}>2.0x</option>
                </select>

                {/* Playback volume slider (0% - 150%) */}
                <div className="player-volume" title="调节导入音频播放音量（0% - 150%）">
                  <button
                    type="button"
                    className="player-vol-btn"
                    onClick={() =>
                      handleSetPlaybackVolume((playback.volume ?? 1.0) > 0.01 ? 0 : 1.0)
                    }
                    title={(playback.volume ?? 1.0) > 0.01 ? "静音" : "恢复 100% 音量"}
                  >
                    {(playback.volume ?? 1.0) > 0.01 ? (
                      <Volume2 size={13} />
                    ) : (
                      <VolumeX size={13} color="#f87171" />
                    )}
                  </button>
                  <input
                    type="range"
                    className="player-vol-slider"
                    min={0}
                    max={1.5}
                    step={0.05}
                    value={playback.volume ?? 1.0}
                    onChange={(e) => handleSetPlaybackVolume(parseFloat(e.target.value))}
                    aria-label="播放音量"
                  />
                  <span className="player-vol-pct">
                    {Math.round((playback.volume ?? 1.0) * 100)}%
                  </span>
                </div>

                <button
                  className="btn-ghost"
                  onClick={() => handleRetryRecording(loadedRecording.id)}
                  title="直接将整段音频一次性发送给当前大模型分析"
                  style={{ padding: "5px 9px", fontSize: 11.5 }}
                >
                  <RefreshCw size={12} /> 整段发给AI
                </button>

                <button
                  className="btn-ghost"
                  disabled={deletingRecordingId === loadedRecording.id}
                  onClick={() => handleDeleteRecording(loadedRecording)}
                  title="删除当前音频块并回收本地 SQLite 数据库磁盘空间（不会影响硬盘原文件）"
                  style={{
                    padding: "5px 9px",
                    fontSize: 11.5,
                    color: "#fca5a5",
                    borderColor: "rgba(248, 113, 113, 0.4)",
                  }}
                >
                  <Trash2 size={12} />{" "}
                  {deletingRecordingId === loadedRecording.id ? "删除中..." : "删除"}
                </button>
              </div>
            );
          })()}

          <div className="deck-controls">
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                className={`record-btn ${
                  isCapturing
                    ? engineStatus.phase === "listening"
                      ? "listening"
                      : "active"
                    : ""
                }`}
                onClick={handleToggleCapture}
                disabled={!activeSessionId}
              >
                {isCapturing ? (
                  <>
                    <Square size={14} fill="currentColor" />
                    {engineStatus.phase === "listening" ? "停止监听" : "立即停止并回复"}
                  </>
                ) : (
                  <>
                    <Mic size={15} />
                    开始录音
                  </>
                )}
              </button>

              {!isCapturing && (
                <button
                  className="btn-ghost"
                  onClick={handleImportAudio}
                  disabled={!activeSessionId || importingAudio}
                  title="导入本地音频或 Audacity 工程（WAV / MP3 / M4A / FLAC / OGG / AUP4 / AUP3），导入后可播放、边播边录答或整段发给 AI"
                >
                  <Upload size={14} />
                  {importingAudio ? "正在导入..." : "导入音频"}
                </button>
              )}

              {isCapturing &&
                (engineStatus.phase === "recording" ||
                  engineStatus.phase === "trailing_silence") && (
                  <button
                    className="btn-cut-now"
                    onClick={handleForceCutUtterance}
                    title={`手动立即切分当前这一句发送给 AI 回答，并保持监听（全局快捷键：${config?.hotkey_force_cut ?? "Alt+Shift+S"}）`}
                  >
                    <Scissors size={13} /> 切分并立刻回答
                  </button>
                )}

              {isCapturing && (
                <button className="btn-danger" onClick={handleAbortCapture}>
                  放弃本次
                </button>
              )}

              <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                热键: {config?.hotkey_toggle_record ?? "Alt+Shift+R"} 录音 ·{" "}
                {config?.hotkey_force_cut ?? "Alt+Shift+S"} 切句
              </span>
            </div>

            <LevelMeter
              meter={meter}
              vad={vad}
              vadEnabled={config?.trigger_mode === "vad"}
              echoSuppressed={engineStatus.echo_suppressed}
              overrunCount={overrunCount}
            />
          </div>
        </section>

        {/* Quick Q&A 0ms Shortcut Strip in Main Window */}
        {quickButtonsMain.length > 0 && (
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "6px 16px",
              borderBottom: "1px solid var(--border)",
              background: "rgba(245, 158, 11, 0.05)",
              overflowX: "auto",
              flexShrink: 0,
            }}
          >
            <span
              style={{
                fontSize: 11.5,
                fontWeight: 600,
                color: "#fbbf24",
                display: "inline-flex",
                alignItems: "center",
                gap: 4,
                whiteSpace: "nowrap",
              }}
            >
              <Zap size={12} /> 固定问答秒出：
            </span>
            {quickButtonsMain.map((rule) => (
              <button
                key={rule.id}
                className="icon-chip"
                onClick={async () => {
                  if (!isTauriRuntime()) return;
                  try {
                    await api.triggerQuickQa(rule.id);
                  } catch (e) {
                    showNotice("error", `触发固定问答失败: ${String(e)}`);
                  }
                }}
                style={{
                  borderColor: "rgba(251, 191, 36, 0.4)",
                  color: "#fde68a",
                  whiteSpace: "nowrap",
                }}
                title={
                  rule.hotkey
                    ? `一键秒出「${rule.title}」（全局热键：${rule.hotkey}）`
                    : `一键秒出「${rule.title}」`
                }
              >
                {rule.title}
                {rule.hotkey ? ` (${rule.hotkey})` : ""}
              </button>
            ))}
          </div>
        )}

        {/* M3 + M4 Streaming Auto-Reply Chat Thread */}
        <ChatStreamView
          messages={messages}
          isStreaming={isStreamingReply}
          onInspectWaveform={(recId) => handleInspectWaveform(recId)}
          onExportWav={handleExportWav}
          onRetryRecording={handleRetryRecording}
          onCancelStream={() => api.cancelAiReply()}
          onStopTts={() => api.stopTts()}
        />
      </main>

      {settingsOpen && config && (
        <SettingsModal
          config={config}
          initialTab={settingsTab}
          secrets={secrets}
          skills={skills}
          skillsDir={skillsDir}
          resumeProfile={resumeProfile}
          quickQaConfig={quickQaConfig}
          localHealth={localHealth}
          onSaveConfig={async (next) => {
            if (!isTauriRuntime()) {
              setConfig(next);
              showNotice("warn", "浏览器预览模式仅暂存当前页面，持久化设置请在 AudioPilot 桌面窗口操作");
              return;
            }
            const saved = await api.saveConfig(next);
            setConfig(saved);
            showNotice("info", "配置与系统提示词已保存并立即生效");
          }}
          onApplyOfflinePreset={async () => {
            if (!isTauriRuntime()) {
              showNotice("warn", "请在 AudioPilot 桌面窗口应用离线预设");
              return;
            }
            const saved = await api.applyOfflinePreset();
            setConfig(saved);
            showNotice("info", "已应用全本地离线预设（Whisper Server + Ollama + 系统原生 TTS）");
          }}
          onSetSecret={async (slot, value) => {
            if (!isTauriRuntime()) {
              showNotice("warn", "OS 凭据库仅在 AudioPilot 桌面窗口中可用");
              return;
            }
            await api.setSecret(slot, value);
            setSecrets(await api.getSecretStatuses());
            showNotice("info", "API Key 已加密存入操作系统安全凭据库");
          }}
          onDeleteSecret={async (slot) => {
            if (!isTauriRuntime()) return;
            await api.deleteSecret(slot);
            setSecrets(await api.getSecretStatuses());
          }}
          onToggleSkill={async (skillId, enabled) => {
            if (!isTauriRuntime()) return;
            const updated = await api.toggleSkill(skillId, enabled);
            setSkills(updated);
            setConfig(await api.getConfig());
            showNotice("info", enabled ? `已启用 Skill: ${skillId}` : `已关闭 Skill: ${skillId}`);
          }}
          onSaveSkill={async (input, enableNow) => {
            if (!isTauriRuntime()) return;
            const updated = await api.saveSkill(input, enableNow);
            setSkills(updated);
            setConfig(await api.getConfig());
            showNotice("info", `已保存 SKILL.md: ${input.name || input.id}`);
          }}
          onDeleteSkill={async (skillId) => {
            if (!isTauriRuntime()) return;
            const updated = await api.deleteSkill(skillId);
            setSkills(updated);
            setConfig(await api.getConfig());
            showNotice("info", `已删除 Skill: ${skillId}`);
          }}
          onUploadResume={async () => {
            if (!isTauriRuntime()) {
              throw new Error("上传简历文件请在 AudioPilot 桌面窗口操作");
            }
            const updated = await api.uploadResumeFile();
            if (updated) {
              setResumeProfile(updated);
            }
            return updated;
          }}
          onSaveResume={async (profile) => {
            if (!isTauriRuntime()) {
              setResumeProfile(profile);
              return profile;
            }
            const saved = await api.saveResumeProfile(profile);
            setResumeProfile(saved);
            return saved;
          }}
          onAnalyzeResume={async (params) => {
            if (!isTauriRuntime()) {
              throw new Error("AI 分析简历请在 AudioPilot 桌面窗口操作");
            }
            const updated = await api.analyzeResumeProfile(params);
            setResumeProfile(updated);
            showNotice(
              "info",
              `已通过 ${updated.last_model_used || "AI"} 生成专属简历画像，并自动注入系统提示词`
            );
            return updated;
          }}
          onEnhanceResume={async (params) => {
            if (!isTauriRuntime()) {
              throw new Error("AI 完善简历请在 AudioPilot 桌面窗口操作");
            }
            const updated = await api.enhanceResumeContent(params);
            setResumeProfile(updated);
            showNotice(
              "info",
              `已通过 ${updated.last_model_used || "DeepSeek"} 完成简历深度诊断与优化`
            );
            return updated;
          }}
          onExportEnhancedResume={async (content) => {
            if (!isTauriRuntime()) return null;
            const path = await api.exportEnhancedResume(content);
            if (path) {
              showNotice("info", `完善版简历已导出: ${path}`);
            }
            return path;
          }}
          onSaveQuickQa={async (nextCfg) => {
            if (!isTauriRuntime()) {
              const normalized: QuickQaConfig = {
                ...nextCfg,
                rules: nextCfg.rules.map((r, idx) => ({
                  ...r,
                  id: r.id.trim() || `local-${Date.now()}-${idx}`,
                })),
              };
              setQuickQaConfig(normalized);
              return normalized;
            }
            const saved = await api.saveQuickQaConfig(nextCfg);
            setQuickQaConfig(saved);
            showNotice("info", "固定问答规则与全局热键已保存并实时生效");
            return saved;
          }}
          onTestQuickQaMatch={async (question) => {
            if (!isTauriRuntime()) return null;
            return await api.testQuickQaMatch(question);
          }}
          onTriggerQuickQa={async (ruleId) => {
            if (!isTauriRuntime()) return;
            await api.triggerQuickQa(ruleId);
            showNotice("info", "已将固定问答推送到主界面与顶部浮窗");
          }}
          onRefreshLocalHealth={async () => {
            if (isTauriRuntime()) {
              setLocalHealth(await api.checkLocalServices());
            }
          }}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </div>
  );
};

export default App;
