import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AiPipelineEvent,
  AppConfig,
  AudioDeviceInfo,
  EngineStatusSnapshot,
  LevelMeterSnapshot,
  LocalServiceHealth,
  MessageRecord,
  OverlayBounds,
  OverlayState,
  PlaybackStateSnapshot,
  QuickQaConfig,
  QuickQaMatchResult,
  RecordingRecord,
  RecoveredRecording,
  ResumeProfile,
  SecretStatus,
  SessionRecord,
  SkillRecord,
  UpsertSkillInput,
  VadTelemetryPayload,
  WaveformDeltaPayload,
  WaveformPeak,
} from "../types/audio";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const api = {
  // M1: Audio capture
  listDevices: () => invoke<AudioDeviceInfo[]>("list_devices"),
  getEngineStatus: () => invoke<EngineStatusSnapshot>("get_engine_status"),
  getLevelMeter: () => invoke<LevelMeterSnapshot>("get_level_meter"),
  startRecording: (sessionId: string) =>
    invoke<EngineStatusSnapshot>("start_recording", { sessionId }),
  stopRecording: () => invoke<void>("stop_recording"),
  abortRecording: () => invoke<void>("abort_recording"),
  forceCutUtterance: () => invoke<boolean>("force_cut_utterance"),
  toggleRecording: (sessionId?: string) =>
    invoke<EngineStatusSnapshot>("toggle_recording", { sessionId: sessionId ?? null }),

  // M2: SQLite sessions, recordings, waveform & export
  listSessions: () => invoke<SessionRecord[]>("list_sessions"),
  createSession: (title: string, systemPrompt?: string) =>
    invoke<SessionRecord>("create_session", {
      title,
      systemPrompt: systemPrompt ?? null,
    }),
  renameSession: (sessionId: string, title: string) =>
    invoke<void>("rename_session", { sessionId, title }),
  deleteSession: (sessionId: string) =>
    invoke<void>("delete_session", { sessionId }),
  listRecordings: (sessionId: string) =>
    invoke<RecordingRecord[]>("list_recordings", { sessionId }),
  deleteRecording: (recordingId: string, reclaimSpace = true) =>
    invoke<number>("delete_recording", { recordingId, reclaimSpace }),
  listMessages: (sessionId: string) =>
    invoke<MessageRecord[]>("list_messages", { sessionId }),
  getRecordingWaveform: (recordingId: string, targetBins = 480) =>
    invoke<WaveformPeak[]>("get_recording_waveform", { recordingId, targetBins }),
  exportRecordingWav: (recordingId: string, float32 = false, targetPath?: string | null) =>
    invoke<string | null>("export_recording_wav", {
      recordingId,
      float32,
      targetPath: targetPath ?? null,
    }),
  importAudioFile: (
    sessionId: string,
    autoReply?: boolean,
    sourcePath?: string | null
  ) =>
    invoke<RecordingRecord | null>("import_audio_file", {
      sessionId,
      autoReply: autoReply ?? null,
      sourcePath: sourcePath ?? null,
    }),
  getPlaybackState: () => invoke<PlaybackStateSnapshot>("get_playback_state"),
  playRecording: (
    recordingId: string,
    recordWhilePlaying = false,
    startMs = 0
  ) =>
    invoke<PlaybackStateSnapshot>("play_recording", {
      recordingId,
      recordWhilePlaying,
      startMs,
    }),
  pausePlayback: () => invoke<PlaybackStateSnapshot>("pause_playback"),
  resumePlayback: () => invoke<PlaybackStateSnapshot>("resume_playback"),
  seekPlayback: (positionMs: number) =>
    invoke<PlaybackStateSnapshot>("seek_playback", { positionMs }),
  setPlaybackSpeed: (speed: number) =>
    invoke<PlaybackStateSnapshot>("set_playback_speed", { speed }),
  setPlaybackVolume: (volume: number) =>
    invoke<PlaybackStateSnapshot>("set_playback_volume", { volume }),
  stopPlayback: (stopRecordingIfLinked = true) =>
    invoke<PlaybackStateSnapshot>("stop_playback", { stopRecordingIfLinked }),
  getRecoveredRecordings: () =>
    invoke<RecoveredRecording[]>("get_recovered_recordings"),

  // M3: Config & AI retry
  getConfig: () => invoke<AppConfig>("get_config"),
  saveConfig: (newConfig: AppConfig) =>
    invoke<AppConfig>("save_config", { newConfig }),
  applyQwenPreset: () => invoke<AppConfig>("apply_qwen_preset"),
  applyDeepSeekPreset: () => invoke<AppConfig>("apply_deepseek_preset"),
  applyOfflinePreset: () => invoke<AppConfig>("apply_offline_preset"),
  retryAiReply: (recordingId: string, skipQuickQa = false) =>
    invoke<void>("retry_ai_reply", { recordingId, skipQuickQa }),

  // M4: Barge-in, TTS, OS Keyring & Local service health
  cancelAiReply: () => invoke<void>("cancel_ai_reply"),
  stopTts: () => invoke<void>("stop_tts"),
  getSecretStatuses: () => invoke<SecretStatus[]>("get_secret_statuses"),
  setSecret: (slot: string, value: string) =>
    invoke<SecretStatus>("set_secret", { slot, value }),
  deleteSecret: (slot: string) =>
    invoke<SecretStatus>("delete_secret", { slot }),
  checkLocalServices: () =>
    invoke<LocalServiceHealth>("check_local_services"),

  // Desktop Floating Overlay HUD
  getOverlayState: () => invoke<OverlayState>("get_overlay_state"),
  setOverlayVisible: (visible: boolean) =>
    invoke<OverlayState>("set_overlay_visible", { visible }),
  setOverlayHideOnCapture: (enabled: boolean) =>
    invoke<OverlayState>("set_overlay_hide_on_capture", { enabled }),
  setOverlayClickThrough: (enabled: boolean) =>
    invoke<OverlayState>("set_overlay_click_through", { enabled }),
  setOverlayScale: (scale: number) =>
    invoke<OverlayState>("set_overlay_scale", { scale }),
  setOverlayMaximized: (maximized: boolean) =>
    invoke<OverlayState>("set_overlay_maximized", { maximized }),
  setOverlayShowQuestion: (enabled: boolean) =>
    invoke<OverlayState>("set_overlay_show_question", { enabled }),
  setOverlayOpacity: (opacity: number) =>
    invoke<OverlayState>("set_overlay_opacity", { opacity }),
  getOverlayBounds: () => invoke<OverlayBounds>("get_overlay_bounds"),
  setOverlayBounds: (params: {
    x: number;
    y: number;
    width: number;
    height: number;
    persist?: boolean;
  }) =>
    invoke<void>("set_overlay_bounds", {
      x: params.x,
      y: params.y,
      width: params.width,
      height: params.height,
      persist: params.persist ?? false,
    }),
  resetOverlayPosition: () => invoke<void>("reset_overlay_position"),

  // Skills (SKILL.md) management
  getSkillsDir: () => invoke<string>("get_skills_dir"),
  listSkills: () => invoke<SkillRecord[]>("list_skills"),
  toggleSkill: (skillId: string, enabled: boolean) =>
    invoke<SkillRecord[]>("toggle_skill", { skillId, enabled }),
  saveSkill: (input: UpsertSkillInput, enableNow = true) =>
    invoke<SkillRecord[]>("save_skill", { input, enableNow }),
  deleteSkill: (skillId: string) =>
    invoke<SkillRecord[]>("delete_skill", { skillId }),

  // Resume upload, AI profile extraction & DeepSeek resume enhancement
  getResumeProfile: () => invoke<ResumeProfile>("get_resume_profile"),
  saveResumeProfile: (profile: ResumeProfile) =>
    invoke<ResumeProfile>("save_resume_profile", { profile }),
  uploadResumeFile: (sourcePath?: string | null) =>
    invoke<ResumeProfile | null>("upload_resume_file", {
      sourcePath: sourcePath ?? null,
    }),
  analyzeResumeProfile: (params: {
    providerChoice?: string;
    rawText?: string;
    targetRole?: string;
    targetJd?: string;
  }) =>
    invoke<ResumeProfile>("analyze_resume_profile", {
      providerChoice: params.providerChoice ?? "auto",
      rawText: params.rawText ?? null,
      targetRole: params.targetRole ?? null,
      targetJd: params.targetJd ?? null,
    }),
  enhanceResumeContent: (params: {
    providerChoice?: string;
    rawText?: string;
    targetRole?: string;
    targetJd?: string;
    extraInstructions?: string;
  }) =>
    invoke<ResumeProfile>("enhance_resume_content", {
      providerChoice: params.providerChoice ?? "auto",
      rawText: params.rawText ?? null,
      targetRole: params.targetRole ?? null,
      targetJd: params.targetJd ?? null,
      extraInstructions: params.extraInstructions ?? null,
    }),
  exportEnhancedResume: (content?: string | null) =>
    invoke<string | null>("export_enhanced_resume", {
      content: content ?? null,
    }),

  // Fixed Q&A (auto voice interception + instant shortcut trigger)
  getQuickQaConfig: () => invoke<QuickQaConfig>("get_quick_qa_config"),
  saveQuickQaConfig: (config: QuickQaConfig) =>
    invoke<QuickQaConfig>("save_quick_qa_config", { config }),
  testQuickQaMatch: (question: string) =>
    invoke<QuickQaMatchResult | null>("test_quick_qa_match", { question }),
  triggerQuickQa: (ruleId: string) =>
    invoke<void>("trigger_quick_qa", { ruleId }),
};

export const events = {
  onStatus: (cb: (snap: EngineStatusSnapshot) => void): Promise<UnlistenFn> =>
    listen<EngineStatusSnapshot>("audio:status", (e) => cb(e.payload)),
  onMeter: (cb: (meter: LevelMeterSnapshot) => void): Promise<UnlistenFn> =>
    listen<LevelMeterSnapshot>("audio:meter", (e) => cb(e.payload)),
  onWaveformDelta: (cb: (delta: WaveformDeltaPayload) => void): Promise<UnlistenFn> =>
    listen<WaveformDeltaPayload>("audio:waveform_delta", (e) => cb(e.payload)),
  onVad: (cb: (vad: VadTelemetryPayload) => void): Promise<UnlistenFn> =>
    listen<VadTelemetryPayload>("audio:vad", (e) => cb(e.payload)),
  onRecordingCompleted: (
    cb: (notice: { session_id: string; recording_id: string; duration_ms: number }) => void
  ): Promise<UnlistenFn> =>
    listen("audio:recording_completed", (e) => cb(e.payload as never)),
  onDiscarded: (cb: (reason: string) => void): Promise<UnlistenFn> =>
    listen<string>("audio:discarded", (e) => cb(e.payload)),
  onAudioError: (cb: (err: string) => void): Promise<UnlistenFn> =>
    listen<string>("audio:error", (e) => cb(e.payload)),
  onAiEvent: (cb: (ev: AiPipelineEvent) => void): Promise<UnlistenFn> =>
    listen<AiPipelineEvent>("ai:event", (e) => cb(e.payload)),
  onOverlayState: (cb: (st: OverlayState) => void): Promise<UnlistenFn> =>
    listen<OverlayState>("overlay:state", (e) => cb(e.payload)),
  onPlayback: (cb: (pb: PlaybackStateSnapshot) => void): Promise<UnlistenFn> =>
    listen<PlaybackStateSnapshot>("audio:playback", (e) => cb(e.payload)),
  onQuickQaUpdated: (cb: (cfg: QuickQaConfig) => void): Promise<UnlistenFn> =>
    listen<QuickQaConfig>("quick_qa:updated", (e) => cb(e.payload)),
};
