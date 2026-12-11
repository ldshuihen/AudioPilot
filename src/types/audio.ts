export type AudioSourceType = "mic" | "loopback";
export type TriggerMode = "manual" | "vad";
export type AiMode = "qwen" | "deep_seek" | "native_audio" | "asr_cascade";
export type NativeAudioVendor = "gemini" | "open_ai_audio";
export type TtsMode = "qwen_dash_scope" | "system_native" | "open_ai_speech";
export type VadEngineKind = "neural_earshot" | "adaptive_energy";
export type EnginePhase =
  | "idle"
  | "listening"
  | "recording"
  | "trailing_silence"
  | "finalizing";
export type VadPhase = "listening" | "speaking" | "trailing_silence";

export interface AudioDeviceInfo {
  name: string;
  source_type: AudioSourceType;
  is_default: boolean;
  default_sample_rate: number;
  default_channels: number;
  host_name: string;
}

export interface RingBufferMetrics {
  capacity_samples: number;
  overrun_count: number;
  samples_written: number;
  samples_read: number;
}

export interface EngineStatusSnapshot {
  phase: EnginePhase;
  active_session_id: string | null;
  active_recording_id: string | null;
  device_name: string | null;
  source_type: AudioSourceType;
  trigger_mode: TriggerMode;
  sample_rate: number;
  channels: number;
  duration_ms: number;
  vad_probability: number;
  silence_elapsed_ms: number;
  silence_timeout_ms: number;
  echo_suppressed: boolean;
  ring_metrics: RingBufferMetrics;
}

export interface LevelMeterSnapshot {
  peak: number;
  rms: number;
  db_peak: number;
  db_rms: number;
  clipping: boolean;
}

export interface PlaybackStateSnapshot {
  recording_id: string | null;
  label: string | null;
  playing: boolean;
  paused: boolean;
  position_ms: number;
  duration_ms: number;
  record_while_playing: boolean;
  speed: number;
  volume: number;
}

export interface WaveformPeak {
  min: number;
  max: number;
  rms: number;
}

export interface WaveformDeltaPayload {
  recording_id: string;
  peaks: WaveformPeak[];
  duration_ms: number;
  overrun_count: number;
}

export interface VadTelemetryPayload {
  probability: number;
  phase: VadPhase;
  silence_elapsed_ms: number;
  silence_timeout_ms: number;
}

export interface SessionRecord {
  id: string;
  title: string;
  system_prompt: string;
  ai_mode: string;
  created_at: number;
  updated_at: number;
}

export interface RecordingRecord {
  id: string;
  session_id: string;
  device_name: string;
  source_type: string;
  sample_rate: number;
  channels: number;
  sample_format: string;
  total_samples: number;
  duration_ms: number;
  trigger_mode: string;
  status: string;
  created_at: number;
}

export interface RecoveredRecording {
  id: string;
  session_id: string;
  duration_ms: number;
  total_samples: number;
}

export interface MessageRecord {
  id: string;
  session_id: string;
  recording_id: string | null;
  role: "user" | "assistant" | "system";
  transcript: string | null;
  content: string;
  model_name: string | null;
  ttft_ms: number | null;
  total_ms: number | null;
  prompt_tokens: number | null;
  output_tokens: number | null;
  status: "streaming" | "done" | "cancelled" | "error";
  error_message: string | null;
  created_at: number;
}

export interface AppConfig {
  input_device_name: string | null;
  source_type: AudioSourceType;
  trigger_mode: TriggerMode;
  vad_engine: VadEngineKind;
  vad_threshold: number;
  vad_pre_roll_ms: number;
  vad_min_speech_ms: number;
  vad_silence_timeout_ms: number;
  max_recording_sec: number;
  prefer_opus_encoding: boolean;
  auto_reply_enabled: boolean;
  ai_mode: AiMode;
  qwen_base_url: string;
  qwen_model: string;
  qwen_enable_thinking: boolean;
  deepseek_base_url: string;
  deepseek_model: string;
  deepseek_reasoning_effort: string;
  native_vendor: NativeAudioVendor;
  native_base_url: string;
  native_model: string;
  asr_base_url: string;
  asr_model: string;
  asr_language: string;
  llm_base_url: string;
  llm_model: string;
  system_prompt: string;
  active_skill_ids: string[];
  context_window_messages: number;
  keep_history_messages: boolean;
  tts_enabled: boolean;
  tts_mode: TtsMode;
  qwen_tts_base_url: string;
  qwen_tts_model: string;
  qwen_tts_voice: string;
  tts_base_url: string;
  tts_model: string;
  tts_voice: string;
  tts_rate: number;
  tts_echo_cooldown_ms: number;
  continuous_vad_after_reply: boolean;
  hotkey_toggle_record: string;
  hotkey_force_cut?: string;
  overlay_enabled: boolean;
  overlay_hide_on_capture: boolean;
  overlay_click_through: boolean;
  overlay_show_question: boolean;
  overlay_opacity: number;
  overlay_scale: number;
  overlay_width?: number | null;
  overlay_height?: number | null;
  hotkey_toggle_click_through: string;
  last_export_dir?: string | null;
  last_import_dir?: string | null;
}

export interface QuickQaRule {
  id: string;
  title: string;
  trigger_description: string;
  keywords: string[];
  answer: string;
  enabled: boolean;
  show_quick_button: boolean;
  hotkey: string;
  max_question_chars: number;
  priority: number;
}

export interface QuickQaButtonItem {
  id: string;
  title: string;
  hotkey: string;
}

export interface QuickQaConfig {
  auto_match_enabled: boolean;
  match_mode: "semantic_router" | "semantic_inline" | "keyword_asr" | string;
  asr_precheck_mode: string;
  rules: QuickQaRule[];
}

export interface QuickQaMatchResult {
  rule: QuickQaRule;
  matched_expression: string;
  normalized_question: string;
}

export interface OverlayBounds {
  x: number;
  y: number;
  width: number;
  height: number;
  work_x: number;
  work_y: number;
  work_width: number;
  work_height: number;
}

export interface OverlayState {
  visible: boolean;
  enabled: boolean;
  hide_on_capture: boolean;
  click_through: boolean;
  show_question: boolean;
  opacity: number;
  scale: number;
  maximized?: boolean;
  hotkey_toggle_click_through: string;
  model_name: string | null;
  last_recording_id?: string | null;
  quick_buttons?: QuickQaButtonItem[];
  user_transcript: string | null;
  reply_content: string;
  status: "idle" | "streaming" | "done" | "cancelled" | "error";
  error_message: string | null;
  ttft_ms: number | null;
  total_ms: number | null;
}

export interface SkillRecord {
  id: string;
  name: string;
  description: string;
  instructions: string;
  enabled: boolean;
  file_path: string;
}

export interface UpsertSkillInput {
  id: string;
  name: string;
  description: string;
  instructions: string;
}

export interface ResumeProfile {
  enabled_in_prompt: boolean;
  source_file_name: string | null;
  target_role: string;
  target_jd: string;
  raw_text: string;
  profile_markdown: string;
  enhanced_markdown: string;
  last_model_used: string | null;
  updated_at: number;
}

export interface SecretStatus {
  slot: string;
  is_set: boolean;
  masked_preview: string | null;
  source: string;
}

export interface LocalServiceHealth {
  ollama_reachable: boolean;
  ollama_models: string[];
  ffmpeg_available: boolean;
}

export type AiPipelineEvent =
  | {
      type: "processing_started";
      session_id: string;
      recording_id: string;
      user_message: MessageRecord;
      assistant_message: MessageRecord;
      replaced_previous: boolean;
    }
  | {
      type: "transcript_ready";
      session_id: string;
      user_message_id: string;
      transcript: string;
    }
  | {
      type: "token_delta";
      session_id: string;
      assistant_message_id: string;
      delta: string;
    }
  | {
      type: "reply_completed";
      session_id: string;
      assistant_message_id: string;
      full_text: string;
      model_name?: string;
      ttft_ms: number | null;
      total_ms: number;
      prompt_tokens: number | null;
      output_tokens: number | null;
    }
  | {
      type: "reply_cancelled";
      session_id: string;
      assistant_message_id: string;
    }
  | {
      type: "reply_error";
      session_id: string;
      assistant_message_id: string | null;
      recording_id: string;
      error: string;
    };

export interface QwenModelOption {
  id: string;
  label: string;
  protocol: "http" | "realtime";
  desc: string;
}

export const QWEN_MODEL_OPTIONS: QwenModelOption[] = [
  {
    id: "qwen3.8-omni-flash",
    label: "qwen3.8-omni-flash",
    protocol: "http",
    desc: "HTTP 多模态直连（稳、快，支持思考开关）",
  },
  {
    id: "qwen-audio-3.1-realtime-plus",
    label: "qwen-audio-3.1-realtime-plus",
    protocol: "realtime",
    desc: "Realtime WebSocket 实时语音旗舰模型",
  },
  {
    id: "qwen3.8-omni-flash-realtime",
    label: "qwen3.8-omni-flash-realtime",
    protocol: "realtime",
    desc: "Realtime WebSocket 全模态轻量实时模型",
  },
  {
    id: "qwen-audio-3.1-realtime-flash",
    label: "qwen-audio-3.1-realtime-flash",
    protocol: "realtime",
    desc: "Realtime WebSocket 实时语音高速模型",
  },
  {
    id: "qwen3.5-omni-plus",
    label: "qwen3.5-omni-plus",
    protocol: "http",
    desc: "HTTP 多模态直连（Plus）",
  },
  {
    id: "qwen3.5-omni-flash",
    label: "qwen3.5-omni-flash",
    protocol: "http",
    desc: "HTTP 多模态直连（Flash）",
  },
];

export function isQwenRealtimeModel(model?: string | null): boolean {
  return (model ?? "").trim().toLowerCase().includes("realtime");
}
