use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::AppResult;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSourceType {
    Mic,
    Loopback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerMode {
    Manual,
    Vad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiMode {
    Qwen,
    DeepSeek,
    NativeAudio,
    AsrCascade,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeAudioVendor {
    Gemini,
    OpenAiAudio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsMode {
    QwenDashScope,
    SystemNative,
    OpenAiSpeech,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VadEngineKind {
    NeuralEarshot,
    AdaptiveEnergy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    // M1: Audio capture settings
    pub input_device_name: Option<String>,
    pub source_type: AudioSourceType,
    pub trigger_mode: TriggerMode,

    // M3: VAD settings
    pub vad_engine: VadEngineKind,
    pub vad_threshold: f32,
    pub vad_pre_roll_ms: u32,
    pub vad_min_speech_ms: u32,
    pub vad_silence_timeout_ms: u32,
    pub max_recording_sec: u32,
    pub prefer_opus_encoding: bool,

    // M3: AI Provider settings (API keys are NEVER saved here; stored in OS Keyring)
    pub auto_reply_enabled: bool,
    pub ai_mode: AiMode,
    pub qwen_base_url: String,
    pub qwen_model: String,
    pub qwen_enable_thinking: bool,
    pub deepseek_base_url: String,
    pub deepseek_model: String,
    pub deepseek_reasoning_effort: String,
    pub native_vendor: NativeAudioVendor,
    pub native_base_url: String,
    pub native_model: String,

    pub asr_base_url: String,
    pub asr_model: String,
    pub asr_language: String,

    pub llm_base_url: String,
    pub llm_model: String,
    pub system_prompt: String,
    pub active_skill_ids: Vec<String>,
    pub context_window_messages: usize,
    /// When false (default), only the latest conversation turn is kept;
    /// when a new reply starts, the previous turn is automatically deleted.
    /// Set true to retain full multi-turn conversation history.
    pub keep_history_messages: bool,

    // M4: TTS, Echo Gate, Offline & Hotkey
    pub tts_enabled: bool,
    pub tts_mode: TtsMode,
    pub qwen_tts_base_url: String,
    pub qwen_tts_model: String,
    pub qwen_tts_voice: String,
    pub tts_base_url: String,
    pub tts_model: String,
    pub tts_voice: String,
    pub tts_rate: f32,
    pub tts_echo_cooldown_ms: u64,
    pub continuous_vad_after_reply: bool,
    pub hotkey_toggle_record: String,
    pub hotkey_force_cut: String,

    // Desktop Floating Overlay HUD settings
    pub overlay_enabled: bool,
    pub overlay_hide_on_capture: bool,
    pub overlay_click_through: bool,
    pub overlay_show_question: bool,
    pub overlay_opacity: f32,
    pub overlay_scale: f32,
    pub overlay_width: Option<f64>,
    pub overlay_height: Option<f64>,
    pub hotkey_toggle_click_through: String,

    // Import / Export settings
    pub last_export_dir: Option<String>,
    pub last_import_dir: Option<String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            input_device_name: None,
            source_type: AudioSourceType::Mic,
            trigger_mode: TriggerMode::Vad,

            vad_engine: VadEngineKind::NeuralEarshot,
            vad_threshold: 0.40,
            vad_pre_roll_ms: 400,
            vad_min_speech_ms: 250,
            vad_silence_timeout_ms: 3000,
            max_recording_sec: 300,
            prefer_opus_encoding: false,

            auto_reply_enabled: true,
            ai_mode: AiMode::Qwen,
            qwen_base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1".to_string(),
            qwen_model: "qwen3.8-omni-flash".to_string(),
            qwen_enable_thinking: false,
            deepseek_base_url: "https://api.deepseek.com/v1".to_string(),
            deepseek_model: "DeepSeek-V4.1-Flash-1017".to_string(),
            deepseek_reasoning_effort: "low".to_string(),
            native_vendor: NativeAudioVendor::Gemini,
            native_base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
            native_model: "gemini-2.5-flash".to_string(),

            asr_base_url: "https://api.openai.com/v1".to_string(),
            asr_model: "whisper-1".to_string(),
            asr_language: "zh".to_string(),

            llm_base_url: "https://api.openai.com/v1".to_string(),
            llm_model: "gpt-4o-mini".to_string(),
            system_prompt: "你是 AudioPilot 智能语音助手。请先准确理解用户刚录制的语音内容，然后用简洁、清晰、有条理的中文直接回答或执行请求。".to_string(),
            active_skill_ids: Vec::new(),
            context_window_messages: 12,
            keep_history_messages: false,

            tts_enabled: true,
            tts_mode: TtsMode::QwenDashScope,
            qwen_tts_base_url: "https://dashscope.aliyuncs.com".to_string(),
            qwen_tts_model: "qwen-audio-3.1-tts-flash".to_string(),
            qwen_tts_voice: "longanhuan_v3.1".to_string(),
            tts_base_url: "https://api.openai.com/v1".to_string(),
            tts_model: "tts-1".to_string(),
            tts_voice: "alloy".to_string(),
            tts_rate: 1.0,
            tts_echo_cooldown_ms: 350,
            continuous_vad_after_reply: false,
            hotkey_toggle_record: "Alt+Shift+R".to_string(),
            hotkey_force_cut: "Alt+Shift+S".to_string(),

            overlay_enabled: true,
            overlay_hide_on_capture: false,
            overlay_click_through: false,
            overlay_show_question: true,
            overlay_opacity: 0.62,
            overlay_scale: 1.0,
            overlay_width: None,
            overlay_height: None,
            hotkey_toggle_click_through: "Ctrl+Shift+P".to_string(),

            last_export_dir: None,
            last_import_dir: None,
        }
    }
}

impl AppConfig {
    /// Apply Qwen DashScope preset (qwen3.8-omni-flash voice chat + qwen-audio-3.1-tts-flash TTS)
    pub fn apply_qwen_preset(&mut self) {
        self.ai_mode = AiMode::Qwen;
        self.qwen_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1".to_string();
        self.qwen_model = "qwen3.8-omni-flash".to_string();
        self.qwen_enable_thinking = false;
        self.tts_enabled = true;
        self.tts_mode = TtsMode::QwenDashScope;
        self.qwen_tts_base_url = "https://dashscope.aliyuncs.com".to_string();
        self.qwen_tts_model = "qwen-audio-3.1-tts-flash".to_string();
        self.qwen_tts_voice = "longanhuan_v3.1".to_string();
    }

    /// Apply DeepSeek end-to-end preset (DeepSeek /v1/tools/asr + DeepSeek-V4.1-Flash-1017)
    pub fn apply_deepseek_preset(&mut self) {
        self.ai_mode = AiMode::DeepSeek;
        self.deepseek_base_url = "https://api.deepseek.com/v1".to_string();
        self.deepseek_model = "DeepSeek-V4.1-Flash-1017".to_string();
        self.deepseek_reasoning_effort = "low".to_string();
    }

    /// Apply offline privacy preset (local whisper-server + local Ollama + system native TTS)
    pub fn apply_offline_preset(&mut self) {
        self.ai_mode = AiMode::AsrCascade;
        self.asr_base_url = "http://127.0.0.1:8080/v1".to_string();
        self.asr_model = "whisper-1".to_string();
        self.llm_base_url = "http://127.0.0.1:11434/v1".to_string();
        self.llm_model = "qwen2.5:7b".to_string();
        self.tts_mode = TtsMode::SystemNative;
    }

    pub fn load_or_default(path: &Path) -> AppResult<Self> {
        if !path.exists() {
            let cfg = Self::default();
            cfg.save(path)?;
            return Ok(cfg);
        }
        let raw = fs::read_to_string(path)?;
        let cfg: AppConfig = serde_json::from_str(&raw).unwrap_or_default();
        Ok(cfg)
    }

    pub fn save(&self, path: &Path) -> AppResult<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let raw = serde_json::to_string_pretty(self)?;
        fs::write(path, raw)?;
        Ok(())
    }

    pub fn default_data_dir() -> PathBuf {
        if let Some(proj) = directories::ProjectDirs::from("com", "audiopilot", "AudioPilot") {
            proj.data_local_dir().to_path_buf()
        } else {
            PathBuf::from(".audiopilot_data")
        }
    }
}
