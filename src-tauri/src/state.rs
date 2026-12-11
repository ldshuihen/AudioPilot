use serde::Serialize;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::mpsc;
use tracing::{error, info, warn};

use crate::ai::pipeline::{AiPipeline, AiPipelineEvent};
use crate::ai::quick_qa::{QuickQaButtonItem, QuickQaStore};
use crate::ai::resume::ResumeStore;
use crate::ai::skills::SkillStore;
use crate::ai::tts::TtsController;
use crate::audio::engine::{AudioEngine, EngineEvent, EnginePhase};
use crate::audio::playback::{PlaybackController, PlaybackEvent};
use crate::audio::summary::WaveformPeak;
use crate::config::AppConfig;
use crate::error::AppResult;
use crate::storage::block_store::{BlockStore, RecoveredRecording};
use crate::storage::db::Database;
use crate::storage::repo::Repository;

#[derive(Debug, Clone, Serialize)]
pub struct WaveformDeltaPayload {
    pub recording_id: String,
    pub peaks: Vec<WaveformPeak>,
    pub duration_ms: u64,
    pub overrun_count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct VadTelemetryPayload {
    pub probability: f32,
    pub phase: crate::audio::vad::VadPhase,
    pub silence_elapsed_ms: u32,
    pub silence_timeout_ms: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecordingCompletedNotice {
    pub session_id: String,
    pub recording_id: String,
    pub duration_ms: u64,
}

/// Synchronized state for the top-docked transparent desktop Overlay HUD window.
#[derive(Debug, Clone, Serialize)]
pub struct OverlayState {
    pub visible: bool,
    pub enabled: bool,
    pub hide_on_capture: bool,
    pub click_through: bool,
    pub show_question: bool,
    pub opacity: f32,
    pub scale: f32,
    pub maximized: bool,
    pub hotkey_toggle_click_through: String,
    pub model_name: Option<String>,
    pub last_recording_id: Option<String>,
    pub quick_buttons: Vec<QuickQaButtonItem>,
    pub user_transcript: Option<String>,
    pub reply_content: String,
    pub status: String, // "idle" | "streaming" | "done" | "cancelled" | "error"
    pub error_message: Option<String>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
}

impl OverlayState {
    pub fn from_config(cfg: &AppConfig) -> Self {
        Self {
            visible: false,
            enabled: cfg.overlay_enabled,
            hide_on_capture: cfg.overlay_hide_on_capture,
            click_through: cfg.overlay_click_through,
            show_question: cfg.overlay_show_question,
            opacity: cfg.overlay_opacity.clamp(0.25, 0.95),
            scale: cfg.overlay_scale.clamp(0.6, 1.8),
            maximized: false,
            hotkey_toggle_click_through: cfg.hotkey_toggle_click_through.clone(),
            model_name: None,
            last_recording_id: None,
            quick_buttons: Vec::new(),
            user_transcript: None,
            reply_content: String::new(),
            status: "idle".to_string(),
            error_message: None,
            ttft_ms: None,
            total_ms: None,
        }
    }
}

pub struct AppState {
    pub data_dir: PathBuf,
    pub config_path: PathBuf,
    pub config: Arc<RwLock<AppConfig>>,
    pub repo: Repository,
    pub block_store: BlockStore,
    pub skill_store: SkillStore,
    pub resume_store: ResumeStore,
    pub quick_qa_store: QuickQaStore,
    pub registered_qa_hotkeys: Arc<std::sync::Mutex<Vec<String>>>,
    pub audio_engine: AudioEngine,
    pub playback: PlaybackController,
    pub ai_pipeline: AiPipeline,
    pub ai_event_tx: mpsc::UnboundedSender<AiPipelineEvent>,
    pub recovered_on_startup: Arc<RwLock<Vec<RecoveredRecording>>>,
    pub active_session_id: Arc<RwLock<String>>,
    pub overlay_state: Arc<RwLock<OverlayState>>,
    pub overlay_prev_rect: Arc<std::sync::Mutex<Option<(i32, i32, u32, u32)>>>,
}

impl AppState {
    pub fn initialize(app_handle: AppHandle) -> AppResult<Self> {
        let data_dir = AppConfig::default_data_dir();
        std::fs::create_dir_all(&data_dir)?;

        let config_path = data_dir.join("config.json");
        let cfg = AppConfig::load_or_default(&config_path)?;
        let config = Arc::new(RwLock::new(cfg.clone()));

        let db_path = data_dir.join("audiopilot.db");
        let db = Database::open(&db_path)?;
        let repo = Repository::new(db.clone());
        let block_store = BlockStore::new(db.clone());
        let skill_store = SkillStore::new(data_dir.join("skills"))?;
        let resume_store = ResumeStore::load_or_default(data_dir.join("resume_profile.json"))?;
        let quick_qa_store = QuickQaStore::load_or_default(data_dir.join("quick_qa.json"))?;

        // M2: Crash recovery on startup (Audacity .aup3 pattern)
        let recovered = block_store.recover_unclosed_recordings()?;
        if !recovered.is_empty() {
            warn!(
                "Recovered {} unclosed recording(s) after unexpected shutdown",
                recovered.len()
            );
        }

        let default_session = repo.ensure_default_session(&cfg.system_prompt, "qwen")?;
        let active_session_id = Arc::new(RwLock::new(default_session.id));
        let mut initial_overlay = OverlayState::from_config(&cfg);
        initial_overlay.quick_buttons = quick_qa_store.quick_buttons();
        let overlay_state = Arc::new(RwLock::new(initial_overlay));

        let (engine_tx, mut engine_rx) = mpsc::unbounded_channel::<EngineEvent>();
        let (playback_tx, mut playback_rx) = mpsc::unbounded_channel::<PlaybackEvent>();
        let (ai_tx, mut ai_rx) = mpsc::unbounded_channel::<AiPipelineEvent>();

        let audio_engine = AudioEngine::spawn(repo.clone(), block_store.clone(), engine_tx);
        let playback = PlaybackController::spawn(playback_tx);
        let tts = TtsController::spawn(audio_engine.echo_gate_flag());
        let ai_pipeline = AiPipeline::with_stores(
            repo.clone(),
            block_store.clone(),
            Some(skill_store.clone()),
            Some(resume_store.clone()),
            Some(quick_qa_store.clone()),
            tts,
        );

        // Background task 1: Bridge AI Pipeline SSE events -> Main UI + Desktop Overlay HUD
        let app_for_ai = app_handle.clone();
        let cfg_for_ai = Arc::clone(&config);
        let overlay_for_ai = Arc::clone(&overlay_state);
        tauri::async_runtime::spawn(async move {
            while let Some(ev) = ai_rx.recv().await {
                let _ = app_for_ai.emit("ai:event", &ev);

                // Keep desktop Overlay HUD state synchronized in real time
                let should_show_overlay = match &ev {
                    AiPipelineEvent::ProcessingStarted {
                        recording_id,
                        user_message,
                        assistant_message,
                        ..
                    } => {
                        let cur_cfg = cfg_for_ai.read().map(|c| c.clone()).unwrap_or_default();
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            ov.enabled = cur_cfg.overlay_enabled;
                            ov.hide_on_capture = cur_cfg.overlay_hide_on_capture;
                            ov.click_through = cur_cfg.overlay_click_through;
                            ov.show_question = cur_cfg.overlay_show_question;
                            ov.opacity = cur_cfg.overlay_opacity.clamp(0.25, 0.95);
                            ov.scale = cur_cfg.overlay_scale.clamp(0.6, 1.8);
                            ov.model_name = assistant_message.model_name.clone();
                            ov.last_recording_id = if recording_id.trim().is_empty() {
                                None
                            } else {
                                Some(recording_id.clone())
                            };
                            ov.user_transcript = user_message
                                .transcript
                                .clone()
                                .or_else(|| Some(user_message.content.clone()));
                            ov.reply_content.clear();
                            ov.status = "streaming".to_string();
                            ov.error_message = None;
                            ov.ttft_ms = None;
                            ov.total_ms = None;
                            if cur_cfg.overlay_enabled {
                                ov.visible = true;
                            }
                        }
                        cur_cfg.overlay_enabled
                    }
                    AiPipelineEvent::TranscriptReady { transcript, .. } => {
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            ov.user_transcript = Some(transcript.clone());
                        }
                        false
                    }
                    AiPipelineEvent::TokenDelta { delta, .. } => {
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            ov.reply_content.push_str(delta);
                        }
                        false
                    }
                    AiPipelineEvent::ReplyCompleted {
                        full_text,
                        model_name,
                        ttft_ms,
                        total_ms,
                        ..
                    } => {
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            if let Some(m) = model_name {
                                ov.model_name = Some(m.clone());
                            }
                            ov.reply_content = full_text.clone();
                            ov.status = "done".to_string();
                            ov.ttft_ms = *ttft_ms;
                            ov.total_ms = Some(*total_ms);
                        }
                        false
                    }
                    AiPipelineEvent::ReplyCancelled { .. } => {
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            ov.status = "cancelled".to_string();
                        }
                        false
                    }
                    AiPipelineEvent::ReplyError { error, .. } => {
                        if let Ok(mut ov) = overlay_for_ai.write() {
                            ov.status = "error".to_string();
                            ov.error_message = Some(error.clone());
                        }
                        false
                    }
                };

                if should_show_overlay {
                    if let Some(ov_win) = app_for_ai.get_webview_window("overlay") {
                        let cur_cfg = cfg_for_ai.read().map(|c| c.clone()).unwrap_or_default();
                        let _ = ov_win.set_content_protected(cur_cfg.overlay_hide_on_capture);
                        let _ = ov_win.set_ignore_cursor_events(cur_cfg.overlay_click_through);
                        let _ = ov_win.set_always_on_top(true);
                        let _ = ov_win.show();
                    }
                }

                if let Ok(ov) = overlay_for_ai.read() {
                    let _ = app_for_ai.emit("overlay:state", &*ov);
                }
            }
        });

        // Background task 2: Bridge AudioEngine events -> UI + Auto-Trigger AI Pipeline + Barge-in
        let app_for_audio = app_handle.clone();
        let cfg_for_audio = Arc::clone(&config);
        let ai_for_audio = ai_pipeline.clone();
        let ai_tx_for_audio = ai_tx.clone();
        let playback_for_audio = playback.clone();
        tauri::async_runtime::spawn(async move {
            while let Some(ev) = engine_rx.recv().await {
                match ev {
                    EngineEvent::StatusChanged(snap) => {
                        let _ = app_for_audio.emit("audio:status", &snap);
                    }
                    EngineEvent::WaveformDelta {
                        recording_id,
                        peaks,
                        duration_ms,
                        overrun_count,
                    } => {
                        let _ = app_for_audio.emit(
                            "audio:waveform_delta",
                            WaveformDeltaPayload {
                                recording_id,
                                peaks,
                                duration_ms,
                                overrun_count,
                            },
                        );
                    }
                    EngineEvent::VadTelemetry {
                        probability,
                        phase,
                        silence_elapsed_ms,
                        silence_timeout_ms,
                    } => {
                        let _ = app_for_audio.emit(
                            "audio:vad",
                            VadTelemetryPayload {
                                probability,
                                phase,
                                silence_elapsed_ms,
                                silence_timeout_ms,
                            },
                        );
                    }
                    EngineEvent::SpeechDetectedBargeIn { .. } => {
                        // During "play imported audio & record loopback", do not prematurely cancel
                        // an in-flight answer when the next question starts playing in the clip.
                        if !playback_for_audio.is_recording_while_playing() {
                            ai_for_audio.cancel_active();
                        }
                    }
                    EngineEvent::RecordingCompleted(completed) => {
                        let _ = app_for_audio.emit(
                            "audio:recording_completed",
                            RecordingCompletedNotice {
                                session_id: completed.session_id.clone(),
                                recording_id: completed.recording_id.clone(),
                                duration_ms: completed.duration_ms,
                            },
                        );

                        let mut cur_cfg = cfg_for_audio
                            .read()
                            .map(|c| c.clone())
                            .unwrap_or_default();
                        let rwp = playback_for_audio.is_recording_while_playing();

                        if cur_cfg.auto_reply_enabled || rwp {
                            if rwp {
                                // Mute TTS while playing imported audio so TTS never talks over the clip
                                // or triggers EchoGate to block Loopback VAD from hearing the next question.
                                cur_cfg.tts_enabled = false;
                            }
                            info!(
                                "Recording {} completed -> auto-triggering AI reply pipeline (record_while_playing={})",
                                completed.recording_id, rwp
                            );
                            let pipeline = ai_for_audio.clone();
                            let ui_tx = ai_tx_for_audio.clone();
                            tauri::async_runtime::spawn(async move {
                                if let Err(e) =
                                    pipeline.process_recording(completed, cur_cfg, ui_tx).await
                                {
                                    error!("Auto-reply pipeline finished with error: {e}");
                                }
                            });
                        }
                    }
                    EngineEvent::RecordingDiscarded { reason } => {
                        let _ = app_for_audio.emit("audio:discarded", reason);
                    }
                    EngineEvent::Error(err) => {
                        let _ = app_for_audio.emit("audio:error", err);
                    }
                }
            }
        });

        // Background task 3: 30 Hz live level meter ticker (active only while capturing)
        let app_for_meter = app_handle.clone();
        let engine_for_meter = audio_engine.clone();
        tauri::async_runtime::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(33));
            loop {
                interval.tick().await;
                let st = engine_for_meter.status_snapshot();
                if st.phase != EnginePhase::Idle {
                    let meter = engine_for_meter.meter_snapshot();
                    let _ = app_for_meter.emit("audio:meter", &meter);
                }
            }
        });

        // Background task 4: Bridge PlaybackController events -> UI & finalize linked Loopback capture
        let app_for_pb = app_handle;
        let engine_for_pb = audio_engine.clone();
        tauri::async_runtime::spawn(async move {
            while let Some(ev) = playback_rx.recv().await {
                match ev {
                    PlaybackEvent::StateChanged(snap) => {
                        let _ = app_for_pb.emit("audio:playback", &snap);
                    }
                    PlaybackEvent::Finished {
                        recording_id,
                        record_while_playing,
                    } => {
                        info!(
                            "Playback finished for {} (record_while_playing={})",
                            recording_id, record_while_playing
                        );
                        if record_while_playing {
                            let eng = engine_for_pb.clone();
                            tauri::async_runtime::spawn(async move {
                                // Allow final played audio tail to flush through WASAPI mixer into Loopback
                                tokio::time::sleep(std::time::Duration::from_millis(180)).await;
                                if eng.status_snapshot().phase != EnginePhase::Idle {
                                    let _ = eng.stop();
                                }
                            });
                        }
                    }
                    PlaybackEvent::Error(err) => {
                        let _ = app_for_pb.emit("audio:error", err);
                    }
                }
            }
        });

        Ok(Self {
            data_dir,
            config_path,
            config,
            repo,
            block_store,
            skill_store,
            resume_store,
            quick_qa_store,
            registered_qa_hotkeys: Arc::new(std::sync::Mutex::new(Vec::new())),
            audio_engine,
            playback,
            ai_pipeline,
            ai_event_tx: ai_tx,
            recovered_on_startup: Arc::new(RwLock::new(recovered)),
            active_session_id,
            overlay_state,
            overlay_prev_rect: Arc::new(std::sync::Mutex::new(None)),
        })
    }

    pub fn current_config(&self) -> AppConfig {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    pub fn current_overlay_state(&self) -> OverlayState {
        self.overlay_state
            .read()
            .map(|o| o.clone())
            .unwrap_or_else(|_| OverlayState::from_config(&self.current_config()))
    }
}
