use reqwest::Client;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use crate::ai::asr_cascade::AsrCascadeProvider;
use crate::ai::deepseek::DeepSeekProvider;
use crate::ai::native_audio::NativeAudioProvider;
use crate::ai::provider::{AiReplyProvider, AutoReplyRequest, HistoryTurn, ReplyStreamEvent};
use crate::ai::qwen::{is_qwen_realtime_model, QwenOmniProvider};
use crate::ai::resume::ResumeStore;
use crate::ai::secrets::{SecretSlot, SecretStore};
use crate::ai::skills::{compose_full_system_prompt, SkillStore};
use crate::ai::tts::{SentenceChunker, TtsController, TtsSpeechOptions};
use crate::audio::encoder::{encode_for_ai, trim_trailing_samples};
use crate::audio::engine::CompletedRecording;
use crate::audio::resampler::MonoResampler;
use crate::audio::vad::VAD_SAMPLE_RATE;
use crate::config::{AiMode, AppConfig};
use crate::error::{AppError, AppResult};
use crate::storage::block_store::BlockStore;
use crate::storage::repo::{MessageRecord, Repository};

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AiPipelineEvent {
    ProcessingStarted {
        session_id: String,
        recording_id: String,
        user_message: MessageRecord,
        assistant_message: MessageRecord,
        replaced_previous: bool,
    },
    TranscriptReady {
        session_id: String,
        user_message_id: String,
        transcript: String,
    },
    TokenDelta {
        session_id: String,
        assistant_message_id: String,
        delta: String,
    },
    ReplyCompleted {
        session_id: String,
        assistant_message_id: String,
        full_text: String,
        ttft_ms: Option<i64>,
        total_ms: i64,
        prompt_tokens: Option<i64>,
        output_tokens: Option<i64>,
    },
    ReplyCancelled {
        session_id: String,
        assistant_message_id: String,
    },
    ReplyError {
        session_id: String,
        assistant_message_id: Option<String>,
        recording_id: String,
        error: String,
    },
}

/// Orchestrates post-recording audio encoding, multi-turn history loading, dual AI providers,
/// SSE token streaming, SQLite persistence, TTS playback with EchoGate, and Barge-in cancellation.
#[derive(Clone)]
pub struct AiPipeline {
    client: Client,
    repo: Repository,
    block_store: BlockStore,
    skill_store: Option<SkillStore>,
    resume_store: Option<ResumeStore>,
    tts: TtsController,
    active_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl AiPipeline {
    pub fn new(repo: Repository, block_store: BlockStore, tts: TtsController) -> Self {
        Self::with_skills_and_resume(repo, block_store, None, None, tts)
    }

    pub fn with_skills(
        repo: Repository,
        block_store: BlockStore,
        skill_store: Option<SkillStore>,
        tts: TtsController,
    ) -> Self {
        Self::with_skills_and_resume(repo, block_store, skill_store, None, tts)
    }

    pub fn with_skills_and_resume(
        repo: Repository,
        block_store: BlockStore,
        skill_store: Option<SkillStore>,
        resume_store: Option<ResumeStore>,
        tts: TtsController,
    ) -> Self {
        let client = Client::builder()
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            repo,
            block_store,
            skill_store,
            resume_store,
            tts,
            active_cancel: Arc::new(Mutex::new(None)),
        }
    }

    pub fn http_client(&self) -> &Client {
        &self.client
    }

    /// Instant Barge-in: cancels any active HTTP/SSE stream and silences TTS immediately.
    pub fn cancel_active(&self) {
        if let Ok(mut guard) = self.active_cancel.lock() {
            if let Some(tok) = guard.take() {
                tok.cancel();
                info!("Cancelled active AI reply stream (barge-in)");
            }
        }
        self.tts.stop_immediately();
    }

    pub fn tts(&self) -> &TtsController {
        &self.tts
    }

    /// Re-runs AI auto-reply on any previously persisted SQLite recording (zero re-recording needed).
    pub async fn retry_recording(
        &self,
        recording_id: &str,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
    ) -> AppResult<()> {
        let rec = self.repo.get_recording(recording_id)?;
        let payload = CompletedRecording {
            session_id: rec.session_id,
            recording_id: rec.id,
            samples_16k_mono: Vec::new(),
            sample_rate_orig: rec.sample_rate,
            channels_orig: rec.channels,
            duration_ms: rec.duration_ms.max(0) as u64,
            trigger_mode: crate::config::TriggerMode::Manual,
            trim_trailing_samples: 0,
            overflowed_in_mem: true, // force rebuild from SQLite SampleBlocks
        };
        self.process_recording(payload, config, ui_tx).await
    }

    /// Full post-recording pipeline executed asynchronously when a recording finishes.
    pub async fn process_recording(
        &self,
        completed: CompletedRecording,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
    ) -> AppResult<()> {
        // Cancel any previous in-flight response cleanly
        self.cancel_active();

        let cancel = CancellationToken::new();
        {
            let mut guard = self.active_cancel.lock().unwrap();
            *guard = Some(cancel.clone());
        }

        let started_at = Instant::now();
        let provider = self.build_provider(&config);
        let model_label = provider.model_label();

        // 1. Obtain 16 kHz mono samples (fast in-memory cache OR rebuild from SQLite SampleBlocks)
        let samples_16k = if !completed.overflowed_in_mem && !completed.samples_16k_mono.is_empty() {
            completed.samples_16k_mono
        } else {
            let raw_pcm = self.block_store.read_recording_pcm(&completed.recording_id)?;
            if raw_pcm.is_empty() {
                return Err(AppError::Ai("录音块数据为空，无法发送给大模型".into()));
            }
            let mut rs = MonoResampler::new(
                completed.sample_rate_orig,
                VAD_SAMPLE_RATE,
                completed.channels_orig,
            )?;
            let mut out = Vec::new();
            rs.process_interleaved(&raw_pcm, &mut out)?;
            rs.flush(&mut out)?;
            out
        };

        // 2. Trim excess trailing silence & encode WAV / Opus
        // Qwen Realtime WebSocket models require uncompressed 16 kHz PCM16 (WAV), not Ogg/Opus.
        let use_opus = config.prefer_opus_encoding
            && !(config.ai_mode == AiMode::Qwen && is_qwen_realtime_model(&config.qwen_model));
        let trimmed = trim_trailing_samples(&samples_16k, completed.trim_trailing_samples, 3200);
        let encoded = encode_for_ai(trimmed, VAD_SAMPLE_RATE, use_opus)?;

        // 3. Load session metadata & handle keep-history vs single-turn auto-replace mode
        let session = self.repo.get_session(&completed.session_id)?;
        let replaced_previous = !config.keep_history_messages;
        let history: Vec<HistoryTurn> = if config.keep_history_messages {
            self.repo
                .recent_history(&completed.session_id, config.context_window_messages)?
                .into_iter()
                .map(|(role, content)| HistoryTurn { role, content })
                .collect()
        } else {
            // Default mode: delete previous turn when the next reply starts, preserving current recording
            self.repo
                .clear_previous_turn_for_session(&completed.session_id, &completed.recording_id)?;
            Vec::new()
        };

        // Always prioritize the user's latest saved global system_prompt so editing Settings takes
        // effect immediately even on existing sessions (like the default session), then append active Skills.
        let base_prompt = if !config.system_prompt.trim().is_empty() {
            config.system_prompt.clone()
        } else {
            session.system_prompt
        };

        let active_skills = match &self.skill_store {
            Some(store) if !config.active_skill_ids.is_empty() => store
                .load_active_skills(&config.active_skill_ids)
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let active_resume = self
            .resume_store
            .as_ref()
            .and_then(|s| s.active_profile_for_prompt());
        let system_prompt =
            compose_full_system_prompt(&base_prompt, active_resume.as_deref(), &active_skills);

        // 4. Create user audio bubble + streaming assistant placeholder in SQLite
        let user_label = format!(
            "[语音 {:.1}s · {}]",
            encoded.duration_ms as f64 / 1000.0,
            encoded.format.file_extension().to_uppercase()
        );
        let user_msg = self.repo.insert_message(
            &completed.session_id,
            Some(&completed.recording_id),
            "user",
            None,
            &user_label,
            None,
            "done",
        )?;
        let assistant_msg = self.repo.insert_message(
            &completed.session_id,
            Some(&completed.recording_id),
            "assistant",
            None,
            "",
            Some(&model_label),
            "streaming",
        )?;

        let _ = ui_tx.send(AiPipelineEvent::ProcessingStarted {
            session_id: completed.session_id.clone(),
            recording_id: completed.recording_id.clone(),
            user_message: user_msg.clone(),
            assistant_message: assistant_msg.clone(),
            replaced_previous,
        });

        // 5. Launch provider SSE stream & consume events concurrently
        let (stream_tx, mut stream_rx) = mpsc::unbounded_channel::<ReplyStreamEvent>();
        let req = AutoReplyRequest {
            audio: encoded,
            system_prompt,
            history,
            cancel: cancel.clone(),
            event_tx: stream_tx,
        };

        let provider_handle = tokio::spawn(async move { provider.stream_reply(req).await });

        let mut full_text = String::new();
        let mut ttft_ms: Option<i64> = None;
        let mut prompt_tokens: Option<i64> = None;
        let mut output_tokens: Option<i64> = None;
        let mut sentence_chunker = SentenceChunker::new();

        while let Some(ev) = stream_rx.recv().await {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => {
                    let _ = self.repo.finalize_message(
                        &user_msg.id,
                        &t,
                        Some(&t),
                        "done",
                        None,
                        None,
                        None,
                        None,
                        None,
                    );
                    let _ = ui_tx.send(AiPipelineEvent::TranscriptReady {
                        session_id: completed.session_id.clone(),
                        user_message_id: user_msg.id.clone(),
                        transcript: t,
                    });
                }
                ReplyStreamEvent::TokenDelta(delta) => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started_at.elapsed().as_millis() as i64);
                    }
                    full_text.push_str(&delta);
                    let _ = ui_tx.send(AiPipelineEvent::TokenDelta {
                        session_id: completed.session_id.clone(),
                        assistant_message_id: assistant_msg.id.clone(),
                        delta: delta.clone(),
                    });

                    if config.tts_enabled {
                        let tts_opts = TtsSpeechOptions::from_config(&config);
                        for sentence in sentence_chunker.push_delta(&delta) {
                            self.tts.enqueue_sentence(sentence, tts_opts.clone());
                        }
                    }
                }
                ReplyStreamEvent::Usage {
                    prompt_tokens: p,
                    output_tokens: o,
                } => {
                    prompt_tokens = p;
                    output_tokens = o;
                }
                ReplyStreamEvent::Done { full_text: done_txt } => {
                    if full_text.is_empty() && !done_txt.is_empty() {
                        full_text = done_txt;
                    }
                }
            }
        }

        let provider_result = match provider_handle.await {
            Ok(r) => r,
            Err(join_err) => Err(AppError::Ai(format!("AI worker panicked: {join_err}"))),
        };

        let total_ms = started_at.elapsed().as_millis() as i64;

        match provider_result {
            Ok(()) => {
                if config.tts_enabled {
                    if let Some(tail) = sentence_chunker.flush() {
                        self.tts
                            .enqueue_sentence(tail, TtsSpeechOptions::from_config(&config));
                    }
                }

                let _ = self.repo.finalize_message(
                    &assistant_msg.id,
                    &full_text,
                    None,
                    "done",
                    ttft_ms,
                    Some(total_ms),
                    prompt_tokens,
                    output_tokens,
                    None,
                );
                let _ = ui_tx.send(AiPipelineEvent::ReplyCompleted {
                    session_id: completed.session_id,
                    assistant_message_id: assistant_msg.id,
                    full_text,
                    ttft_ms,
                    total_ms,
                    prompt_tokens,
                    output_tokens,
                });
                Ok(())
            }
            Err(AppError::Cancelled) => {
                warn!("AI reply {} cancelled via barge-in", assistant_msg.id);
                let _ = self.repo.finalize_message(
                    &assistant_msg.id,
                    &full_text,
                    None,
                    "cancelled",
                    ttft_ms,
                    Some(total_ms),
                    prompt_tokens,
                    output_tokens,
                    Some("已被用户打断"),
                );
                let _ = ui_tx.send(AiPipelineEvent::ReplyCancelled {
                    session_id: completed.session_id,
                    assistant_message_id: assistant_msg.id,
                });
                Ok(())
            }
            Err(e) => {
                error!("AI reply failed: {e}");
                let msg = e.to_string();
                let _ = self.repo.finalize_message(
                    &assistant_msg.id,
                    &full_text,
                    None,
                    "error",
                    ttft_ms,
                    Some(total_ms),
                    prompt_tokens,
                    output_tokens,
                    Some(&msg),
                );
                let _ = ui_tx.send(AiPipelineEvent::ReplyError {
                    session_id: completed.session_id,
                    assistant_message_id: Some(assistant_msg.id),
                    recording_id: completed.recording_id,
                    error: msg,
                });
                Err(e)
            }
        }
    }

    fn build_provider(&self, config: &AppConfig) -> Box<dyn AiReplyProvider> {
        match config.ai_mode {
            AiMode::Qwen => {
                let api_key = SecretStore::get(SecretSlot::QwenApiKey).unwrap_or_default();
                Box::new(QwenOmniProvider::new(
                    self.client.clone(),
                    config.qwen_base_url.clone(),
                    config.qwen_model.clone(),
                    config.qwen_enable_thinking,
                    api_key,
                ))
            }
            AiMode::DeepSeek => {
                let api_key = SecretStore::get(SecretSlot::DeepSeekApiKey).unwrap_or_default();
                Box::new(DeepSeekProvider::new(
                    self.client.clone(),
                    config.deepseek_base_url.clone(),
                    config.deepseek_model.clone(),
                    config.deepseek_reasoning_effort.clone(),
                    api_key,
                ))
            }
            AiMode::NativeAudio => {
                let api_key = SecretStore::get(SecretSlot::NativeAudioApiKey).unwrap_or_default();
                Box::new(NativeAudioProvider::new(
                    self.client.clone(),
                    config.native_vendor,
                    config.native_base_url.clone(),
                    config.native_model.clone(),
                    api_key,
                ))
            }
            AiMode::AsrCascade => {
                let asr_key = SecretStore::get(SecretSlot::AsrApiKey).unwrap_or_default();
                let llm_key = SecretStore::get(SecretSlot::LlmApiKey).unwrap_or_default();
                Box::new(AsrCascadeProvider::new(
                    self.client.clone(),
                    config.asr_base_url.clone(),
                    config.asr_model.clone(),
                    config.asr_language.clone(),
                    asr_key,
                    config.llm_base_url.clone(),
                    config.llm_model.clone(),
                    llm_key,
                ))
            }
        }
    }
}
