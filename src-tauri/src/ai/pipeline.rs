use reqwest::Client;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

use crate::ai::asr_cascade::{transcribe_openai_asr, AsrCascadeProvider};
use crate::ai::deepseek::{resolve_deepseek_api_model, transcribe_deepseek_asr, DeepSeekProvider};
use crate::ai::native_audio::NativeAudioProvider;
use crate::ai::provider::{AiReplyProvider, AutoReplyRequest, HistoryTurn, ReplyStreamEvent};
use crate::ai::quick_qa::{
    classify_semantic_via_openai_compat, QuickQaConfig, QuickQaRule, QuickQaStore,
    SemanticRouterMatch, SEMANTIC_ROUTER_MIN_CONFIDENCE,
};
use crate::ai::qwen::{
    is_qwen_realtime_model, resolve_qwen_text_llm_model, transcribe_qwen_asr_with_context,
    QwenOmniProvider,
};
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
        #[serde(skip_serializing_if = "Option::is_none")]
        model_name: Option<String>,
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
    quick_qa_store: Option<QuickQaStore>,
    tts: TtsController,
    active_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl AiPipeline {
    pub fn new(repo: Repository, block_store: BlockStore, tts: TtsController) -> Self {
        Self::with_stores(repo, block_store, None, None, None, tts)
    }

    pub fn with_skills(
        repo: Repository,
        block_store: BlockStore,
        skill_store: Option<SkillStore>,
        tts: TtsController,
    ) -> Self {
        Self::with_stores(repo, block_store, skill_store, None, None, tts)
    }

    pub fn with_skills_and_resume(
        repo: Repository,
        block_store: BlockStore,
        skill_store: Option<SkillStore>,
        resume_store: Option<ResumeStore>,
        tts: TtsController,
    ) -> Self {
        Self::with_stores(repo, block_store, skill_store, resume_store, None, tts)
    }

    pub fn with_stores(
        repo: Repository,
        block_store: BlockStore,
        skill_store: Option<SkillStore>,
        resume_store: Option<ResumeStore>,
        quick_qa_store: Option<QuickQaStore>,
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
            quick_qa_store,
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
        self.retry_recording_with_options(recording_id, config, ui_tx, false)
            .await
    }

    pub async fn retry_recording_with_options(
        &self,
        recording_id: &str,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
        skip_quick_qa: bool,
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
        self.process_recording_with_options(payload, config, ui_tx, skip_quick_qa)
            .await
    }

    /// 0ms instant trigger: pushes a pre-configured fixed Q&A answer directly to SQLite, Main UI,
    /// Floating Overlay HUD, and optional TTS without calling any ASR or LLM API.
    pub async fn trigger_quick_qa(
        &self,
        session_id: &str,
        rule: QuickQaRule,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
    ) -> AppResult<()> {
        self.cancel_active();

        let replaced_previous = !config.keep_history_messages;
        if replaced_previous {
            self.repo.clear_previous_turn_for_session(session_id, "")?;
        }

        let question_label = if rule.title.trim().is_empty() {
            "快捷固定问答".to_string()
        } else {
            rule.title.trim().to_string()
        };
        let model_label = format!("quick-qa:{question_label}");
        let answer_text = rule.answer.clone();

        let user_msg = self.repo.insert_message(
            session_id,
            None,
            "user",
            Some(&question_label),
            &question_label,
            None,
            "done",
        )?;
        let assistant_msg = self.repo.insert_message(
            session_id,
            None,
            "assistant",
            None,
            &answer_text,
            Some(&model_label),
            "done",
        )?;
        let _ = self.repo.finalize_message(
            &assistant_msg.id,
            &answer_text,
            None,
            "done",
            Some(0),
            Some(0),
            None,
            None,
            None,
        );

        let _ = ui_tx.send(AiPipelineEvent::ProcessingStarted {
            session_id: session_id.to_string(),
            recording_id: String::new(),
            user_message: user_msg,
            assistant_message: assistant_msg.clone(),
            replaced_previous,
        });
        let _ = ui_tx.send(AiPipelineEvent::TokenDelta {
            session_id: session_id.to_string(),
            assistant_message_id: assistant_msg.id.clone(),
            delta: answer_text.clone(),
        });

        if config.tts_enabled {
            let mut chunker = SentenceChunker::new();
            let tts_opts = TtsSpeechOptions::from_config(&config);
            for sentence in chunker.push_delta(&answer_text) {
                self.tts.enqueue_sentence(sentence, tts_opts.clone());
            }
            if let Some(tail) = chunker.flush() {
                self.tts.enqueue_sentence(tail, tts_opts);
            }
        }

        let _ = ui_tx.send(AiPipelineEvent::ReplyCompleted {
            session_id: session_id.to_string(),
            assistant_message_id: assistant_msg.id,
            full_text: answer_text,
            model_name: Some(model_label),
            ttft_ms: Some(0),
            total_ms: 0,
            prompt_tokens: None,
            output_tokens: None,
        });
        Ok(())
    }

    /// Full post-recording pipeline executed asynchronously when a recording finishes.
    pub async fn process_recording(
        &self,
        completed: CompletedRecording,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
    ) -> AppResult<()> {
        self.process_recording_with_options(completed, config, ui_tx, false)
            .await
    }

    pub async fn process_recording_with_options(
        &self,
        completed: CompletedRecording,
        config: AppConfig,
        ui_tx: mpsc::UnboundedSender<AiPipelineEvent>,
        skip_quick_qa: bool,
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
        let mut system_prompt =
            compose_full_system_prompt(&base_prompt, active_resume.as_deref(), &active_skills);

        // Quick Q&A strategy selection:
        // - `semantic_router` (default): ASR -> isolated temp=0 JSON classifier (main LLM prompt stays 100% clean)
        // - `semantic_inline` (Plan B): inject routing block inline into main LLM system prompt
        // - `keyword_asr`: ASR -> local keyword rule matching
        let is_qwen_realtime =
            config.ai_mode == AiMode::Qwen && is_qwen_realtime_model(&config.qwen_model);
        let include_question_line =
            matches!(config.ai_mode, AiMode::Qwen | AiMode::NativeAudio) && !is_qwen_realtime;
        let mut quick_qa_inline_enabled = false;
        let want_semantic_router = !skip_quick_qa
            && self
                .quick_qa_store
                .as_ref()
                .map(|s| s.has_active_semantic_router_rules())
                .unwrap_or(false);
        let want_keyword_asr = !skip_quick_qa
            && self
                .quick_qa_store
                .as_ref()
                .map(|s| s.has_active_keyword_asr_rules())
                .unwrap_or(false);
        if !skip_quick_qa && !want_semantic_router && !want_keyword_asr {
            if let Some(qa_store) = &self.quick_qa_store {
                if qa_store.is_semantic_inline_mode() {
                    if let Some(routing_block) =
                        qa_store.build_semantic_routing_prompt_with_options(include_question_line)
                    {
                        if !system_prompt.trim().is_empty() {
                            system_prompt.push_str("\n\n");
                        }
                        system_prompt.push_str(&routing_block);
                        quick_qa_inline_enabled = true;
                    }
                }
            }
        }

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

        // 4.5. Isolated Semantic Router (recommended default) OR Keyword ASR pre-check interception
        let mut pre_transcribed: Option<String> = None;
        let mut router_evaluated = false;
        if !skip_quick_qa && (want_semantic_router || want_keyword_asr) {
            if let Some(qa_store) = &self.quick_qa_store {
                let qa_cfg = qa_store.snapshot();
                qa_store.log_router_event(&format!(
                    "START turn mode='{}' ai_mode='{:?}' model='{}' audio_ms={}",
                    qa_cfg.match_mode, config.ai_mode, model_label, encoded.duration_ms
                ));
                match self
                    .precheck_transcribe_for_quick_qa(&config, &qa_cfg, &encoded, &cancel)
                    .await
                {
                    Ok(Some(transcript)) if !transcript.trim().is_empty() => {
                        let clean_tr = transcript.trim().to_string();
                        router_evaluated = true;
                        let _ = self.repo.finalize_message(
                            &user_msg.id,
                            &clean_tr,
                            Some(&clean_tr),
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
                            transcript: clean_tr.clone(),
                        });

                        let matched_rule = match self
                            .evaluate_quick_qa_for_transcript(
                                &config,
                                qa_store,
                                &clean_tr,
                                want_semantic_router,
                                want_keyword_asr,
                                started_at,
                                &cancel,
                            )
                            .await
                        {
                            Ok(m) => m,
                            Err(AppError::Cancelled) => {
                                warn!(
                                    "AI reply {} cancelled during semantic router classification",
                                    assistant_msg.id
                                );
                                let total_ms = started_at.elapsed().as_millis() as i64;
                                let _ = self.repo.finalize_message(
                                    &assistant_msg.id,
                                    "",
                                    None,
                                    "cancelled",
                                    None,
                                    Some(total_ms),
                                    None,
                                    None,
                                    Some("已被用户打断"),
                                );
                                let _ = ui_tx.send(AiPipelineEvent::ReplyCancelled {
                                    session_id: completed.session_id,
                                    assistant_message_id: assistant_msg.id,
                                });
                                return Ok(());
                            }
                            Err(err) => {
                                warn!("Quick Q&A evaluation error (failing open): {err}");
                                None
                            }
                        };

                        if let Some((rule, match_detail)) = matched_rule {
                            let qa_label = format!("quick-qa:{}", rule.title);
                            let total_ms = started_at.elapsed().as_millis() as i64;
                            info!(
                                "Quick Q&A rule '{}' matched transcript '{}' via [{}] -> bypassed main LLM in {}ms",
                                rule.title, clean_tr, match_detail, total_ms
                            );
                            let _ = self
                                .repo
                                .update_message_model_name(&assistant_msg.id, &qa_label);
                            let _ = ui_tx.send(AiPipelineEvent::TokenDelta {
                                session_id: completed.session_id.clone(),
                                assistant_message_id: assistant_msg.id.clone(),
                                delta: rule.answer.clone(),
                            });

                            if config.tts_enabled {
                                let mut chunker = SentenceChunker::new();
                                let tts_opts = TtsSpeechOptions::from_config(&config);
                                for sentence in chunker.push_delta(&rule.answer) {
                                    self.tts.enqueue_sentence(sentence, tts_opts.clone());
                                }
                                if let Some(tail) = chunker.flush() {
                                    self.tts.enqueue_sentence(tail, tts_opts);
                                }
                            }

                            let _ = self.repo.finalize_message(
                                &assistant_msg.id,
                                &rule.answer,
                                None,
                                "done",
                                Some(total_ms),
                                Some(total_ms),
                                None,
                                None,
                                None,
                            );
                            let _ = ui_tx.send(AiPipelineEvent::ReplyCompleted {
                                session_id: completed.session_id,
                                assistant_message_id: assistant_msg.id,
                                full_text: rule.answer,
                                model_name: Some(qa_label),
                                ttft_ms: Some(total_ms),
                                total_ms,
                                prompt_tokens: None,
                                output_tokens: None,
                            });
                            return Ok(());
                        }

                        pre_transcribed = Some(clean_tr);
                    }
                    Ok(_) => {
                        qa_store.log_router_event("precheck ASR returned empty/None -> falling back");
                        if want_semantic_router {
                            if let Some(routing_block) = qa_store
                                .build_semantic_routing_prompt_with_options(include_question_line)
                            {
                                if !system_prompt.trim().is_empty() {
                                    system_prompt.push_str("\n\n");
                                }
                                system_prompt.push_str(&routing_block);
                                quick_qa_inline_enabled = true;
                            }
                        }
                    }
                    Err(AppError::Cancelled) => {
                        warn!("AI reply {} cancelled during Quick Q&A precheck", assistant_msg.id);
                        let total_ms = started_at.elapsed().as_millis() as i64;
                        let _ = self.repo.finalize_message(
                            &assistant_msg.id,
                            "",
                            None,
                            "cancelled",
                            None,
                            Some(total_ms),
                            None,
                            None,
                            Some("已被用户打断"),
                        );
                        let _ = ui_tx.send(AiPipelineEvent::ReplyCancelled {
                            session_id: completed.session_id,
                            assistant_message_id: assistant_msg.id,
                        });
                        return Ok(());
                    }
                    Err(err) => {
                        warn!("Quick Q&A precheck ASR failed (falling back to normal AI provider): {err}");
                        qa_store.log_router_event(&format!("precheck ASR ERROR: {err}"));
                    }
                }
            }
        }

        // 5. Launch provider SSE/WS stream & consume events concurrently
        let req_has_pre_transcript = pre_transcribed
            .as_ref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let transcript_published = Arc::new(AtomicBool::new(req_has_pre_transcript));
        let quick_qa_fallback_title: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let mut parallel_asr_spawned = false;

        // For Qwen Realtime speech-to-speech models, run lightweight `qwen3-asr-flash` in parallel
        // so the floating overlay always displays the real spoken question (on both normal replies
        // and Plan B Quick Q&A hits) without asking the Realtime model to echo `[提问]` on line 1.
        if is_qwen_realtime && !req_has_pre_transcript {
            let qwen_key = SecretStore::get(SecretSlot::QwenApiKey).unwrap_or_default();
            if !qwen_key.trim().is_empty() {
                parallel_asr_spawned = true;
                let asr_client = self.client.clone();
                let asr_base_url = config.qwen_base_url.clone();
                let asr_audio = encoded.clone();
                let asr_cancel = cancel.clone();
                let asr_repo = self.repo.clone();
                let asr_ui_tx = ui_tx.clone();
                let asr_session_id = completed.session_id.clone();
                let asr_user_msg_id = user_msg.id.clone();
                let asr_published = Arc::clone(&transcript_published);
                let asr_fallback_title = Arc::clone(&quick_qa_fallback_title);
                let asr_ctx = self
                    .quick_qa_store
                    .as_ref()
                    .and_then(|s| s.build_asr_context_hints());

                tokio::spawn(async move {
                    match transcribe_qwen_asr_with_context(
                        &asr_client,
                        &asr_base_url,
                        &qwen_key,
                        &asr_audio,
                        asr_ctx.as_deref(),
                        &asr_cancel,
                    )
                    .await
                    {
                        Ok(tr) if !tr.trim().is_empty() => {
                            if asr_cancel.is_cancelled() {
                                return;
                            }
                            let clean_tr = tr.trim().to_string();
                            asr_published.store(true, Ordering::Release);
                            let _ = asr_repo.finalize_message(
                                &asr_user_msg_id,
                                &clean_tr,
                                Some(&clean_tr),
                                "done",
                                None,
                                None,
                                None,
                                None,
                                None,
                            );
                            let _ = asr_ui_tx.send(AiPipelineEvent::TranscriptReady {
                                session_id: asr_session_id,
                                user_message_id: asr_user_msg_id,
                                transcript: clean_tr,
                            });
                        }
                        Ok(_) => {
                            if !asr_cancel.is_cancelled()
                                && !asr_published.load(Ordering::Acquire)
                            {
                                if let Some(title) =
                                    asr_fallback_title.lock().ok().and_then(|g| g.clone())
                                {
                                    let _ = asr_ui_tx.send(AiPipelineEvent::TranscriptReady {
                                        session_id: asr_session_id,
                                        user_message_id: asr_user_msg_id,
                                        transcript: title,
                                    });
                                }
                            }
                        }
                        Err(AppError::Cancelled) => {}
                        Err(e) => {
                            warn!("Parallel Qwen ASR for overlay question display failed: {e}");
                            if !asr_cancel.is_cancelled()
                                && !asr_published.load(Ordering::Acquire)
                            {
                                if let Some(title) =
                                    asr_fallback_title.lock().ok().and_then(|g| g.clone())
                                {
                                    let _ = asr_ui_tx.send(AiPipelineEvent::TranscriptReady {
                                        session_id: asr_session_id,
                                        user_message_id: asr_user_msg_id,
                                        transcript: title,
                                    });
                                }
                            }
                        }
                    }
                });
            }
        }

        let (stream_tx, mut stream_rx) = mpsc::unbounded_channel::<ReplyStreamEvent>();
        let provider_cancel = cancel.child_token();
        let req = AutoReplyRequest {
            audio: encoded,
            system_prompt,
            history,
            pre_transcribed,
            quick_qa_inline_enabled,
            cancel: provider_cancel.clone(),
            event_tx: stream_tx,
        };

        let provider_handle = tokio::spawn(async move { provider.stream_reply(req).await });

        let mut full_text = String::new();
        let mut ttft_ms: Option<i64> = None;
        let mut prompt_tokens: Option<i64> = None;
        let mut output_tokens: Option<i64> = None;
        let mut sentence_chunker = SentenceChunker::new();
        let mut matched_quick_qa: Option<QuickQaRule> = None;

        while let Some(ev) = stream_rx.recv().await {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => {
                    let clean_live = t.trim().to_string();
                    if !clean_live.is_empty() {
                        transcript_published.store(true, Ordering::Release);
                    }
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

                    // Second-chance live semantic interception: if precheck ASR was skipped or failed
                    // earlier, evaluate Quick Q&A as soon as the live provider emits its transcript!
                    if !router_evaluated
                        && !clean_live.is_empty()
                        && full_text.is_empty()
                        && !skip_quick_qa
                        && (want_semantic_router || want_keyword_asr)
                    {
                        if let Some(qa_store) = &self.quick_qa_store {
                            router_evaluated = true;
                            qa_store.log_router_event(&format!(
                                "SECOND-CHANCE live transcript evaluation for '{clean_live}'"
                            ));
                            if let Ok(Some((rule, detail))) = self
                                .evaluate_quick_qa_for_transcript(
                                    &config,
                                    qa_store,
                                    &clean_live,
                                    want_semantic_router,
                                    want_keyword_asr,
                                    started_at,
                                    &cancel,
                                )
                                .await
                            {
                                info!(
                                    "Second-chance semantic router matched '{}' via [{}] -> aborting main stream and serving preset answer",
                                    rule.title, detail
                                );
                                if ttft_ms.is_none() {
                                    ttft_ms = Some(started_at.elapsed().as_millis() as i64);
                                }
                                provider_cancel.cancel();
                                matched_quick_qa = Some(rule);
                                break;
                            }
                        }
                    }
                }
                ReplyStreamEvent::QuickQaHit(raw_token) => {
                    if let Some(rule) = self
                        .quick_qa_store
                        .as_ref()
                        .and_then(|s| s.resolve_hit_rule(&raw_token))
                    {
                        info!(
                            "Plan B semantic Quick Q&A matched '{}' (token='{}') -> aborting model stream & serving local preset answer",
                            rule.title, raw_token
                        );
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started_at.elapsed().as_millis() as i64);
                        }
                        provider_cancel.cancel();
                        matched_quick_qa = Some(rule);
                        break;
                    } else {
                        warn!(
                            "Model emitted unrecognized Quick Q&A token '{}' — ignoring",
                            raw_token
                        );
                    }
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

        if let Some(rule) = matched_quick_qa {
            provider_handle.abort();
            if !transcript_published.load(Ordering::Acquire) {
                let fallback_clean = if rule.title.trim().is_empty() {
                    user_label.clone()
                } else {
                    format!("{}（{}）", rule.title.trim(), user_label)
                };
                if let Ok(mut g) = quick_qa_fallback_title.lock() {
                    *g = Some(fallback_clean.clone());
                }
                let display_q = if parallel_asr_spawned {
                    if rule.title.trim().is_empty() {
                        format!("{user_label}（识别原话中...）")
                    } else {
                        format!("{}（正在识别提问原话...）", rule.title.trim())
                    }
                } else {
                    fallback_clean.clone()
                };
                let _ = self.repo.finalize_message(
                    &user_msg.id,
                    &fallback_clean,
                    Some(&fallback_clean),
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
                    transcript: display_q,
                });
            }
            let qa_label = format!("quick-qa:{}", rule.title);
            let total_ms = started_at.elapsed().as_millis() as i64;
            let _ = self
                .repo
                .update_message_model_name(&assistant_msg.id, &qa_label);
            let _ = ui_tx.send(AiPipelineEvent::TokenDelta {
                session_id: completed.session_id.clone(),
                assistant_message_id: assistant_msg.id.clone(),
                delta: rule.answer.clone(),
            });

            if config.tts_enabled {
                let mut chunker = SentenceChunker::new();
                let tts_opts = TtsSpeechOptions::from_config(&config);
                for sentence in chunker.push_delta(&rule.answer) {
                    self.tts.enqueue_sentence(sentence, tts_opts.clone());
                }
                if let Some(tail) = chunker.flush() {
                    self.tts.enqueue_sentence(tail, tts_opts);
                }
            }

            let _ = self.repo.finalize_message(
                &assistant_msg.id,
                &rule.answer,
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
                full_text: rule.answer,
                model_name: Some(qa_label),
                ttft_ms,
                total_ms,
                prompt_tokens,
                output_tokens,
            });
            return Ok(());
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
                    model_name: None,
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

    async fn evaluate_quick_qa_for_transcript(
        &self,
        config: &AppConfig,
        qa_store: &QuickQaStore,
        clean_tr: &str,
        want_semantic_router: bool,
        want_keyword_asr: bool,
        started_at: Instant,
        cancel: &CancellationToken,
    ) -> AppResult<Option<(QuickQaRule, String)>> {
        if want_semantic_router {
            qa_store.log_router_event(&format!(
                "ASR transcript: '{clean_tr}' (asr_ready={}ms)",
                started_at.elapsed().as_millis()
            ));

            // Tier 1: instant local fuzzy/exact match (e.g. exact sample question or HSBC~HBase mishear)
            if let Some((rule, score, via)) = qa_store
                .fuzzy_match_transcript(clean_tr)
                .filter(|(_, score, _)| *score >= 0.90)
            {
                qa_store.log_router_event(&format!(
                    "HIT tier1 local-fuzzy score={score:.2} rule='{}' via {via}",
                    rule.title
                ));
                return Ok(Some((rule, format!("local-fuzzy {score:.2} {via}"))));
            }

            // Tier 2: LLM semantic understanding + intent matching (`qwen-plus` / DeepSeek / custom LLM, temp=0, non-thinking)
            let mut classifier_failed = false;
            match self
                .classify_quick_qa_semantic(config, qa_store, clean_tr, cancel)
                .await
            {
                Ok(Some(hit)) => {
                    qa_store.log_router_event(&format!(
                        "HIT tier2 semantic-llm conf={:.2} rule='{}' intent='{}' ({}ms)",
                        hit.confidence,
                        hit.rule.title,
                        hit.reason,
                        started_at.elapsed().as_millis()
                    ));
                    let detail = format!("semantic_router conf={:.2} ({})", hit.confidence, hit.reason);
                    return Ok(Some((hit.rule, detail)));
                }
                Ok(None) => {
                    info!("Semantic router returned NO MATCH for '{clean_tr}'");
                }
                Err(AppError::Cancelled) => return Err(AppError::Cancelled),
                Err(err) => {
                    classifier_failed = true;
                    warn!("Semantic router failed (falling back to local matching): {err}");
                    qa_store.log_router_event(&format!("classifier ERROR: {err}"));
                }
            }

            // Tier 3: local safety net (0.84 fuzzy always; keyword fallback when classifier errored/timed out)
            if let Some((rule, score, via)) = qa_store
                .fuzzy_match_transcript(clean_tr)
                .filter(|(_, score, _)| *score >= 0.84)
            {
                qa_store.log_router_event(&format!(
                    "HIT tier3 local-fuzzy score={score:.2} rule='{}' via {via}",
                    rule.title
                ));
                return Ok(Some((rule, format!("local-fuzzy {score:.2} {via}"))));
            }
            if classifier_failed {
                if let Some(hit) = qa_store.match_transcript(clean_tr) {
                    qa_store.log_router_event(&format!(
                        "HIT tier3 keyword '{}' rule='{}'",
                        hit.matched_expression, hit.rule.title
                    ));
                    return Ok(Some((
                        hit.rule,
                        format!("keyword-fallback {}", hit.matched_expression),
                    )));
                }
            }

            qa_store.log_router_event(&format!(
                "MISS -> main LLM auto-reply (classifier_failed={classifier_failed}) for '{clean_tr}'"
            ));
            Ok(None)
        } else if want_keyword_asr {
            Ok(qa_store
                .match_transcript(clean_tr)
                .map(|hit| (hit.rule, hit.matched_expression)))
        } else {
            Ok(None)
        }
    }

    async fn classify_quick_qa_semantic(
        &self,
        config: &AppConfig,
        qa_store: &QuickQaStore,
        transcript: &str,
        cancel: &CancellationToken,
    ) -> AppResult<Option<SemanticRouterMatch>> {
        let Some((sys_prompt, usr_prompt)) = qa_store.build_isolated_classifier_messages(transcript)
        else {
            return Ok(None);
        };

        let qwen_key = SecretStore::get(SecretSlot::QwenApiKey).unwrap_or_default();
        let deepseek_key = SecretStore::get(SecretSlot::DeepSeekApiKey).unwrap_or_default();
        let llm_key = SecretStore::get(SecretSlot::LlmApiKey).unwrap_or_default();
        let local_llm = config.llm_base_url.contains("127.0.0.1")
            || config.llm_base_url.contains("localhost");

        let (used_model, raw) = match config.ai_mode {
            AiMode::Qwen if !qwen_key.trim().is_empty() => {
                // Strong semantic comprehension first (`qwen-plus` with `enable_thinking: false`),
                // then ultra-fast fallbacks (`qwen-flash` -> `qwen-turbo` -> configured Qwen text model).
                let fallback_text = resolve_qwen_text_llm_model(&config.qwen_model);
                let mut candidates = vec![
                    "qwen-plus".to_string(),
                    "qwen-flash".to_string(),
                    "qwen-turbo".to_string(),
                ];
                if !candidates.iter().any(|c| c == &fallback_text) {
                    candidates.push(fallback_text);
                }
                let mut last_err: Option<AppError> = None;
                let mut result: Option<(String, String)> = None;
                let router_started = Instant::now();
                for candidate in candidates {
                    if result.is_none() && last_err.is_some() && router_started.elapsed().as_millis() > 3500 {
                        warn!("Semantic router time budget exhausted; skipping remaining candidates");
                        break;
                    }
                    match classify_semantic_via_openai_compat(
                        &self.client,
                        &config.qwen_base_url,
                        &qwen_key,
                        &candidate,
                        &sys_prompt,
                        &usr_prompt,
                        cancel,
                    )
                    .await
                    {
                        Ok(s) if !s.trim().is_empty() => {
                            result = Some((candidate, s));
                            break;
                        }
                        Ok(_) => {
                            warn!("Semantic router model {candidate} returned empty content; trying fallback");
                            last_err = Some(AppError::Ai(format!(
                                "Semantic router model {candidate} returned empty content"
                            )));
                        }
                        Err(AppError::Cancelled) => return Err(AppError::Cancelled),
                        Err(e) => {
                            warn!("Semantic router model {candidate} failed ({e}); trying fallback");
                            last_err = Some(e);
                        }
                    }
                }
                match result {
                    Some(pair) => pair,
                    None => {
                        return Err(last_err.unwrap_or_else(|| {
                            AppError::Ai("Semantic router failed on all Qwen candidate models".into())
                        }))
                    }
                }
            }
            AiMode::DeepSeek if !deepseek_key.trim().is_empty() => {
                let ds_model = resolve_deepseek_api_model(&config.deepseek_model);
                let s = classify_semantic_via_openai_compat(
                    &self.client,
                    &config.deepseek_base_url,
                    &deepseek_key,
                    &ds_model,
                    &sys_prompt,
                    &usr_prompt,
                    cancel,
                )
                .await?;
                (ds_model, s)
            }
            AiMode::AsrCascade if !llm_key.trim().is_empty() || local_llm => {
                let s = classify_semantic_via_openai_compat(
                    &self.client,
                    &config.llm_base_url,
                    &llm_key,
                    &config.llm_model,
                    &sys_prompt,
                    &usr_prompt,
                    cancel,
                )
                .await?;
                (config.llm_model.clone(), s)
            }
            _ => {
                // Cross-provider fallback for NativeAudio or unconfigured primary slot
                if !qwen_key.trim().is_empty() {
                    let s = classify_semantic_via_openai_compat(
                        &self.client,
                        &config.qwen_base_url,
                        &qwen_key,
                        "qwen-plus",
                        &sys_prompt,
                        &usr_prompt,
                        cancel,
                    )
                    .await?;
                    ("qwen-plus".to_string(), s)
                } else if !deepseek_key.trim().is_empty() {
                    let ds_model = resolve_deepseek_api_model(&config.deepseek_model);
                    let s = classify_semantic_via_openai_compat(
                        &self.client,
                        &config.deepseek_base_url,
                        &deepseek_key,
                        &ds_model,
                        &sys_prompt,
                        &usr_prompt,
                        cancel,
                    )
                    .await?;
                    (ds_model, s)
                } else if !llm_key.trim().is_empty() || local_llm {
                    let s = classify_semantic_via_openai_compat(
                        &self.client,
                        &config.llm_base_url,
                        &llm_key,
                        &config.llm_model,
                        &sys_prompt,
                        &usr_prompt,
                        cancel,
                    )
                    .await?;
                    (config.llm_model.clone(), s)
                } else {
                    return Ok(None);
                }
            }
        };

        info!(
            "Semantic router ({used_model}) raw decision for '{}': {}",
            transcript, raw
        );
        qa_store.log_router_event(&format!(
            "classifier model={used_model} question='{transcript}' raw={}",
            raw.replace('\n', " ")
        ));
        Ok(qa_store.parse_classifier_response(&raw, SEMANTIC_ROUTER_MIN_CONFIDENCE))
    }

    async fn precheck_transcribe_for_quick_qa(
        &self,
        config: &AppConfig,
        qa_cfg: &QuickQaConfig,
        audio: &crate::audio::encoder::EncodedAudio,
        cancel: &CancellationToken,
    ) -> AppResult<Option<String>> {
        match config.ai_mode {
            AiMode::DeepSeek => {
                let api_key = SecretStore::get(SecretSlot::DeepSeekApiKey).unwrap_or_default();
                let t = transcribe_deepseek_asr(
                    &self.client,
                    &config.deepseek_base_url,
                    &api_key,
                    audio,
                    cancel,
                )
                .await?;
                Ok(Some(t))
            }
            AiMode::AsrCascade => {
                let asr_key = SecretStore::get(SecretSlot::AsrApiKey).unwrap_or_default();
                let t = transcribe_openai_asr(
                    &self.client,
                    &config.asr_base_url,
                    &config.asr_model,
                    &config.asr_language,
                    &asr_key,
                    audio,
                    cancel,
                )
                .await?;
                Ok(Some(t))
            }
            AiMode::Qwen | AiMode::NativeAudio => {
                let mode = qa_cfg.asr_precheck_mode.trim().to_ascii_lowercase();
                if mode == "off" {
                    return Ok(None);
                }
                let qwen_key = SecretStore::get(SecretSlot::QwenApiKey).unwrap_or_default();
                let deepseek_key = SecretStore::get(SecretSlot::DeepSeekApiKey).unwrap_or_default();
                let asr_key = SecretStore::get(SecretSlot::AsrApiKey).unwrap_or_default();
                let local_asr = config.asr_base_url.contains("127.0.0.1")
                    || config.asr_base_url.contains("localhost");

                let chosen = if mode == "qwen_asr" || mode == "deepseek" || mode == "custom_asr" {
                    mode.as_str()
                } else {
                    // "auto": pick fastest available configured lightweight ASR
                    if config.ai_mode == AiMode::Qwen && !qwen_key.trim().is_empty() {
                        "qwen_asr"
                    } else if !deepseek_key.trim().is_empty() {
                        "deepseek"
                    } else if !qwen_key.trim().is_empty() {
                        "qwen_asr"
                    } else if !asr_key.trim().is_empty() || local_asr {
                        "custom_asr"
                    } else {
                        return Ok(None);
                    }
                };

                match chosen {
                    "qwen_asr" => {
                        let asr_ctx = self
                            .quick_qa_store
                            .as_ref()
                            .and_then(|s| s.build_asr_context_hints());
                        let t = transcribe_qwen_asr_with_context(
                            &self.client,
                            &config.qwen_base_url,
                            &qwen_key,
                            audio,
                            asr_ctx.as_deref(),
                            cancel,
                        )
                        .await?;
                        Ok(Some(t))
                    }
                    "deepseek" => {
                        let t = transcribe_deepseek_asr(
                            &self.client,
                            &config.deepseek_base_url,
                            &deepseek_key,
                            audio,
                            cancel,
                        )
                        .await?;
                        Ok(Some(t))
                    }
                    "custom_asr" => {
                        let t = transcribe_openai_asr(
                            &self.client,
                            &config.asr_base_url,
                            &config.asr_model,
                            &config.asr_language,
                            &asr_key,
                            audio,
                            cancel,
                        )
                        .await?;
                        Ok(Some(t))
                    }
                    _ => Ok(None),
                }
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
