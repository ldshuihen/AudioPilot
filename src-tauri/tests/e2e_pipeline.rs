use std::f32::consts::PI;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

use audiopilot_lib::ai::pipeline::{AiPipeline, AiPipelineEvent};
use audiopilot_lib::ai::tts::TtsController;
use audiopilot_lib::audio::encoder::export_wav_file;
use audiopilot_lib::audio::engine::CompletedRecording;
use audiopilot_lib::audio::meter::AtomicLevelMeter;
use audiopilot_lib::audio::resampler::MonoResampler;
use audiopilot_lib::audio::ring_buffer::create_audio_ring_buffer;
use audiopilot_lib::audio::vad::{VadConfig, VadEvent, VadStateMachine, VAD_SAMPLE_RATE};
use audiopilot_lib::config::{AiMode, AppConfig, TriggerMode, VadEngineKind};
use audiopilot_lib::storage::block_store::BlockStore;
use audiopilot_lib::storage::db::Database;
use audiopilot_lib::storage::repo::{NewRecording, Repository};

fn synth_stereo_48k(ms: usize, amp: f32) -> Vec<f32> {
    let frames = 48_000 * ms / 1000;
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = (2.0 * PI * 320.0 * (i as f32) / 48_000.0).sin() * amp;
        out.push(s);
        out.push(s);
    }
    out
}

#[tokio::test]
async fn test_m1_to_m4_full_recording_to_ai_autoreply_and_retry_e2e() {
    // 1. M1: Lock-free SPSC RingBuffer + Atomic Level Meter + 48kHz Stereo -> 16kHz Mono Resampler
    let (mut prod, mut cons, stats) = create_audio_ring_buffer(48_000, 2, 4);
    let meter = AtomicLevelMeter::new();
    let mut resampler = MonoResampler::new(48_000, VAD_SAMPLE_RATE, 2).unwrap();

    // Synthesize: 400ms silence (pre-roll) + 600ms speech + 900ms trailing silence
    let mut raw_stream = Vec::new();
    raw_stream.extend(synth_stereo_48k(400, 0.0));
    raw_stream.extend(synth_stereo_48k(600, 0.4));
    raw_stream.extend(synth_stereo_48k(900, 0.0));

    // Push via RT producer in 512-sample chunks & consume via AudioThread consumer
    let mut consumed_raw = Vec::with_capacity(raw_stream.len());
    for chunk in raw_stream.chunks(512) {
        meter.update_f32(chunk);
        assert_eq!(prod.push_slice(chunk), chunk.len());
        cons.drain_into(&mut consumed_raw);
    }
    assert_eq!(stats.overrun_count(), 0);
    assert_eq!(consumed_raw.len(), raw_stream.len());

    // 2. M2: SQLite WAL SampleBlock persistence + Waveform Summary + WAV export
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&dir.path().join("test.db")).unwrap();
    let repo = Repository::new(db.clone());
    let block_store = BlockStore::new(db.clone());

    let session = repo
        .create_session("E2E 测试会话", "请简洁回复", "asr_cascade")
        .unwrap();
    let rec = repo
        .create_recording(&NewRecording {
            session_id: session.id.clone(),
            device_name: "Virtual WASAPI Mic".into(),
            source_type: "mic".into(),
            sample_rate: 48_000,
            channels: 2,
            trigger_mode: "vad".into(),
        })
        .unwrap();

    block_store
        .append_block(&rec.id, 0, &consumed_raw, 2, None)
        .unwrap();
    let wf = block_store.read_recording_waveform(&rec.id, 64).unwrap();
    assert_eq!(wf.len(), 64);

    let wav_path = dir.path().join("exported.wav");
    let pcm_back = block_store.read_recording_pcm(&rec.id).unwrap();
    export_wav_file(&wav_path, &pcm_back, 48_000, 2, false).unwrap();
    assert!(wav_path.exists());

    // 3. M3: VAD Auto-Stop State Machine (Pre-roll + Trailing Silence Timeout)
    let mut samples_16k = Vec::new();
    resampler
        .process_interleaved(&consumed_raw, &mut samples_16k)
        .unwrap();
    resampler.flush(&mut samples_16k).unwrap();

    let echo_flag = Arc::new(AtomicBool::new(false));
    let mut vad = VadStateMachine::new(
        VadConfig {
            engine: VadEngineKind::AdaptiveEnergy,
            threshold: 0.5,
            pre_roll_ms: 350,
            min_speech_ms: 200,
            silence_timeout_ms: 650,
            max_utterance_ms: 60_000,
        },
        Arc::clone(&echo_flag),
    );

    let mut speech_started = false;
    let mut trim_samples = None;
    for ev in vad.push_samples_16k(&samples_16k) {
        match ev {
            VadEvent::SpeechStarted { pre_roll_16k } => {
                speech_started = true;
                assert!(!pre_roll_16k.is_empty());
            }
            VadEvent::UtteranceComplete {
                trim_trailing_samples,
            } => {
                trim_samples = Some(trim_trailing_samples);
            }
            _ => {}
        }
    }
    assert!(speech_started, "VAD must detect speech onset");
    assert!(trim_samples.is_some(), "VAD must auto-complete on trailing silence");
    repo.update_recording_status(&rec.id, "completed").unwrap();

    // 4. M3 + M4: Mock local ASR + Ollama-compatible LLM SSE server -> Full AiPipeline + Retry
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        // Serve 3 rounds (round 1 default auto-replace, round 2 auto-replaces round 1, round 3 keep_history=true retains round 2)
        for round in 0..3 {
            // ASR request
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 65536];
            let _ = s1.read(&mut buf).await;
            let asr_body = format!(r#"{{"text":"第{}次语音指令：总结录音"}}"#, round + 1);
            let r1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                asr_body.len(),
                asr_body
            );
            s1.write_all(r1.as_bytes()).await.unwrap();

            // LLM SSE request
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"收到！\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"已完成自动回复。\"}}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10}}\n\n",
                "data: [DONE]\n\n"
            );
            let r2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            s2.write_all(r2.as_bytes()).await.unwrap();
        }
    });

    let mut cfg = AppConfig::default();
    cfg.ai_mode = AiMode::AsrCascade;
    cfg.asr_base_url = format!("http://{addr}");
    cfg.llm_base_url = format!("http://{addr}");
    cfg.tts_enabled = false;
    assert!(!cfg.keep_history_messages, "Default must keep only the current turn");

    let tts = TtsController::spawn(Arc::clone(&echo_flag));
    let pipeline = AiPipeline::new(repo.clone(), block_store.clone(), tts);

    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let completed = CompletedRecording {
        session_id: session.id.clone(),
        recording_id: rec.id.clone(),
        samples_16k_mono: samples_16k,
        sample_rate_orig: 48_000,
        channels_orig: 2,
        duration_ms: 1900,
        trigger_mode: TriggerMode::Vad,
        trim_trailing_samples: trim_samples.unwrap(),
        overflowed_in_mem: false,
    };

    // Round 1 (default keep_history_messages = false)
    pipeline
        .process_recording(completed, cfg.clone(), ui_tx.clone())
        .await
        .unwrap();
    assert_eq!(repo.list_messages(&session.id).unwrap().len(), 2);

    // Round 2 (default keep_history_messages = false): auto-deletes round 1, only round 2 remains!
    pipeline
        .retry_recording(&rec.id, cfg.clone(), ui_tx.clone())
        .await
        .unwrap();
    let after_replace = repo.list_messages(&session.id).unwrap();
    assert_eq!(after_replace.len(), 2, "Previous reply should be auto-deleted when next reply starts");
    assert_eq!(after_replace[0].content, "第2次语音指令：总结录音");

    // Round 3 (user enables keep_history_messages = true): preserves round 2 + adds round 3 (= 4 msgs)
    cfg.keep_history_messages = true;
    pipeline
        .retry_recording(&rec.id, cfg, ui_tx)
        .await
        .unwrap();

    drop(pipeline);
    let mut completed_replies = 0;
    let mut replace_flags = Vec::new();
    while let Ok(ev) = ui_rx.try_recv() {
        match ev {
            AiPipelineEvent::ProcessingStarted { replaced_previous, .. } => {
                replace_flags.push(replaced_previous);
            }
            AiPipelineEvent::ReplyCompleted { full_text, .. } => {
                assert_eq!(full_text, "收到！已完成自动回复。");
                completed_replies += 1;
            }
            _ => {}
        }
    }
    assert_eq!(completed_replies, 3);
    assert_eq!(replace_flags, vec![true, true, false]);

    // Verify all retained messages persisted cleanly in SQLite
    let saved_msgs = repo.list_messages(&session.id).unwrap();
    assert_eq!(saved_msgs.len(), 4);
    assert_eq!(saved_msgs[0].content, "第2次语音指令：总结录音");
    assert_eq!(saved_msgs[2].content, "第3次语音指令：总结录音");
    assert_eq!(saved_msgs[3].status, "done");
}

#[tokio::test]
async fn test_m4_barge_in_cancels_slow_sse_stream_immediately() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let _ = sock.read(&mut buf).await;
        // Send headers + first chunk, then stall for 10s so Barge-in can interrupt mid-stream
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let _ = sock.write_all(header.as_bytes()).await;
        let first = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"开始...\"}]}}]}\n\n";
        let chunk = format!("{:x}\r\n{}\r\n", first.len(), first);
        let _ = sock.write_all(chunk.as_bytes()).await;
        let _ = sock.flush().await;
        tokio::time::sleep(std::time::Duration::from_secs(10)).await;
    });

    let db = Database::open_in_memory().unwrap();
    let repo = Repository::new(db.clone());
    let block_store = BlockStore::new(db.clone());
    let session = repo.create_session("BargeIn", "", "native_audio").unwrap();
    let rec = repo
        .create_recording(&NewRecording {
            session_id: session.id.clone(),
            device_name: "Mic".into(),
            source_type: "mic".into(),
            sample_rate: 16_000,
            channels: 1,
            trigger_mode: "manual".into(),
        })
        .unwrap();

    // Provide dummy API key via env fallback for test
    std::env::set_var("GEMINI_API_KEY", "test-barge-in-key");

    let mut cfg = AppConfig::default();
    cfg.ai_mode = AiMode::NativeAudio;
    cfg.native_base_url = format!("http://{addr}");
    cfg.tts_enabled = false;

    let echo = Arc::new(AtomicBool::new(false));
    let tts = TtsController::spawn(echo);
    let pipeline = AiPipeline::new(repo.clone(), block_store, tts);
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();

    let completed = CompletedRecording {
        session_id: session.id.clone(),
        recording_id: rec.id.clone(),
        samples_16k_mono: vec![0.1f32; 8000],
        sample_rate_orig: 16_000,
        channels_orig: 1,
        duration_ms: 500,
        trigger_mode: TriggerMode::Manual,
        trim_trailing_samples: 0,
        overflowed_in_mem: false,
    };

    let p_clone = pipeline.clone();
    let task = tokio::spawn(async move { p_clone.process_recording(completed, cfg, ui_tx).await });

    // Wait for first token, then immediately trigger Barge-in cancellation
    let mut got_token = false;
    while let Some(ev) = ui_rx.recv().await {
        match ev {
            AiPipelineEvent::TokenDelta { .. } => {
                got_token = true;
                let t0 = std::time::Instant::now();
                pipeline.cancel_active();
                assert!(t0.elapsed().as_millis() < 100);
            }
            AiPipelineEvent::ReplyCancelled { .. } => break,
            _ => {}
        }
    }
    assert!(got_token, "Should have received initial token before barge-in");
    task.await.unwrap().unwrap();

    let msgs = repo.list_messages(&session.id).unwrap();
    assert_eq!(msgs.last().unwrap().status, "cancelled");
}

#[tokio::test]
async fn test_updated_system_prompt_and_active_skills_reach_model() {
    use audiopilot_lib::ai::skills::SkillStore;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&dir.path().join("skills_test.db")).unwrap();
    let repo = Repository::new(db.clone());
    let block_store = BlockStore::new(db.clone());
    let skill_store = SkillStore::new(dir.path().join("skills")).unwrap();

    // Create an old session with a STALE system_prompt (reproducing the reported bug!)
    let session = repo
        .create_session("默认对话", "OLD_STALE_SESSION_PROMPT", "qwen")
        .unwrap();
    let rec = repo
        .create_recording(&NewRecording {
            session_id: session.id.clone(),
            device_name: "Mic".into(),
            source_type: "mic".into(),
            sample_rate: 16_000,
            channels: 1,
            trigger_mode: "vad".into(),
        })
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let (captured_tx, captured_rx) = tokio::sync::oneshot::channel::<String>();
    tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 65536];
        let n = sock.read(&mut buf).await.unwrap();
        let raw_req = String::from_utf8_lossy(&buf[..n]).to_string();
        let _ = captured_tx.send(raw_req);

        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\ndata: [DONE]\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse.len(),
            sse
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
    });

    std::env::set_var("DASHSCOPE_API_KEY", "sk-ws-test-skills");

    let mut cfg = AppConfig::default();
    cfg.ai_mode = AiMode::Qwen;
    cfg.qwen_base_url = format!("http://{addr}");
    cfg.system_prompt = "NEW_GLOBAL_PROMPT_MUST_WIN".into();
    cfg.active_skill_ids = vec!["bilingual-translator".into()];
    cfg.tts_enabled = false;

    let echo = Arc::new(AtomicBool::new(false));
    let tts = TtsController::spawn(echo);
    let pipeline = AiPipeline::with_skills(repo, block_store, Some(skill_store), tts);

    let (ui_tx, _ui_rx) = mpsc::unbounded_channel();
    let completed = CompletedRecording {
        session_id: session.id,
        recording_id: rec.id,
        samples_16k_mono: vec![0.1f32; 6400],
        sample_rate_orig: 16_000,
        channels_orig: 1,
        duration_ms: 400,
        trigger_mode: TriggerMode::Vad,
        trim_trailing_samples: 0,
        overflowed_in_mem: false,
    };

    pipeline.process_recording(completed, cfg, ui_tx).await.unwrap();

    let sent_payload = captured_rx.await.unwrap();
    assert!(
        sent_payload.contains("NEW_GLOBAL_PROMPT_MUST_WIN"),
        "Updated config.system_prompt must override stale session prompt"
    );
    assert!(
        !sent_payload.contains("OLD_STALE_SESSION_PROMPT"),
        "Stale session prompt must NOT override user's latest settings"
    );
    assert!(
        sent_payload.contains("中英同声翻译"),
        "Active Skill instructions must be injected into LLM system prompt"
    );
}
