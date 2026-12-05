use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

use crate::audio::device::resolve_capture_device;
use crate::audio::meter::{AtomicLevelMeter, LevelMeterSnapshot};
use crate::audio::resampler::MonoResampler;
use crate::audio::ring_buffer::{create_audio_ring_buffer, AudioRingConsumer, RingBufferMetrics, RingBufferStats};
use crate::audio::summary::{compute_peaks_interleaved, WaveformPeak};
use crate::audio::vad::{
    VadConfig, VadEvent, VadPhase, VadStateMachine, VAD_FRAME_MS, VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
};
use crate::config::{AppConfig, AudioSourceType, TriggerMode};
use crate::error::{AppError, AppResult};
use crate::storage::block_store::{BlockStore, SAMPLE_BLOCK_FLOATS};
use crate::storage::repo::{NewRecording, Repository};

/// Maximum 16 kHz mono samples kept directly in RAM for instant AI handoff (10 minutes @ 16kHz = ~38 MB).
/// Recordings longer than this seamlessly fall back to reading persisted SQLite SampleBlocks.
const MAX_IN_MEM_16K_SAMPLES: usize = 16_000 * 60 * 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EnginePhase {
    Idle,
    Listening,
    Recording,
    TrailingSilence,
    Finalizing,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatusSnapshot {
    pub phase: EnginePhase,
    pub active_session_id: Option<String>,
    pub active_recording_id: Option<String>,
    pub device_name: Option<String>,
    pub source_type: AudioSourceType,
    pub trigger_mode: TriggerMode,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_ms: u64,
    pub vad_probability: f32,
    pub silence_elapsed_ms: u32,
    pub silence_timeout_ms: u32,
    pub echo_suppressed: bool,
    pub ring_metrics: RingBufferMetrics,
}

impl Default for EngineStatusSnapshot {
    fn default() -> Self {
        Self {
            phase: EnginePhase::Idle,
            active_session_id: None,
            active_recording_id: None,
            device_name: None,
            source_type: AudioSourceType::Mic,
            trigger_mode: TriggerMode::Vad,
            sample_rate: 48_000,
            channels: 1,
            duration_ms: 0,
            vad_probability: 0.0,
            silence_elapsed_ms: 0,
            silence_timeout_ms: 3000,
            echo_suppressed: false,
            ring_metrics: RingBufferMetrics {
                capacity_samples: 0,
                overrun_count: 0,
                samples_written: 0,
                samples_read: 0,
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompletedRecording {
    pub session_id: String,
    pub recording_id: String,
    pub samples_16k_mono: Vec<f32>,
    pub sample_rate_orig: u32,
    pub channels_orig: u16,
    pub duration_ms: u64,
    pub trigger_mode: TriggerMode,
    pub trim_trailing_samples: usize,
    pub overflowed_in_mem: bool,
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    StatusChanged(EngineStatusSnapshot),
    WaveformDelta {
        recording_id: String,
        peaks: Vec<WaveformPeak>,
        duration_ms: u64,
        overrun_count: u64,
    },
    VadTelemetry {
        probability: f32,
        phase: VadPhase,
        silence_elapsed_ms: u32,
        silence_timeout_ms: u32,
    },
    SpeechDetectedBargeIn {
        session_id: String,
    },
    RecordingCompleted(CompletedRecording),
    RecordingDiscarded {
        reason: String,
    },
    Error(String),
}

enum ControlCmd {
    Start {
        session_id: String,
        config: AppConfig,
        reply: mpsc::Sender<AppResult<EngineStatusSnapshot>>,
    },
    Stop {
        abort: bool,
        reply: mpsc::Sender<AppResult<()>>,
    },
    /// Sent by AudioThread when single-shot VAD (3s silence) or max_recording_sec finishes cleanly.
    AutoFinished {
        capture_id: u64,
    },
}

struct ActiveCapture {
    capture_id: u64,
    _stream: Stream,
    stop_flag: Arc<AtomicBool>,
    abort_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    stats: Arc<RingBufferStats>,
}

/// Thread-safe Audacity-inspired `AudioIO` controller.
/// Owns the real-time CPAL stream on a dedicated OS thread and coordinates lock-free buffering,
/// DSP resampling, VAD state transitions, and SQLite SampleBlock persistence.
#[derive(Clone)]
pub struct AudioEngine {
    cmd_tx: mpsc::Sender<ControlCmd>,
    meter: Arc<AtomicLevelMeter>,
    status: Arc<RwLock<EngineStatusSnapshot>>,
    echo_suppressed: Arc<AtomicBool>,
    force_cut_flag: Arc<AtomicBool>,
}

impl AudioEngine {
    pub fn spawn(
        repo: Repository,
        block_store: BlockStore,
        event_tx: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<ControlCmd>();
        let meter = Arc::new(AtomicLevelMeter::new());
        let status = Arc::new(RwLock::new(EngineStatusSnapshot::default()));
        let echo_suppressed = Arc::new(AtomicBool::new(false));
        let force_cut_flag = Arc::new(AtomicBool::new(false));

        let meter_c = Arc::clone(&meter);
        let status_c = Arc::clone(&status);
        let echo_c = Arc::clone(&echo_suppressed);
        let cut_c = Arc::clone(&force_cut_flag);
        let cmd_tx_ctrl = cmd_tx.clone();

        thread::Builder::new()
            .name("audiopilot-io-ctrl".into())
            .spawn(move || {
                controller_loop(
                    cmd_tx_ctrl,
                    cmd_rx,
                    repo,
                    block_store,
                    meter_c,
                    status_c,
                    echo_c,
                    cut_c,
                    event_tx,
                );
            })
            .expect("Failed to spawn audiopilot-io-ctrl thread");

        Self {
            cmd_tx,
            meter,
            status,
            echo_suppressed,
            force_cut_flag,
        }
    }

    pub fn echo_gate_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.echo_suppressed)
    }

    pub fn set_echo_suppressed(&self, suppressed: bool) {
        self.echo_suppressed.store(suppressed, Ordering::Release);
        if let Ok(mut st) = self.status.write() {
            st.echo_suppressed = suppressed;
        }
    }

    pub fn meter_snapshot(&self) -> LevelMeterSnapshot {
        self.meter.snapshot()
    }

    pub fn status_snapshot(&self) -> EngineStatusSnapshot {
        self.status
            .read()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub fn start(&self, session_id: String, config: AppConfig) -> AppResult<EngineStatusSnapshot> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(ControlCmd::Start {
                session_id,
                config,
                reply: tx,
            })
            .map_err(|_| AppError::Audio("Audio controller thread stopped".into()))?;
        rx.recv()
            .map_err(|_| AppError::Audio("Audio controller failed to reply".into()))?
    }

    pub fn stop(&self) -> AppResult<()> {
        self.stop_internal(false)
    }

    pub fn abort(&self) -> AppResult<()> {
        self.stop_internal(true)
    }

    /// Manually cuts the currently recorded utterance right away and dispatches it to the AI,
    /// while keeping the capture stream open in continuous VAD / play-while-recording mode.
    /// Returns `true` if an active speech utterance was queued for immediate cut.
    pub fn force_cut_utterance(&self) -> bool {
        let phase = self.status_snapshot().phase;
        if matches!(phase, EnginePhase::Recording | EnginePhase::TrailingSilence) {
            self.force_cut_flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    fn stop_internal(&self, abort: bool) -> AppResult<()> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(ControlCmd::Stop { abort, reply: tx })
            .map_err(|_| AppError::Audio("Audio controller thread stopped".into()))?;
        rx.recv()
            .map_err(|_| AppError::Audio("Audio controller failed to reply".into()))?
    }
}

#[allow(clippy::too_many_arguments)]
fn controller_loop(
    cmd_tx: mpsc::Sender<ControlCmd>,
    cmd_rx: mpsc::Receiver<ControlCmd>,
    repo: Repository,
    block_store: BlockStore,
    meter: Arc<AtomicLevelMeter>,
    status: Arc<RwLock<EngineStatusSnapshot>>,
    echo_suppressed: Arc<AtomicBool>,
    force_cut_flag: Arc<AtomicBool>,
    event_tx: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    let mut active: Option<ActiveCapture> = None;
    let mut next_capture_id: u64 = 1;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            ControlCmd::Start {
                session_id,
                config,
                reply,
            } => {
                // Stop any existing stream cleanly first
                if let Some(prev) = active.take() {
                    teardown_capture(prev, true, &meter, &status, &event_tx);
                }
                force_cut_flag.store(false, Ordering::Release);

                let capture_id = next_capture_id;
                next_capture_id += 1;

                match start_capture(
                    capture_id,
                    cmd_tx.clone(),
                    session_id,
                    config,
                    repo.clone(),
                    block_store.clone(),
                    Arc::clone(&meter),
                    Arc::clone(&status),
                    Arc::clone(&echo_suppressed),
                    Arc::clone(&force_cut_flag),
                    event_tx.clone(),
                ) {
                    Ok((capture, snap)) => {
                        active = Some(capture);
                        let _ = reply.send(Ok(snap));
                    }
                    Err(e) => {
                        error!("Failed to start audio capture: {e}");
                        let _ = event_tx.send(EngineEvent::Error(e.to_string()));
                        let _ = reply.send(Err(e));
                    }
                }
            }
            ControlCmd::Stop { abort, reply } => {
                if let Some(prev) = active.take() {
                    teardown_capture(prev, abort, &meter, &status, &event_tx);
                }
                let _ = reply.send(Ok(()));
            }
            ControlCmd::AutoFinished { capture_id } => {
                if active.as_ref().map(|a| a.capture_id) == Some(capture_id) {
                    if let Some(prev) = active.take() {
                        teardown_capture(prev, false, &meter, &status, &event_tx);
                    }
                }
            }
        }
    }

    if let Some(prev) = active.take() {
        teardown_capture(prev, true, &meter, &status, &event_tx);
    }
}

fn teardown_capture(
    mut cap: ActiveCapture,
    abort: bool,
    meter: &Arc<AtomicLevelMeter>,
    status: &Arc<RwLock<EngineStatusSnapshot>>,
    event_tx: &tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    if abort {
        cap.abort_flag.store(true, Ordering::Release);
    }
    // 1. Stop CPAL stream first so no new real-time callbacks arrive
    drop(cap._stream);
    // 2. Signal AudioThread to drain remaining RingBuffer frames & finalize SQLite blocks
    cap.stop_flag.store(true, Ordering::Release);
    if let Some(handle) = cap.worker.take() {
        let _ = handle.join();
    }
    meter.reset();

    let snap = {
        let mut st = status.write().unwrap();
        st.phase = EnginePhase::Idle;
        st.active_recording_id = None;
        st.duration_ms = 0;
        st.vad_probability = 0.0;
        st.silence_elapsed_ms = 0;
        st.ring_metrics = cap.stats.snapshot();
        st.clone()
    };
    let _ = event_tx.send(EngineEvent::StatusChanged(snap));
}

#[allow(clippy::too_many_arguments)]
fn start_capture(
    capture_id: u64,
    ctrl_tx: mpsc::Sender<ControlCmd>,
    session_id: String,
    config: AppConfig,
    repo: Repository,
    block_store: BlockStore,
    meter: Arc<AtomicLevelMeter>,
    status: Arc<RwLock<EngineStatusSnapshot>>,
    echo_suppressed: Arc<AtomicBool>,
    force_cut_flag: Arc<AtomicBool>,
    event_tx: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) -> AppResult<(ActiveCapture, EngineStatusSnapshot)> {
    let resolved = resolve_capture_device(config.input_device_name.as_deref(), config.source_type)?;
    let sample_rate = resolved.config.sample_rate.0;
    let channels = resolved.config.channels;
    let device_name = resolved.device_name.clone();

    // 4-second lock-free SPSC ring buffer absorbing disk/system jitter
    let (mut producer, consumer, stats) = create_audio_ring_buffer(sample_rate, channels, 4);

    let err_tx = event_tx.clone();
    let err_fn = move |err: cpal::StreamError| {
        error!("CPAL stream error: {err}");
        let _ = err_tx.send(EngineEvent::Error(format!("Audio stream error: {err}")));
    };

    let meter_rt = Arc::clone(&meter);
    let stream = match resolved.sample_format {
        SampleFormat::F32 => resolved
            .device
            .build_input_stream(
                &resolved.config,
                move |data: &[f32], _| {
                    // REAL-TIME AUDIO CALLBACK: zero allocation, zero mutex, zero I/O
                    meter_rt.update_f32(data);
                    producer.push_slice(data);
                },
                err_fn,
                None,
            )
            .map_err(|e| AppError::Audio(format!("Failed to build f32 stream: {e}")))?,
        SampleFormat::I16 => resolved
            .device
            .build_input_stream(
                &resolved.config,
                move |data: &[i16], _| {
                    meter_rt.update_i16(data);
                    producer.push_i16_slice(data);
                },
                err_fn,
                None,
            )
            .map_err(|e| AppError::Audio(format!("Failed to build i16 stream: {e}")))?,
        SampleFormat::U16 => resolved
            .device
            .build_input_stream(
                &resolved.config,
                move |data: &[u16], _| {
                    producer.push_u16_slice(data);
                },
                err_fn,
                None,
            )
            .map_err(|e| AppError::Audio(format!("Failed to build u16 stream: {e}")))?,
        other => {
            return Err(AppError::Audio(format!(
                "Unsupported hardware sample format: {other:?}"
            )))
        }
    };

    // For manual mode, create the recording row immediately; for VAD mode, create on speech onset
    let initial_recording = if config.trigger_mode == TriggerMode::Manual {
        let rec = repo.create_recording(&NewRecording {
            session_id: session_id.clone(),
            device_name: device_name.clone(),
            source_type: source_type_str(config.source_type).into(),
            sample_rate,
            channels,
            trigger_mode: "manual".into(),
        })?;
        Some(rec.id)
    } else {
        None
    };

    stream
        .play()
        .map_err(|e| AppError::Audio(format!("Failed to start CPAL stream: {e}")))?;

    info!(
        "Started audio capture: device='{}', source={:?}, rate={}Hz, ch={}, mode={:?}",
        device_name, config.source_type, sample_rate, channels, config.trigger_mode
    );

    let initial_phase = match config.trigger_mode {
        TriggerMode::Manual => EnginePhase::Recording,
        TriggerMode::Vad => EnginePhase::Listening,
    };

    let snap = {
        let mut st = status.write().unwrap();
        st.phase = initial_phase;
        st.active_session_id = Some(session_id.clone());
        st.active_recording_id = initial_recording.clone();
        st.device_name = Some(device_name.clone());
        st.source_type = config.source_type;
        st.trigger_mode = config.trigger_mode;
        st.sample_rate = sample_rate;
        st.channels = channels;
        st.duration_ms = 0;
        st.vad_probability = 0.0;
        st.silence_elapsed_ms = 0;
        st.silence_timeout_ms = config.vad_silence_timeout_ms;
        st.echo_suppressed = echo_suppressed.load(Ordering::Acquire);
        st.ring_metrics = stats.snapshot();
        st.clone()
    };
    let _ = event_tx.send(EngineEvent::StatusChanged(snap.clone()));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let abort_flag = Arc::new(AtomicBool::new(false));

    let worker_stop = Arc::clone(&stop_flag);
    let worker_abort = Arc::clone(&abort_flag);
    let worker_stats = Arc::clone(&stats);
    let worker_meter = Arc::clone(&meter);

    let worker = thread::Builder::new()
        .name("audiopilot-audio-thread".into())
        .spawn(move || {
            audio_consumer_loop(
                capture_id,
                ctrl_tx,
                session_id,
                device_name,
                sample_rate,
                channels,
                config,
                initial_recording,
                consumer,
                worker_stats,
                worker_meter,
                repo,
                block_store,
                status,
                echo_suppressed,
                force_cut_flag,
                worker_stop,
                worker_abort,
                event_tx,
            );
        })
        .map_err(|e| AppError::Audio(format!("Failed to spawn audio thread: {e}")))?;

    Ok((
        ActiveCapture {
            capture_id,
            _stream: stream,
            stop_flag,
            abort_flag,
            worker: Some(worker),
            stats,
        },
        snap,
    ))
}

#[allow(clippy::too_many_arguments)]
fn audio_consumer_loop(
    capture_id: u64,
    ctrl_tx: mpsc::Sender<ControlCmd>,
    session_id: String,
    device_name: String,
    sample_rate: u32,
    channels: u16,
    config: AppConfig,
    initial_recording_id: Option<String>,
    mut consumer: AudioRingConsumer,
    stats: Arc<RingBufferStats>,
    meter: Arc<AtomicLevelMeter>,
    repo: Repository,
    block_store: BlockStore,
    status: Arc<RwLock<EngineStatusSnapshot>>,
    echo_suppressed: Arc<AtomicBool>,
    force_cut_flag: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    abort_flag: Arc<AtomicBool>,
    event_tx: tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    let mut resampler = match MonoResampler::new(sample_rate, VAD_SAMPLE_RATE, channels) {
        Ok(r) => r,
        Err(e) => {
            let _ = event_tx.send(EngineEvent::Error(e.to_string()));
            return;
        }
    };

    let vad_cfg = VadConfig {
        engine: config.vad_engine,
        threshold: config.vad_threshold,
        pre_roll_ms: config.vad_pre_roll_ms,
        min_speech_ms: config.vad_min_speech_ms,
        silence_timeout_ms: config.vad_silence_timeout_ms,
        max_utterance_ms: config.max_recording_sec.saturating_mul(1000).max(5_000),
    };
    let mut vad = VadStateMachine::new(vad_cfg, echo_suppressed);

    let mut active_recording_id: Option<String> = initial_recording_id;
    let mut is_capturing = config.trigger_mode == TriggerMode::Manual;
    let mut block_seq: i64 = 0;
    let mut block_buf: Vec<f32> = Vec::with_capacity(SAMPLE_BLOCK_FLOATS + 8192);
    let mut total_recorded_frames: u64 = 0;
    let mut samples_16k_buf: Vec<f32> = Vec::with_capacity(16_000 * 30);
    let mut overflowed_in_mem = false;

    // Raw-rate pre-roll ring for VAD mode so persisted SQLite SampleBlocks keep pre-roll audio too
    let raw_pre_roll_cap = ((config.vad_pre_roll_ms as usize)
        * (sample_rate as usize)
        * (channels.max(1) as usize))
        / 1000;
    let mut raw_pre_roll: VecDeque<f32> = VecDeque::with_capacity(raw_pre_roll_cap + 4096);

    let mut drained_chunk: Vec<f32> = Vec::with_capacity(8192);
    let mut resampled_chunk: Vec<f32> = Vec::with_capacity(4096);
    let mut last_ui_emit = Instant::now();
    let mut last_audio_at = Instant::now();
    let mut synthetic_silence_ms: u64 = 0;
    let max_frames = (config.max_recording_sec as u64) * (sample_rate as u64);

    loop {
        if force_cut_flag.swap(false, Ordering::AcqRel) {
            if is_capturing {
                if let Some(rec_id) = active_recording_id.take() {
                    info!(
                        "Manual force-cut triggered for recording {} -> flushing immediately to AI",
                        rec_id
                    );
                    flush_and_complete_recording(
                        &session_id,
                        rec_id,
                        sample_rate,
                        channels,
                        config.trigger_mode,
                        0,
                        &mut block_buf,
                        &mut block_seq,
                        total_recorded_frames,
                        &mut samples_16k_buf,
                        overflowed_in_mem,
                        &repo,
                        &block_store,
                        &event_tx,
                    );
                }
                is_capturing = false;
                total_recorded_frames = 0;
                block_seq = 0;
                block_buf.clear();
                samples_16k_buf.clear();
                overflowed_in_mem = false;
                raw_pre_roll.clear();
                synthetic_silence_ms = 0;
                last_audio_at = Instant::now();
                vad.reset();

                if config.trigger_mode == TriggerMode::Vad && config.continuous_vad_after_reply {
                    update_engine_phase(
                        &status,
                        EnginePhase::Listening,
                        None,
                        &stats,
                        &event_tx,
                    );
                } else {
                    let _ = ctrl_tx.send(ControlCmd::AutoFinished { capture_id });
                    return;
                }
            }
        }

        drained_chunk.clear();
        let n = consumer.drain_into(&mut drained_chunk);
        let mut is_synthetic_silence = false;

        if n == 0 {
            if stop_flag.load(Ordering::Acquire) {
                break;
            }
            let idle_ms = last_audio_at.elapsed().as_millis() as u64;
            if idle_ms >= 80 {
                meter.reset();
            }

            // Windows WASAPI Loopback stops delivering CPAL callbacks ~1.0s after desktop
            // audio output goes idle. Feed real-time-paced synthetic 16ms silence frames to
            // VAD so trailing-silence auto-reply completes reliably instead of freezing at 1.0s.
            if config.trigger_mode == TriggerMode::Vad
                && is_capturing
                && idle_ms >= 64 + synthetic_silence_ms + (VAD_FRAME_MS as u64)
            {
                resampled_chunk.clear();
                resampled_chunk.resize(VAD_FRAME_SAMPLES, 0.0);
                synthetic_silence_ms += VAD_FRAME_MS as u64;
                is_synthetic_silence = true;
            } else {
                thread::sleep(Duration::from_millis(8));
                continue;
            }
        } else {
            last_audio_at = Instant::now();
            synthetic_silence_ms = 0;

            // Resample hardware audio -> 16 kHz mono for VAD & AI handoff
            resampled_chunk.clear();
            if let Err(e) = resampler.process_interleaved(&drained_chunk, &mut resampled_chunk) {
                warn!("Resampler error: {e}");
            }
        }

        match config.trigger_mode {
            TriggerMode::Manual => {
                // Persist blocks & emit live waveform peaks
                append_to_active_recording(
                    &active_recording_id,
                    &drained_chunk,
                    &resampled_chunk,
                    sample_rate,
                    channels,
                    &mut block_buf,
                    &mut block_seq,
                    &mut total_recorded_frames,
                    &mut samples_16k_buf,
                    &mut overflowed_in_mem,
                    &block_store,
                    &stats,
                    &status,
                    &event_tx,
                );

                // Auto-stop if maximum recording length reached
                if total_recorded_frames >= max_frames {
                    info!("Reached max_recording_sec ({}s); finalizing", config.max_recording_sec);
                    let _ = ctrl_tx.send(ControlCmd::AutoFinished { capture_id });
                    break;
                }
            }
            TriggerMode::Vad => {
                if !is_synthetic_silence {
                    if !is_capturing {
                        // Maintain raw-rate pre-roll buffer while listening
                        for &s in &drained_chunk {
                            if raw_pre_roll.len() >= raw_pre_roll_cap {
                                raw_pre_roll.pop_front();
                            }
                            raw_pre_roll.push_back(s);
                        }
                    } else {
                        append_to_active_recording(
                            &active_recording_id,
                            &drained_chunk,
                            &resampled_chunk,
                            sample_rate,
                            channels,
                            &mut block_buf,
                            &mut block_seq,
                            &mut total_recorded_frames,
                            &mut samples_16k_buf,
                            &mut overflowed_in_mem,
                            &block_store,
                            &stats,
                            &status,
                            &event_tx,
                        );
                    }
                }

                // Drive VAD state machine
                let vad_events = vad.push_samples_16k(&resampled_chunk);
                for ev in vad_events {
                    match ev {
                        VadEvent::SpeechStarted { pre_roll_16k } => {
                            info!("VAD SpeechStarted detected — creating recording & signalling barge-in");
                            let _ = event_tx.send(EngineEvent::SpeechDetectedBargeIn {
                                session_id: session_id.clone(),
                            });

                            match repo.create_recording(&NewRecording {
                                session_id: session_id.clone(),
                                device_name: device_name.clone(),
                                source_type: source_type_str(config.source_type).into(),
                                sample_rate,
                                channels,
                                trigger_mode: "vad".into(),
                            }) {
                                Ok(rec) => {
                                    is_capturing = true;
                                    active_recording_id = Some(rec.id.clone());
                                    block_seq = 0;
                                    block_buf.clear();
                                    total_recorded_frames = 0;
                                    samples_16k_buf.clear();
                                    overflowed_in_mem = false;

                                    // Prepend pre-roll lead-in so first syllable is preserved
                                    let raw_lead: Vec<f32> = raw_pre_roll.drain(..).collect();
                                    append_to_active_recording(
                                        &active_recording_id,
                                        &raw_lead,
                                        &pre_roll_16k,
                                        sample_rate,
                                        channels,
                                        &mut block_buf,
                                        &mut block_seq,
                                        &mut total_recorded_frames,
                                        &mut samples_16k_buf,
                                        &mut overflowed_in_mem,
                                        &block_store,
                                        &stats,
                                        &status,
                                        &event_tx,
                                    );

                                    update_engine_phase(
                                        &status,
                                        EnginePhase::Recording,
                                        Some(rec.id),
                                        &stats,
                                        &event_tx,
                                    );
                                }
                                Err(e) => {
                                    let _ = event_tx.send(EngineEvent::Error(format!(
                                        "Failed to create VAD recording: {e}"
                                    )));
                                }
                            }
                        }
                        VadEvent::TrailingSilenceProgress {
                            elapsed_ms,
                            timeout_ms,
                        } => {
                            let entered_silence = {
                                if let Ok(mut st) = status.write() {
                                    let prev = st.phase;
                                    st.phase = EnginePhase::TrailingSilence;
                                    st.silence_elapsed_ms = elapsed_ms;
                                    st.silence_timeout_ms = timeout_ms;
                                    prev != EnginePhase::TrailingSilence
                                } else {
                                    false
                                }
                            };
                            if entered_silence {
                                if let Ok(st) = status.read() {
                                    let _ = event_tx.send(EngineEvent::StatusChanged(st.clone()));
                                }
                            }
                            if last_ui_emit.elapsed() >= Duration::from_millis(60) {
                                last_ui_emit = Instant::now();
                                let _ = event_tx.send(EngineEvent::VadTelemetry {
                                    probability: 0.0,
                                    phase: VadPhase::TrailingSilence,
                                    silence_elapsed_ms: elapsed_ms,
                                    silence_timeout_ms: timeout_ms,
                                });
                            }
                        }
                        VadEvent::Probability { prob, phase } => {
                            let resumed_speaking = {
                                if let Ok(mut st) = status.write() {
                                    let prev = st.phase;
                                    st.vad_probability = prob;
                                    if phase == VadPhase::Speaking && is_capturing {
                                        st.phase = EnginePhase::Recording;
                                        st.silence_elapsed_ms = 0;
                                        prev != EnginePhase::Recording
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            };
                            if resumed_speaking {
                                if let Ok(st) = status.read() {
                                    let _ = event_tx.send(EngineEvent::StatusChanged(st.clone()));
                                }
                            }
                            if last_ui_emit.elapsed() >= Duration::from_millis(60) {
                                last_ui_emit = Instant::now();
                                let _ = event_tx.send(EngineEvent::VadTelemetry {
                                    probability: prob,
                                    phase,
                                    silence_elapsed_ms: status
                                        .read()
                                        .map(|s| s.silence_elapsed_ms)
                                        .unwrap_or(0),
                                    silence_timeout_ms: config.vad_silence_timeout_ms,
                                });
                            }
                        }
                        VadEvent::UtteranceComplete {
                            trim_trailing_samples,
                        } => {
                            let effective_trim = compute_effective_trim_samples(
                                trim_trailing_samples,
                                synthetic_silence_ms,
                            );
                            if let Some(rec_id) = active_recording_id.take() {
                                flush_and_complete_recording(
                                    &session_id,
                                    rec_id,
                                    sample_rate,
                                    channels,
                                    TriggerMode::Vad,
                                    effective_trim,
                                    &mut block_buf,
                                    &mut block_seq,
                                    total_recorded_frames,
                                    &mut samples_16k_buf,
                                    overflowed_in_mem,
                                    &repo,
                                    &block_store,
                                    &event_tx,
                                );
                            }
                            is_capturing = false;
                            total_recorded_frames = 0;
                            block_seq = 0;
                            overflowed_in_mem = false;
                            raw_pre_roll.clear();
                            synthetic_silence_ms = 0;
                            last_audio_at = Instant::now();

                            if config.continuous_vad_after_reply {
                                update_engine_phase(
                                    &status,
                                    EnginePhase::Listening,
                                    None,
                                    &stats,
                                    &event_tx,
                                );
                            } else {
                                // Single-shot VAD utterance done — notify controller to drop CPAL stream & reset to Idle
                                let _ = ctrl_tx.send(ControlCmd::AutoFinished { capture_id });
                                return;
                            }
                        }
                        VadEvent::DiscardedTooShort => {
                            if let Some(rec_id) = active_recording_id.take() {
                                let _ = repo.update_recording_status(&rec_id, "aborted");
                            }
                            is_capturing = false;
                            block_buf.clear();
                            samples_16k_buf.clear();
                            total_recorded_frames = 0;
                            block_seq = 0;
                            overflowed_in_mem = false;
                            synthetic_silence_ms = 0;
                            last_audio_at = Instant::now();
                            let _ = event_tx.send(EngineEvent::RecordingDiscarded {
                                reason: "声音时长过短（判定为瞬态噪音），已忽略".into(),
                            });
                            update_engine_phase(
                                &status,
                                EnginePhase::Listening,
                                None,
                                &stats,
                                &event_tx,
                            );
                        }
                    }
                }
            }
        }
    }

    // Drain any final tail remaining in RingBuffer & Resampler upon manual stop
    drained_chunk.clear();
    let tail = consumer.drain_into(&mut drained_chunk);
    resampled_chunk.clear();
    if tail > 0 {
        let _ = resampler.process_interleaved(&drained_chunk, &mut resampled_chunk);
    }
    let _ = resampler.flush(&mut resampled_chunk);

    if is_capturing {
        if let Some(rec_id) = active_recording_id.take() {
            if abort_flag.load(Ordering::Acquire) {
                let _ = repo.update_recording_status(&rec_id, "aborted");
                info!("Recording {} aborted by user", rec_id);
            } else {
                if !drained_chunk.is_empty() || !resampled_chunk.is_empty() {
                    append_to_active_recording(
                        &Some(rec_id.clone()),
                        &drained_chunk,
                        &resampled_chunk,
                        sample_rate,
                        channels,
                        &mut block_buf,
                        &mut block_seq,
                        &mut total_recorded_frames,
                        &mut samples_16k_buf,
                        &mut overflowed_in_mem,
                        &block_store,
                        &stats,
                        &status,
                        &event_tx,
                    );
                }

                flush_and_complete_recording(
                    &session_id,
                    rec_id,
                    sample_rate,
                    channels,
                    config.trigger_mode,
                    0,
                    &mut block_buf,
                    &mut block_seq,
                    total_recorded_frames,
                    &mut samples_16k_buf,
                    overflowed_in_mem,
                    &repo,
                    &block_store,
                    &event_tx,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_to_active_recording(
    recording_id: &Option<String>,
    raw_chunk: &[f32],
    resampled_16k: &[f32],
    sample_rate: u32,
    channels: u16,
    block_buf: &mut Vec<f32>,
    block_seq: &mut i64,
    total_recorded_frames: &mut u64,
    samples_16k_buf: &mut Vec<f32>,
    overflowed_in_mem: &mut bool,
    block_store: &BlockStore,
    stats: &Arc<RingBufferStats>,
    status: &Arc<RwLock<EngineStatusSnapshot>>,
    event_tx: &tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    let Some(rec_id) = recording_id.as_deref() else {
        return;
    };

    if !raw_chunk.is_empty() {
        let ch = channels.max(1) as usize;
        *total_recorded_frames += (raw_chunk.len() / ch) as u64;
        let duration_ms = (*total_recorded_frames * 1000) / (sample_rate.max(1) as u64);

        // Compute real-time waveform peaks for live 60fps Canvas drawing
        let live_peaks = compute_peaks_interleaved(raw_chunk, channels);
        if !live_peaks.is_empty() {
            let _ = event_tx.send(EngineEvent::WaveformDelta {
                recording_id: rec_id.to_string(),
                peaks: live_peaks,
                duration_ms,
                overrun_count: stats.overrun_count(),
            });
        }

        if let Ok(mut st) = status.write() {
            st.duration_ms = duration_ms;
            st.ring_metrics = stats.snapshot();
        }

        block_buf.extend_from_slice(raw_chunk);
        while block_buf.len() >= SAMPLE_BLOCK_FLOATS {
            let chunk: Vec<f32> = block_buf.drain(..SAMPLE_BLOCK_FLOATS).collect();
            if let Err(e) = block_store.append_block(rec_id, *block_seq, &chunk, channels, None) {
                error!("SQLite SampleBlock write failed: {e}");
                let _ = event_tx.send(EngineEvent::Error(format!("Block write failed: {e}")));
                break;
            }
            *block_seq += 1;
        }
    }

    if !resampled_16k.is_empty() && !*overflowed_in_mem {
        if samples_16k_buf.len() + resampled_16k.len() <= MAX_IN_MEM_16K_SAMPLES {
            samples_16k_buf.extend_from_slice(resampled_16k);
        } else {
            // Bounded memory guard for very long recordings
            samples_16k_buf.clear();
            samples_16k_buf.shrink_to_fit();
            *overflowed_in_mem = true;
            warn!("Recording exceeded 10min in-memory 16kHz cache; will stream from SQLite on finalize");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn flush_and_complete_recording(
    session_id: &str,
    recording_id: String,
    sample_rate: u32,
    channels: u16,
    trigger_mode: TriggerMode,
    trim_trailing_samples: usize,
    block_buf: &mut Vec<f32>,
    block_seq: &mut i64,
    total_recorded_frames: u64,
    samples_16k_buf: &mut Vec<f32>,
    overflowed_in_mem: bool,
    repo: &Repository,
    block_store: &BlockStore,
    event_tx: &tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    if !block_buf.is_empty() {
        if let Err(e) = block_store.append_block(&recording_id, *block_seq, block_buf, channels, None)
        {
            error!("Failed flushing final SampleBlock: {e}");
        }
        *block_seq += 1;
        block_buf.clear();
    }

    let duration_ms = (total_recorded_frames * 1000) / (sample_rate.max(1) as u64);
    if total_recorded_frames == 0 {
        let _ = repo.update_recording_status(&recording_id, "aborted");
        let _ = event_tx.send(EngineEvent::RecordingDiscarded {
            reason: "未采集到音频帧（如果是系统内录请确认正在播放声音）".into(),
        });
        return;
    }

    let _ = repo.update_recording_status(&recording_id, "completed");
    info!(
        "Recording {} completed ({} ms, {} blocks)",
        recording_id, duration_ms, *block_seq
    );

    let payload = CompletedRecording {
        session_id: session_id.to_string(),
        recording_id,
        samples_16k_mono: std::mem::take(samples_16k_buf),
        sample_rate_orig: sample_rate,
        channels_orig: channels,
        duration_ms,
        trigger_mode,
        trim_trailing_samples,
        overflowed_in_mem,
    };
    let _ = event_tx.send(EngineEvent::RecordingCompleted(payload));
}

fn update_engine_phase(
    status: &Arc<RwLock<EngineStatusSnapshot>>,
    phase: EnginePhase,
    recording_id: Option<String>,
    stats: &Arc<RingBufferStats>,
    event_tx: &tokio::sync::mpsc::UnboundedSender<EngineEvent>,
) {
    let snap = {
        let mut st = status.write().unwrap();
        st.phase = phase;
        st.active_recording_id = recording_id;
        if matches!(phase, EnginePhase::Listening | EnginePhase::Idle) {
            st.duration_ms = 0;
            st.silence_elapsed_ms = 0;
            st.vad_probability = 0.0;
        }
        st.ring_metrics = stats.snapshot();
        st.clone()
    };
    let _ = event_tx.send(EngineEvent::StatusChanged(snap));
}

/// Subtracts synthetic (unrecorded) WASAPI-idle silence from VAD's `trim_trailing_samples`
/// so real speech near the end of an utterance is never accidentally trimmed.
fn compute_effective_trim_samples(
    vad_trim_trailing_samples: usize,
    synthetic_silence_ms: u64,
) -> usize {
    let synthetic_samples = (synthetic_silence_ms as usize) * (VAD_SAMPLE_RATE as usize) / 1000;
    vad_trim_trailing_samples.saturating_sub(synthetic_samples)
}

fn source_type_str(s: AudioSourceType) -> &'static str {
    match s {
        AudioSourceType::Mic => "mic",
        AudioSourceType::Loopback => "loopback",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasapi_loopback_idle_synthetic_silence_trim_math() {
        // 1.5s silence timeout (1.3s VAD trim = 20,800 samples):
        // 1.0s real silence recorded + 0.5s synthetic silence after WASAPI loopback went idle (8,000 samples)
        // => should only trim 12,800 samples (0.8s) from recorded audio, preserving the ~0.2s natural tail.
        let vad_trim = 1300 * (VAD_SAMPLE_RATE as usize) / 1000;
        let effective = compute_effective_trim_samples(vad_trim, 500);
        assert_eq!(effective, 800 * (VAD_SAMPLE_RATE as usize) / 1000);

        // If all trailing silence was synthetic, never underflow or cut real speech
        assert_eq!(compute_effective_trim_samples(vad_trim, 2000), 0);
    }
}
