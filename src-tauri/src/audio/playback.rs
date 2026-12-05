use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

use crate::error::{AppError, AppResult};

/// Live playback state broadcast to the frontend (~15 Hz while playing + on every state transition).
/// `position_ms` and `duration_ms` always refer to the ORIGINAL recording timeline so waveform seek stays 1:1.
#[derive(Debug, Clone, Serialize)]
pub struct PlaybackStateSnapshot {
    pub recording_id: Option<String>,
    pub label: Option<String>,
    pub playing: bool,
    pub paused: bool,
    pub position_ms: u64,
    pub duration_ms: u64,
    pub record_while_playing: bool,
    pub speed: f32,
    pub volume: f32,
}

impl Default for PlaybackStateSnapshot {
    fn default() -> Self {
        Self {
            recording_id: None,
            label: None,
            playing: false,
            paused: false,
            position_ms: 0,
            duration_ms: 0,
            record_while_playing: false,
            speed: 1.0,
            volume: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum PlaybackEvent {
    StateChanged(PlaybackStateSnapshot),
    Finished {
        recording_id: String,
        record_while_playing: bool,
    },
    Error(String),
}

enum PlaybackCmd {
    Start {
        recording_id: String,
        label: String,
        samples_f32: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        start_ms: u64,
        record_while_playing: bool,
        reply: mpsc::Sender<AppResult<PlaybackStateSnapshot>>,
    },
    Pause {
        reply: mpsc::Sender<PlaybackStateSnapshot>,
    },
    Resume {
        reply: mpsc::Sender<PlaybackStateSnapshot>,
    },
    Seek {
        position_ms: u64,
        reply: mpsc::Sender<PlaybackStateSnapshot>,
    },
    SetSpeed {
        speed: f32,
        reply: mpsc::Sender<AppResult<PlaybackStateSnapshot>>,
    },
    SetVolume {
        volume: f32,
        reply: mpsc::Sender<PlaybackStateSnapshot>,
    },
    Stop {
        reply: mpsc::Sender<PlaybackStateSnapshot>,
    },
}

struct ActivePlayback {
    _stream: cpal::Stream,
    recording_id: String,
    label: String,
    out_rate: u32,
    out_channels: usize,
    /// Original 1.0x interleaved PCM already resampled to device `(out_rate, out_channels)`
    base_pcm: Arc<Vec<f32>>,
    orig_duration_ms: u64,
    /// Stretched frame count currently being played by the CPAL stream
    stretched_frames: usize,
    speed: f32,
    record_while_playing: bool,
    cursor_frame: Arc<AtomicUsize>,
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
}

/// Lock-free CPAL audio output player for imported & saved SQLite recordings.
/// Supports Play / Pause / Resume / Seek / Stop, real-time Volume (0%–150%),
/// pitch-preserving WSOLA Speed (0.75x–2.0x), and simultaneous WASAPI Loopback capture.
#[derive(Clone)]
pub struct PlaybackController {
    cmd_tx: mpsc::Sender<PlaybackCmd>,
    state: Arc<RwLock<PlaybackStateSnapshot>>,
    record_while_playing_active: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU32>,
}

impl PlaybackController {
    pub fn spawn(event_tx: tokio::sync::mpsc::UnboundedSender<PlaybackEvent>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<PlaybackCmd>();
        let state = Arc::new(RwLock::new(PlaybackStateSnapshot::default()));
        let record_while_playing_active = Arc::new(AtomicBool::new(false));
        let volume_bits = Arc::new(AtomicU32::new(1.0_f32.to_bits()));

        let state_c = Arc::clone(&state);
        let rwp_c = Arc::clone(&record_while_playing_active);
        let vol_c = Arc::clone(&volume_bits);

        thread::Builder::new()
            .name("audiopilot-playback".into())
            .spawn(move || playback_loop(cmd_rx, state_c, rwp_c, vol_c, event_tx))
            .expect("Failed to spawn audiopilot-playback thread");

        Self {
            cmd_tx,
            state,
            record_while_playing_active,
            volume_bits,
        }
    }

    pub fn snapshot(&self) -> PlaybackStateSnapshot {
        self.state.read().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn is_recording_while_playing(&self) -> bool {
        self.record_while_playing_active.load(Ordering::Acquire)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &self,
        recording_id: String,
        label: String,
        samples_f32: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        start_ms: u64,
        record_while_playing: bool,
    ) -> AppResult<PlaybackStateSnapshot> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(PlaybackCmd::Start {
                recording_id,
                label,
                samples_f32,
                sample_rate,
                channels,
                start_ms,
                record_while_playing,
                reply: tx,
            })
            .map_err(|_| AppError::Audio("音频播放控制器已停止".into()))?;
        rx.recv()
            .map_err(|_| AppError::Audio("音频播放控制器未响应".into()))?
    }

    pub fn pause(&self) -> PlaybackStateSnapshot {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(PlaybackCmd::Pause { reply: tx }).is_ok() {
            if let Ok(snap) = rx.recv() {
                return snap;
            }
        }
        self.snapshot()
    }

    pub fn resume(&self) -> PlaybackStateSnapshot {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(PlaybackCmd::Resume { reply: tx }).is_ok() {
            if let Ok(snap) = rx.recv() {
                return snap;
            }
        }
        self.snapshot()
    }

    pub fn seek(&self, position_ms: u64) -> PlaybackStateSnapshot {
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(PlaybackCmd::Seek {
                position_ms,
                reply: tx,
            })
            .is_ok()
        {
            if let Ok(snap) = rx.recv() {
                return snap;
            }
        }
        self.snapshot()
    }

    pub fn set_speed(&self, speed: f32) -> AppResult<PlaybackStateSnapshot> {
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(PlaybackCmd::SetSpeed { speed, reply: tx })
            .map_err(|_| AppError::Audio("音频播放控制器已停止".into()))?;
        rx.recv()
            .map_err(|_| AppError::Audio("音频播放控制器未响应".into()))?
    }

    pub fn set_volume(&self, volume: f32) -> PlaybackStateSnapshot {
        let clamped = volume.clamp(0.0, 1.5);
        self.volume_bits.store(clamped.to_bits(), Ordering::Release);
        let (tx, rx) = mpsc::channel();
        if self
            .cmd_tx
            .send(PlaybackCmd::SetVolume {
                volume: clamped,
                reply: tx,
            })
            .is_ok()
        {
            if let Ok(snap) = rx.recv() {
                return snap;
            }
        }
        self.snapshot()
    }

    pub fn stop(&self) -> PlaybackStateSnapshot {
        let (tx, rx) = mpsc::channel();
        if self.cmd_tx.send(PlaybackCmd::Stop { reply: tx }).is_ok() {
            if let Ok(snap) = rx.recv() {
                return snap;
            }
        }
        self.snapshot()
    }
}

fn playback_loop(
    cmd_rx: mpsc::Receiver<PlaybackCmd>,
    state: Arc<RwLock<PlaybackStateSnapshot>>,
    rwp_flag: Arc<AtomicBool>,
    volume_bits: Arc<AtomicU32>,
    event_tx: tokio::sync::mpsc::UnboundedSender<PlaybackEvent>,
) {
    let mut active: Option<ActivePlayback> = None;
    let mut desired_speed: f32 = 1.0;
    let mut last_tick_emit = Instant::now();

    loop {
        let timeout = if active.is_some() {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(250)
        };

        match cmd_rx.recv_timeout(timeout) {
            Ok(PlaybackCmd::Start {
                recording_id,
                label,
                samples_f32,
                sample_rate,
                channels,
                start_ms,
                record_while_playing,
                reply,
            }) => {
                if let Some(prev) = active.take() {
                    prev.stopped.store(true, Ordering::Release);
                    drop(prev);
                }

                match prepare_and_start_playback(
                    recording_id,
                    label,
                    &samples_f32,
                    sample_rate,
                    channels,
                    start_ms,
                    desired_speed,
                    record_while_playing,
                    Arc::clone(&volume_bits),
                ) {
                    Ok(pb) => {
                        rwp_flag.store(pb.record_while_playing, Ordering::Release);
                        let snap = snapshot_from_active(&pb, &volume_bits);
                        publish_state(&state, &event_tx, snap.clone());
                        active = Some(pb);
                        last_tick_emit = Instant::now();
                        let _ = reply.send(Ok(snap));
                    }
                    Err(e) => {
                        rwp_flag.store(false, Ordering::Release);
                        let _ = event_tx.send(PlaybackEvent::Error(e.to_string()));
                        let _ = reply.send(Err(e));
                    }
                }
            }
            Ok(PlaybackCmd::Pause { reply }) => {
                let snap = if let Some(pb) = active.as_ref() {
                    pb.paused.store(true, Ordering::Release);
                    let s = snapshot_from_active(pb, &volume_bits);
                    publish_state(&state, &event_tx, s.clone());
                    s
                } else {
                    state.read().map(|s| s.clone()).unwrap_or_default()
                };
                let _ = reply.send(snap);
            }
            Ok(PlaybackCmd::Resume { reply }) => {
                let snap = if let Some(pb) = active.as_ref() {
                    pb.paused.store(false, Ordering::Release);
                    let s = snapshot_from_active(pb, &volume_bits);
                    publish_state(&state, &event_tx, s.clone());
                    last_tick_emit = Instant::now();
                    s
                } else {
                    state.read().map(|s| s.clone()).unwrap_or_default()
                };
                let _ = reply.send(snap);
            }
            Ok(PlaybackCmd::Seek { position_ms, reply }) => {
                let snap = if let Some(pb) = active.as_ref() {
                    let target_frame =
                        orig_ms_to_stretched_frame(position_ms, pb.orig_duration_ms, pb.stretched_frames);
                    pb.cursor_frame.store(target_frame, Ordering::Release);
                    pb.finished.store(false, Ordering::Release);
                    let s = snapshot_from_active(pb, &volume_bits);
                    publish_state(&state, &event_tx, s.clone());
                    s
                } else {
                    state.read().map(|s| s.clone()).unwrap_or_default()
                };
                let _ = reply.send(snap);
            }
            Ok(PlaybackCmd::SetSpeed { speed, reply }) => {
                let clamped = clamp_speed(speed);
                desired_speed = clamped;

                if let Some(prev) = active.take() {
                    let cur_pos_ms = snapshot_from_active(&prev, &volume_bits).position_ms;
                    let was_paused = prev.paused.load(Ordering::Acquire);
                    let rec_id = prev.recording_id.clone();
                    let label = prev.label.clone();
                    let base_pcm = Arc::clone(&prev.base_pcm);
                    let out_rate = prev.out_rate;
                    let out_channels = prev.out_channels;
                    let orig_duration_ms = prev.orig_duration_ms;
                    let rwp = prev.record_while_playing;

                    prev.stopped.store(true, Ordering::Release);
                    drop(prev);

                    match build_stream_from_base(
                        rec_id,
                        label,
                        base_pcm,
                        out_rate,
                        out_channels,
                        orig_duration_ms,
                        cur_pos_ms,
                        clamped,
                        was_paused,
                        rwp,
                        Arc::clone(&volume_bits),
                    ) {
                        Ok(pb) => {
                            let snap = snapshot_from_active(&pb, &volume_bits);
                            publish_state(&state, &event_tx, snap.clone());
                            active = Some(pb);
                            last_tick_emit = Instant::now();
                            let _ = reply.send(Ok(snap));
                        }
                        Err(e) => {
                            rwp_flag.store(false, Ordering::Release);
                            let _ = reply.send(Err(e));
                        }
                    }
                } else {
                    let mut snap = state.read().map(|s| s.clone()).unwrap_or_default();
                    snap.speed = clamped;
                    snap.volume = f32::from_bits(volume_bits.load(Ordering::Acquire));
                    publish_state(&state, &event_tx, snap.clone());
                    let _ = reply.send(Ok(snap));
                }
            }
            Ok(PlaybackCmd::SetVolume { volume, reply }) => {
                let clamped = volume.clamp(0.0, 1.5);
                volume_bits.store(clamped.to_bits(), Ordering::Release);
                let snap = if let Some(pb) = active.as_ref() {
                    let s = snapshot_from_active(pb, &volume_bits);
                    publish_state(&state, &event_tx, s.clone());
                    s
                } else {
                    let mut s = state.read().map(|st| st.clone()).unwrap_or_default();
                    s.volume = clamped;
                    s.speed = desired_speed;
                    publish_state(&state, &event_tx, s.clone());
                    s
                };
                let _ = reply.send(snap);
            }
            Ok(PlaybackCmd::Stop { reply }) => {
                let snap = stop_active(
                    &mut active,
                    desired_speed,
                    &volume_bits,
                    &state,
                    &rwp_flag,
                    &event_tx,
                );
                let _ = reply.send(snap);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        // Poll progress & detect natural completion
        if let Some(pb) = active.as_ref() {
            if pb.finished.load(Ordering::Acquire) {
                let rec_id = pb.recording_id.clone();
                let label = pb.label.clone();
                let duration_ms = pb.orig_duration_ms;
                let was_rwp = pb.record_while_playing;

                if let Some(done_pb) = active.take() {
                    done_pb.stopped.store(true, Ordering::Release);
                    drop(done_pb);
                }
                rwp_flag.store(false, Ordering::Release);

                let final_snap = PlaybackStateSnapshot {
                    recording_id: Some(rec_id.clone()),
                    label: Some(label),
                    playing: false,
                    paused: false,
                    position_ms: duration_ms,
                    duration_ms,
                    record_while_playing: false,
                    speed: desired_speed,
                    volume: f32::from_bits(volume_bits.load(Ordering::Acquire)),
                };
                publish_state(&state, &event_tx, final_snap);
                let _ = event_tx.send(PlaybackEvent::Finished {
                    recording_id: rec_id,
                    record_while_playing: was_rwp,
                });
            } else if !pb.paused.load(Ordering::Acquire)
                && last_tick_emit.elapsed() >= Duration::from_millis(66)
            {
                last_tick_emit = Instant::now();
                let snap = snapshot_from_active(pb, &volume_bits);
                publish_state(&state, &event_tx, snap);
            }
        }
    }
}

fn clamp_speed(speed: f32) -> f32 {
    ((speed.clamp(0.75, 2.0) * 100.0).round() / 100.0).clamp(0.75, 2.0)
}

fn stop_active(
    active: &mut Option<ActivePlayback>,
    desired_speed: f32,
    volume_bits: &Arc<AtomicU32>,
    state: &Arc<RwLock<PlaybackStateSnapshot>>,
    rwp_flag: &Arc<AtomicBool>,
    event_tx: &tokio::sync::mpsc::UnboundedSender<PlaybackEvent>,
) -> PlaybackStateSnapshot {
    let prev_meta = active.take().map(|pb| {
        pb.stopped.store(true, Ordering::Release);
        let meta = (pb.recording_id.clone(), pb.label.clone(), pb.orig_duration_ms);
        drop(pb);
        meta
    });
    rwp_flag.store(false, Ordering::Release);
    let volume = f32::from_bits(volume_bits.load(Ordering::Acquire));

    let snap = if let Some((rec_id, label, duration_ms)) = prev_meta {
        PlaybackStateSnapshot {
            recording_id: Some(rec_id),
            label: Some(label),
            playing: false,
            paused: false,
            position_ms: 0,
            duration_ms,
            record_while_playing: false,
            speed: desired_speed,
            volume,
        }
    } else {
        PlaybackStateSnapshot {
            speed: desired_speed,
            volume,
            ..Default::default()
        }
    };
    publish_state(state, event_tx, snap.clone());
    snap
}

fn snapshot_from_active(
    pb: &ActivePlayback,
    volume_bits: &Arc<AtomicU32>,
) -> PlaybackStateSnapshot {
    let cur_frame = pb.cursor_frame.load(Ordering::Acquire).min(pb.stretched_frames);
    let pos_ms = stretched_frame_to_orig_ms(cur_frame, pb.stretched_frames, pb.orig_duration_ms);
    let paused = pb.paused.load(Ordering::Acquire);
    PlaybackStateSnapshot {
        recording_id: Some(pb.recording_id.clone()),
        label: Some(pb.label.clone()),
        playing: !paused,
        paused,
        position_ms: pos_ms,
        duration_ms: pb.orig_duration_ms,
        record_while_playing: pb.record_while_playing,
        speed: pb.speed,
        volume: f32::from_bits(volume_bits.load(Ordering::Acquire)),
    }
}

fn publish_state(
    state: &Arc<RwLock<PlaybackStateSnapshot>>,
    event_tx: &tokio::sync::mpsc::UnboundedSender<PlaybackEvent>,
    snap: PlaybackStateSnapshot,
) {
    if let Ok(mut guard) = state.write() {
        *guard = snap.clone();
    }
    let _ = event_tx.send(PlaybackEvent::StateChanged(snap));
}

pub fn frame_to_ms(frame: usize, sample_rate: u32) -> u64 {
    if sample_rate == 0 {
        return 0;
    }
    ((frame as u64) * 1000) / (sample_rate as u64)
}

pub fn ms_to_frame(ms: u64, sample_rate: u32, total_frames: usize) -> usize {
    if sample_rate == 0 || total_frames == 0 {
        return 0;
    }
    let frame = ((ms as u128 * sample_rate as u128) / 1000) as usize;
    frame.min(total_frames.saturating_sub(1))
}

fn orig_ms_to_stretched_frame(ms: u64, orig_duration_ms: u64, stretched_frames: usize) -> usize {
    if orig_duration_ms == 0 || stretched_frames == 0 {
        return 0;
    }
    let ratio = (ms.min(orig_duration_ms) as f64) / (orig_duration_ms as f64);
    ((ratio * stretched_frames as f64).round() as usize).min(stretched_frames.saturating_sub(1))
}

fn stretched_frame_to_orig_ms(
    cur_frame: usize,
    stretched_frames: usize,
    orig_duration_ms: u64,
) -> u64 {
    if stretched_frames == 0 || orig_duration_ms == 0 {
        return 0;
    }
    let ratio = (cur_frame.min(stretched_frames) as f64) / (stretched_frames as f64);
    (ratio * orig_duration_ms as f64).round() as u64
}

/// Resamples interleaved f32 PCM (`in_channels` @ `in_rate`) to (`out_channels` @ `out_rate`).
pub fn resample_interleaved_for_output(
    src: &[f32],
    in_rate: u32,
    in_channels: u16,
    out_rate: u32,
    out_channels: usize,
) -> Vec<f32> {
    let in_ch = in_channels.max(1) as usize;
    let out_ch = out_channels.max(1);
    let in_frames = src.len() / in_ch;
    if in_frames == 0 || in_rate == 0 || out_rate == 0 {
        return Vec::new();
    }

    let ratio = in_rate as f64 / out_rate as f64;
    let out_frames = if in_rate == out_rate {
        in_frames
    } else {
        ((in_frames as f64) / ratio).round().max(1.0) as usize
    };

    let mut out = Vec::with_capacity(out_frames * out_ch);
    let last_in = in_frames - 1;

    for f in 0..out_frames {
        let (idx0, idx1, frac) = if in_rate == out_rate {
            (f.min(last_in), f.min(last_in), 0.0_f32)
        } else {
            let pos = f as f64 * ratio;
            let i0 = (pos.floor() as usize).min(last_in);
            let i1 = (i0 + 1).min(last_in);
            (i0, i1, (pos - i0 as f64) as f32)
        };

        let sample_ch = |ch: usize| -> f32 {
            let mapped = if in_ch == 1 { 0 } else { ch % in_ch };
            let s0 = src[idx0 * in_ch + mapped];
            let s1 = src[idx1 * in_ch + mapped];
            (s0 * (1.0 - frac) + s1 * frac).clamp(-1.0, 1.0)
        };

        if out_ch == 1 && in_ch > 1 {
            let mut sum = 0.0_f32;
            for c in 0..in_ch {
                sum += sample_ch(c);
            }
            out.push((sum / in_ch as f32).clamp(-1.0, 1.0));
        } else {
            for c in 0..out_ch {
                out.push(sample_ch(c));
            }
        }
    }
    out
}

/// Pure-Rust WSOLA (Waveform Similarity Overlap-Add) pitch-preserving time-stretcher.
/// Keeps human voice pitch natural at `0.75x / 1.25x / 1.5x / 2.0x` for both comfortable listening
/// and clean ASR/VAD recognition during "play-while-recording".
pub fn time_stretch_wsola(
    src: &[f32],
    sample_rate: u32,
    channels: usize,
    speed: f32,
) -> Vec<f32> {
    let ch = channels.max(1);
    let in_frames = src.len() / ch;
    let spd = clamp_speed(speed);
    if in_frames == 0 || (spd - 1.0).abs() < 0.01 {
        return src.to_vec();
    }

    // 32 ms Hann window with 50% overlap (exact constant overlap-add = 1.0)
    let win_frames = ((sample_rate as usize * 32) / 1000).clamp(256, 2048);
    let win_frames = (win_frames / 2) * 2; // even
    let hop_out = win_frames / 2;
    if in_frames <= win_frames {
        return src.to_vec();
    }

    let search_rad = ((sample_rate as usize * 8) / 1000).clamp(32, hop_out / 2);
    let out_frames = ((in_frames as f64) / (spd as f64)).round().max(win_frames as f64) as usize;

    // Precompute Hann window
    let mut hann = Vec::with_capacity(win_frames);
    for i in 0..win_frames {
        let phase = 2.0 * std::f32::consts::PI * (i as f32) / (win_frames as f32);
        hann.push(0.5 * (1.0 - phase.cos()));
    }

    let mut out = vec![0.0_f32; out_frames * ch];
    let mut weight_sum = vec![0.0_f32; out_frames];

    // Copy first frame at 0
    for i in 0..win_frames.min(out_frames) {
        let w = hann[i];
        weight_sum[i] += w;
        for c in 0..ch {
            out[i * ch + c] += src[i * ch + c] * w;
        }
    }

    let mut prev_src_pos: usize = 0;
    let mut out_pos: usize = hop_out;
    // Subsample step for fast cross-correlation search (keeps latency ~10-25ms even for long clips)
    let corr_step = (sample_rate / 12_000).max(1) as usize;

    while out_pos < out_frames {
        let target_in = ((out_pos as f64) * (spd as f64)).round() as usize;
        let max_valid_in = in_frames.saturating_sub(win_frames);
        let nominal_in = target_in.min(max_valid_in);

        // Ideal continuation of previous segment for seamless phase alignment
        let nat_pos = (prev_src_pos + hop_out).min(max_valid_in);

        let search_lo = nominal_in.saturating_sub(search_rad);
        let search_hi = (nominal_in + search_rad).min(max_valid_in);

        let mut best_pos = nominal_in;
        let mut best_corr = f32::NEG_INFINITY;

        // Overlap-region correlation on channel 0 (fast & phase-locked across stereo channels)
        let mut cand = search_lo;
        while cand <= search_hi {
            let mut dot = 0.0_f32;
            let mut k = 0;
            while k < hop_out {
                dot += src[(nat_pos + k) * ch] * src[(cand + k) * ch];
                k += corr_step;
            }
            if dot > best_corr {
                best_corr = dot;
                best_pos = cand;
            }
            cand += corr_step;
        }

        let copy_len = win_frames.min(out_frames - out_pos).min(in_frames - best_pos);
        for i in 0..copy_len {
            let w = hann[i];
            let dst_f = out_pos + i;
            let src_f = best_pos + i;
            weight_sum[dst_f] += w;
            for c in 0..ch {
                out[dst_f * ch + c] += src[src_f * ch + c] * w;
            }
        }

        prev_src_pos = best_pos;
        out_pos += hop_out;
    }

    // Normalize edges cleanly
    for f in 0..out_frames {
        let w = weight_sum[f];
        if w > 1e-4 && (w - 1.0).abs() > 1e-3 {
            let inv = 1.0 / w;
            for c in 0..ch {
                out[f * ch + c] = (out[f * ch + c] * inv).clamp(-1.0, 1.0);
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn prepare_and_start_playback(
    recording_id: String,
    label: String,
    samples_f32: &[f32],
    in_rate: u32,
    in_channels: u16,
    start_ms: u64,
    speed: f32,
    record_while_playing: bool,
    volume_bits: Arc<AtomicU32>,
) -> AppResult<ActivePlayback> {
    if samples_f32.is_empty() {
        return Err(AppError::Audio("该音频没有可播放的采样数据".into()));
    }

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| AppError::Audio("未检测到默认音频输出设备（扬声器/耳机）".into()))?;
    let supported = device
        .default_output_config()
        .map_err(|e| AppError::Audio(format!("无法读取输出设备配置: {e}")))?;

    let out_rate = supported.sample_rate().0;
    let out_channels = supported.channels().max(1) as usize;

    let base_pcm = Arc::new(resample_interleaved_for_output(
        samples_f32,
        in_rate,
        in_channels,
        out_rate,
        out_channels,
    ));
    let base_frames = base_pcm.len() / out_channels;
    if base_frames == 0 {
        return Err(AppError::Audio("音频重采样结果为空".into()));
    }
    let orig_duration_ms = frame_to_ms(base_frames, out_rate);

    build_stream_from_base(
        recording_id,
        label,
        base_pcm,
        out_rate,
        out_channels,
        orig_duration_ms,
        start_ms,
        speed,
        false,
        record_while_playing,
        volume_bits,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_stream_from_base(
    recording_id: String,
    label: String,
    base_pcm: Arc<Vec<f32>>,
    out_rate: u32,
    out_channels: usize,
    orig_duration_ms: u64,
    start_ms: u64,
    speed: f32,
    start_paused: bool,
    record_while_playing: bool,
    volume_bits: Arc<AtomicU32>,
) -> AppResult<ActivePlayback> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| AppError::Audio("未检测到默认音频输出设备（扬声器/耳机）".into()))?;
    let supported = device
        .default_output_config()
        .map_err(|e| AppError::Audio(format!("无法读取输出设备配置: {e}")))?;
    let sample_format = supported.sample_format();
    let stream_cfg: cpal::StreamConfig = supported.into();

    let clamped_speed = clamp_speed(speed);
    let stretched = if (clamped_speed - 1.0).abs() < 0.01 {
        Arc::clone(&base_pcm)
    } else {
        Arc::new(time_stretch_wsola(
            &base_pcm,
            out_rate,
            out_channels,
            clamped_speed,
        ))
    };

    let stretched_frames = stretched.len() / out_channels;
    if stretched_frames == 0 {
        return Err(AppError::Audio("倍速处理后的音频为空".into()));
    }

    let initial_frame = if start_ms >= orig_duration_ms {
        0
    } else {
        orig_ms_to_stretched_frame(start_ms, orig_duration_ms, stretched_frames)
    };

    let cursor_frame = Arc::new(AtomicUsize::new(initial_frame));
    let paused = Arc::new(AtomicBool::new(start_paused));
    let stopped = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));

    let err_fn = |err| {
        warn!("Audio playback CPAL stream error: {err}");
    };

    let buf_c = Arc::clone(&stretched);
    let cur_c = Arc::clone(&cursor_frame);
    let paused_c = Arc::clone(&paused);
    let stopped_c = Arc::clone(&stopped);
    let finished_c = Arc::clone(&finished);
    let vol_c = Arc::clone(&volume_bits);

    let stream = match sample_format {
        cpal::SampleFormat::F32 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [f32], _| {
                if stopped_c.load(Ordering::Acquire) || paused_c.load(Ordering::Acquire) {
                    data.fill(0.0);
                    return;
                }
                let gain = f32::from_bits(vol_c.load(Ordering::Acquire));
                let mut frame = cur_c.load(Ordering::Acquire);
                for out_frame in data.chunks_mut(out_channels) {
                    if frame < stretched_frames {
                        let base = frame * out_channels;
                        for (dst, &src) in out_frame
                            .iter_mut()
                            .zip(&buf_c[base..base + out_channels])
                        {
                            *dst = (src * gain).clamp(-1.0, 1.0);
                        }
                        frame += 1;
                    } else {
                        out_frame.fill(0.0);
                        finished_c.store(true, Ordering::Release);
                    }
                }
                cur_c.store(frame, Ordering::Release);
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [i16], _| {
                if stopped_c.load(Ordering::Acquire) || paused_c.load(Ordering::Acquire) {
                    data.fill(0);
                    return;
                }
                let gain = f32::from_bits(vol_c.load(Ordering::Acquire));
                let mut frame = cur_c.load(Ordering::Acquire);
                for out_frame in data.chunks_mut(out_channels) {
                    if frame < stretched_frames {
                        let base = frame * out_channels;
                        for (dst, &src) in out_frame
                            .iter_mut()
                            .zip(&buf_c[base..base + out_channels])
                        {
                            *dst = ((src * gain).clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
                        }
                        frame += 1;
                    } else {
                        out_frame.fill(0);
                        finished_c.store(true, Ordering::Release);
                    }
                }
                cur_c.store(frame, Ordering::Release);
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::U16 => device.build_output_stream(
            &stream_cfg,
            move |data: &mut [u16], _| {
                if stopped_c.load(Ordering::Acquire) || paused_c.load(Ordering::Acquire) {
                    data.fill(32768);
                    return;
                }
                let gain = f32::from_bits(vol_c.load(Ordering::Acquire));
                let mut frame = cur_c.load(Ordering::Acquire);
                for out_frame in data.chunks_mut(out_channels) {
                    if frame < stretched_frames {
                        let base = frame * out_channels;
                        for (dst, &src) in out_frame
                            .iter_mut()
                            .zip(&buf_c[base..base + out_channels])
                        {
                            let v =
                                (((src * gain).clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32)
                                    .round();
                            *dst = v as u16;
                        }
                        frame += 1;
                    } else {
                        out_frame.fill(32768);
                        finished_c.store(true, Ordering::Release);
                    }
                }
                cur_c.store(frame, Ordering::Release);
            },
            err_fn,
            None,
        ),
        other => {
            error!("Unsupported CPAL playback sample format: {other:?}");
            return Err(AppError::Audio(format!(
                "不支持的输出设备采样格式: {other:?}"
            )));
        }
    }
    .map_err(|e| AppError::Audio(format!("无法创建音频播放流: {e}")))?;

    stream
        .play()
        .map_err(|e| AppError::Audio(format!("无法启动音频播放流: {e}")))?;

    info!(
        "Started playback of '{}' ({} ms @ {} Hz {} ch, speed={}x, record_while_playing={})",
        recording_id, orig_duration_ms, out_rate, out_channels, clamped_speed, record_while_playing
    );

    Ok(ActivePlayback {
        _stream: stream,
        recording_id,
        label,
        out_rate,
        out_channels,
        base_pcm,
        orig_duration_ms,
        stretched_frames,
        speed: clamped_speed,
        record_while_playing,
        cursor_frame,
        paused,
        stopped,
        finished,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_resample_interleaved_mono_to_stereo_and_rate_conversion() {
        let src = vec![0.5_f32; 16_000];
        let out = resample_interleaved_for_output(&src, 16_000, 1, 48_000, 2);
        assert_eq!(out.len(), 96_000);
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 0.5).abs() < 1e-5);
        assert!((out[95_999] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_frame_ms_conversion_roundtrip() {
        assert_eq!(frame_to_ms(48_000, 48_000), 1000);
        assert_eq!(ms_to_frame(1000, 48_000, 96_000), 48_000);
        assert_eq!(ms_to_frame(5000, 48_000, 96_000), 95_999);
    }

    #[test]
    fn test_wsola_time_stretch_changes_length_and_preserves_signal_energy() {
        // 1 second stereo 16 kHz sine wave (440 Hz)
        let mut src = Vec::with_capacity(16_000 * 2);
        for i in 0..16_000 {
            let v = (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin() * 0.6;
            src.push(v);
            src.push(v);
        }

        let fast = time_stretch_wsola(&src, 16_000, 2, 1.5);
        let fast_frames = fast.len() / 2;
        // 16000 / 1.5 = ~10667 frames
        assert!((fast_frames as i32 - 10_667).abs() < 40);

        let rms: f32 = (fast.iter().map(|s| s * s).sum::<f32>() / fast.len() as f32).sqrt();
        assert!(rms > 0.3 && rms < 0.65, "Expected preserved signal RMS, got {rms}");

        // Mapping timeline back and forth stays consistent
        let mapped_frame = orig_ms_to_stretched_frame(500, 1000, fast_frames);
        let back_ms = stretched_frame_to_orig_ms(mapped_frame, fast_frames, 1000);
        assert!((back_ms as i64 - 500).abs() <= 2);
    }
}
