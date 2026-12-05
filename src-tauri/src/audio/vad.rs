use serde::Serialize;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::config::VadEngineKind;

/// Standard 16 kHz sample rate and 16 ms frame size (256 samples) matching Earshot Neural VAD.
pub const VAD_SAMPLE_RATE: u32 = 16_000;
pub const VAD_FRAME_SAMPLES: usize = 256;
pub const VAD_FRAME_MS: u32 = 16;

/// Abstraction over streaming frame-level voice activity detectors.
pub trait VadFrameDetector: Send {
    /// Returns voice probability in [0.0, 1.0] for exactly 256 samples @ 16 kHz.
    fn speech_probability(&mut self, frame_16k: &[f32]) -> f32;
    fn reset(&mut self);
}

/// Pure-Rust neural streaming VAD backed by `earshot` (minGRU, ~10us/frame, zero ONNX DLLs).
pub struct EarshotNeuralVad {
    detector: Box<earshot::Detector>,
}

impl EarshotNeuralVad {
    pub fn new() -> Self {
        Self {
            detector: earshot::Detector::default_boxed(),
        }
    }
}

impl Default for EarshotNeuralVad {
    fn default() -> Self {
        Self::new()
    }
}

impl VadFrameDetector for EarshotNeuralVad {
    fn speech_probability(&mut self, frame_16k: &[f32]) -> f32 {
        if frame_16k.len() != VAD_FRAME_SAMPLES {
            return 0.0;
        }
        self.detector.predict(frame_16k).as_f32()
    }

    fn reset(&mut self) {
        self.detector.reset();
    }
}

/// Adaptive RMS energy + zero-crossing rate fallback VAD (useful for deterministic tests or ultra-low-CPU mode).
pub struct AdaptiveEnergyVad {
    noise_floor: f32,
}

impl AdaptiveEnergyVad {
    pub fn new() -> Self {
        Self { noise_floor: 0.008 }
    }
}

impl Default for AdaptiveEnergyVad {
    fn default() -> Self {
        Self::new()
    }
}

impl VadFrameDetector for AdaptiveEnergyVad {
    fn speech_probability(&mut self, frame_16k: &[f32]) -> f32 {
        if frame_16k.is_empty() {
            return 0.0;
        }
        let mut sum_sq = 0.0f64;
        let mut zcr_count = 0usize;
        for i in 0..frame_16k.len() {
            let s = frame_16k[i];
            sum_sq += (s as f64) * (s as f64);
            if i > 0 && ((frame_16k[i - 1] >= 0.0) != (s >= 0.0)) {
                zcr_count += 1;
            }
        }
        let rms = (sum_sq / frame_16k.len() as f64).sqrt() as f32;
        let zcr = zcr_count as f32 / frame_16k.len() as f32;

        // Slowly adapt noise floor on quiet frames
        if rms < self.noise_floor * 1.8 {
            self.noise_floor = (self.noise_floor * 0.98 + rms * 0.02).clamp(0.004, 0.05);
        }

        // Human speech typically has ZCR in [0.01, 0.45] and energy clearly above noise floor
        let snr = rms / self.noise_floor.max(0.004);
        let zcr_ok = (0.005..=0.55).contains(&zcr);
        if !zcr_ok || rms < 0.012 {
            return (snr * 0.1).clamp(0.0, 0.35);
        }
        let prob = 1.0 / (1.0 + (-(snr - 2.6) * 1.4).exp());
        prob.clamp(0.0, 1.0)
    }

    fn reset(&mut self) {
        self.noise_floor = 0.008;
    }
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub engine: VadEngineKind,
    pub threshold: f32,
    pub pre_roll_ms: u32,
    pub min_speech_ms: u32,
    pub silence_timeout_ms: u32,
    pub max_utterance_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            engine: VadEngineKind::NeuralEarshot,
            threshold: 0.40,
            pre_roll_ms: 400,
            min_speech_ms: 250,
            silence_timeout_ms: 3000,
            max_utterance_ms: 300_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VadPhase {
    Listening,
    Speaking,
    TrailingSilence,
}

#[derive(Debug, Clone)]
pub enum VadEvent {
    /// Utterance started; includes pre-roll 16kHz audio captured right before speech onset.
    SpeechStarted { pre_roll_16k: Vec<f32> },
    /// Live VAD speech probability telemetry.
    Probability { prob: f32, phase: VadPhase },
    /// Trailing silence elapsed after speech.
    TrailingSilenceProgress { elapsed_ms: u32, timeout_ms: u32 },
    /// Utterance completed (either by silence timeout or max duration); includes trailing silence samples to trim.
    UtteranceComplete { trim_trailing_samples: usize },
    /// Detected sound was shorter than `min_speech_ms` (keyboard click / cough) and discarded.
    DiscardedTooShort,
}

/// Complete Audacity + AI Voice Assistant VAD state machine:
/// - Pre-roll circular buffer (prevents clipping first syllable)
/// - Min-speech filter (ignores transient clicks/coughs)
/// - Trailing silence timeout (auto-ends recording & triggers LLM)
/// - EchoGate suppression flag (prevents TTS playback from self-triggering)
pub struct VadStateMachine {
    cfg: VadConfig,
    detector: Box<dyn VadFrameDetector>,
    echo_suppressed: Arc<AtomicBool>,
    phase: VadPhase,
    pre_roll: VecDeque<f32>,
    pre_roll_capacity: usize,
    staging: Vec<f32>,
    speech_ms: u32,
    silence_ms: u32,
    utterance_ms: u32,
    consecutive_onset_ms: u32,
}

impl VadStateMachine {
    pub fn new(cfg: VadConfig, echo_suppressed: Arc<AtomicBool>) -> Self {
        let detector: Box<dyn VadFrameDetector> = match cfg.engine {
            VadEngineKind::NeuralEarshot => Box::new(EarshotNeuralVad::new()),
            VadEngineKind::AdaptiveEnergy => Box::new(AdaptiveEnergyVad::new()),
        };
        Self::with_detector(cfg, detector, echo_suppressed)
    }

    pub fn with_detector(
        cfg: VadConfig,
        detector: Box<dyn VadFrameDetector>,
        echo_suppressed: Arc<AtomicBool>,
    ) -> Self {
        let pre_roll_capacity =
            ((cfg.pre_roll_ms as usize) * (VAD_SAMPLE_RATE as usize) / 1000).max(VAD_FRAME_SAMPLES);
        Self {
            cfg,
            detector,
            echo_suppressed,
            phase: VadPhase::Listening,
            pre_roll: VecDeque::with_capacity(pre_roll_capacity + VAD_FRAME_SAMPLES),
            pre_roll_capacity,
            staging: Vec::with_capacity(VAD_FRAME_SAMPLES * 4),
            speech_ms: 0,
            silence_ms: 0,
            utterance_ms: 0,
            consecutive_onset_ms: 0,
        }
    }

    pub fn phase(&self) -> VadPhase {
        self.phase
    }

    pub fn reset(&mut self) {
        self.detector.reset();
        self.phase = VadPhase::Listening;
        self.pre_roll.clear();
        self.staging.clear();
        self.speech_ms = 0;
        self.silence_ms = 0;
        self.utterance_ms = 0;
        self.consecutive_onset_ms = 0;
    }

    /// Feeds 16 kHz mono f32 audio into the state machine and returns all triggered transitions.
    pub fn push_samples_16k(&mut self, samples: &[f32]) -> Vec<VadEvent> {
        let mut events = Vec::new();
        self.staging.extend_from_slice(samples);

        while self.staging.len() >= VAD_FRAME_SAMPLES {
            let frame: Vec<f32> = self.staging.drain(..VAD_FRAME_SAMPLES).collect();
            self.process_frame(&frame, &mut events);
        }

        events
    }

    fn push_pre_roll(&mut self, frame: &[f32]) {
        for &s in frame {
            if self.pre_roll.len() >= self.pre_roll_capacity {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(s);
        }
    }

    fn process_frame(&mut self, frame: &[f32], events: &mut Vec<VadEvent>) {
        // Echo Gate: while TTS is speaking or cooling down, suppress VAD activation completely
        if self.echo_suppressed.load(Ordering::Acquire) {
            if self.phase == VadPhase::Listening {
                self.pre_roll.clear();
                self.consecutive_onset_ms = 0;
            }
            events.push(VadEvent::Probability {
                prob: 0.0,
                phase: self.phase,
            });
            return;
        }

        let prob = self.detector.speech_probability(frame);
        let is_speech = prob >= self.cfg.threshold;

        match self.phase {
            VadPhase::Listening => {
                self.push_pre_roll(frame);
                if is_speech {
                    self.consecutive_onset_ms += VAD_FRAME_MS;
                    // Require ~64ms (4 frames) of sustained onset before triggering to reject sharp clicks
                    if self.consecutive_onset_ms >= 64 {
                        self.phase = VadPhase::Speaking;
                        self.speech_ms = self.consecutive_onset_ms;
                        self.utterance_ms = self.consecutive_onset_ms;
                        self.silence_ms = 0;
                        let pre_roll_16k: Vec<f32> = self.pre_roll.drain(..).collect();
                        events.push(VadEvent::SpeechStarted { pre_roll_16k });
                    }
                } else {
                    self.consecutive_onset_ms = 0;
                }
            }
            VadPhase::Speaking => {
                self.utterance_ms += VAD_FRAME_MS;
                if is_speech {
                    self.speech_ms += VAD_FRAME_MS;
                    self.silence_ms = 0;
                } else {
                    self.phase = VadPhase::TrailingSilence;
                    self.silence_ms = VAD_FRAME_MS;
                }

                if self.utterance_ms >= self.cfg.max_utterance_ms {
                    self.finish_utterance(0, events);
                }
            }
            VadPhase::TrailingSilence => {
                self.utterance_ms += VAD_FRAME_MS;
                if is_speech {
                    // User resumed speaking before timeout
                    self.phase = VadPhase::Speaking;
                    self.speech_ms += VAD_FRAME_MS;
                    self.silence_ms = 0;
                } else {
                    self.silence_ms += VAD_FRAME_MS;
                    events.push(VadEvent::TrailingSilenceProgress {
                        elapsed_ms: self.silence_ms,
                        timeout_ms: self.cfg.silence_timeout_ms,
                    });

                    if self.silence_ms >= self.cfg.silence_timeout_ms
                        || self.utterance_ms >= self.cfg.max_utterance_ms
                    {
                        // Keep ~200ms natural tail, trim excess trailing silence
                        let trim_ms = self.silence_ms.saturating_sub(200);
                        let trim_samples = (trim_ms as usize) * (VAD_SAMPLE_RATE as usize) / 1000;
                        self.finish_utterance(trim_samples, events);
                    }
                }
            }
        }

        events.push(VadEvent::Probability {
            prob,
            phase: self.phase,
        });
    }

    fn finish_utterance(&mut self, trim_trailing_samples: usize, events: &mut Vec<VadEvent>) {
        let valid_speech = self.speech_ms >= self.cfg.min_speech_ms;
        self.phase = VadPhase::Listening;
        self.speech_ms = 0;
        self.silence_ms = 0;
        self.utterance_ms = 0;
        self.consecutive_onset_ms = 0;
        self.pre_roll.clear();

        if valid_speech {
            events.push(VadEvent::UtteranceComplete {
                trim_trailing_samples,
            });
        } else {
            events.push(VadEvent::DiscardedTooShort);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine_samples(ms: u32, amp: f32) -> Vec<f32> {
        let n = (ms as usize) * (VAD_SAMPLE_RATE as usize) / 1000;
        (0..n)
            .map(|i| (2.0 * PI * 300.0 * (i as f32) / VAD_SAMPLE_RATE as f32).sin() * amp)
            .collect()
    }

    fn silence_samples(ms: u32) -> Vec<f32> {
        vec![0.0f32; (ms as usize) * (VAD_SAMPLE_RATE as usize) / 1000]
    }

    #[test]
    fn test_vad_preroll_speech_and_silence_timeout() {
        let echo = Arc::new(AtomicBool::new(false));
        let cfg = VadConfig {
            engine: VadEngineKind::AdaptiveEnergy,
            threshold: 0.5,
            pre_roll_ms: 320,
            min_speech_ms: 200,
            silence_timeout_ms: 600,
            max_utterance_ms: 60_000,
        };
        let mut sm = VadStateMachine::new(cfg, Arc::clone(&echo));

        // 1. Feed initial silence to fill pre-roll
        let ev1 = sm.push_samples_16k(&silence_samples(400));
        assert!(!ev1.iter().any(|e| matches!(e, VadEvent::SpeechStarted { .. })));

        // 2. Feed speech (500ms)
        let ev2 = sm.push_samples_16k(&sine_samples(500, 0.35));
        let started = ev2.iter().find_map(|e| match e {
            VadEvent::SpeechStarted { pre_roll_16k } => Some(pre_roll_16k.len()),
            _ => None,
        });
        assert!(started.is_some(), "Expected SpeechStarted event");
        assert!(started.unwrap() >= 3000, "Pre-roll should preserve lead-in audio");

        // 3. Feed brief pause (200ms) + more speech (200ms) -> must NOT end
        let ev3 = sm.push_samples_16k(&silence_samples(200));
        assert!(!ev3.iter().any(|e| matches!(e, VadEvent::UtteranceComplete { .. })));
        let ev4 = sm.push_samples_16k(&sine_samples(200, 0.35));
        assert!(!ev4.iter().any(|e| matches!(e, VadEvent::UtteranceComplete { .. })));
        assert_eq!(sm.phase(), VadPhase::Speaking);

        // 4. Feed trailing silence (700ms > 600ms timeout) -> MUST complete utterance
        let ev5 = sm.push_samples_16k(&silence_samples(700));
        let completed = ev5.iter().find_map(|e| match e {
            VadEvent::UtteranceComplete {
                trim_trailing_samples,
            } => Some(*trim_trailing_samples),
            _ => None,
        });
        assert!(completed.is_some(), "Expected UtteranceComplete");
        assert!(completed.unwrap() > 0);
        assert_eq!(sm.phase(), VadPhase::Listening);
    }

    #[test]
    fn test_vad_echo_gate_blocks_self_trigger() {
        let echo = Arc::new(AtomicBool::new(true));
        let cfg = VadConfig {
            engine: VadEngineKind::AdaptiveEnergy,
            ..Default::default()
        };
        let mut sm = VadStateMachine::new(cfg, echo);

        // Even loud audio must not trigger while EchoGate is active
        let ev = sm.push_samples_16k(&sine_samples(600, 0.5));
        assert!(!ev.iter().any(|e| matches!(e, VadEvent::SpeechStarted { .. })));
        assert_eq!(sm.phase(), VadPhase::Listening);
    }

    #[test]
    fn test_earshot_neural_vad_runs_cleanly() {
        let mut neural = EarshotNeuralVad::new();
        let quiet = vec![0.0f32; VAD_FRAME_SAMPLES];
        let p = neural.speech_probability(&quiet);
        assert!((0.0..=1.0).contains(&p));
        assert!(p < 0.5, "Silence probability should be low, got {p}");
    }

    #[test]
    fn test_vad_3s_silence_auto_reply_trigger() {
        let echo = Arc::new(AtomicBool::new(false));
        let cfg = VadConfig {
            engine: VadEngineKind::AdaptiveEnergy,
            threshold: 0.40,
            pre_roll_ms: 400,
            min_speech_ms: 250,
            silence_timeout_ms: 3000,
            max_utterance_ms: 300_000,
        };
        let mut sm = VadStateMachine::new(cfg, echo);

        // Pre-roll + speak 600ms
        let _ = sm.push_samples_16k(&silence_samples(400));
        let ev_speak = sm.push_samples_16k(&sine_samples(600, 0.35));
        assert!(ev_speak.iter().any(|e| matches!(e, VadEvent::SpeechStarted { .. })));

        // Pause 2.5s (< 3.0s) -> must NOT finish yet
        let ev_pause = sm.push_samples_16k(&silence_samples(2500));
        assert!(
            !ev_pause.iter().any(|e| matches!(e, VadEvent::UtteranceComplete { .. })),
            "2.5s pause must not trigger 3.0s timeout"
        );
        assert_eq!(sm.phase(), VadPhase::TrailingSilence);

        // Resume speaking briefly -> resets 3s silence counter
        let _ = sm.push_samples_16k(&sine_samples(300, 0.35));
        assert_eq!(sm.phase(), VadPhase::Speaking);

        // Now stay silent for 3.1s (>= 3.0s) -> MUST trigger UtteranceComplete
        let ev_done = sm.push_samples_16k(&silence_samples(3100));
        assert!(
            ev_done.iter().any(|e| matches!(e, VadEvent::UtteranceComplete { .. })),
            "3.0s continuous silence must auto-finish recording and trigger reply"
        );
        assert_eq!(sm.phase(), VadPhase::Listening);
    }
}
