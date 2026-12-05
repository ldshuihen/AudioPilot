use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use serde_json::{json, Value};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};
use tracing::{info, warn};

use crate::ai::secrets::{SecretSlot, SecretStore};
use crate::config::{AppConfig, TtsMode};
use crate::error::{AppError, AppResult};

/// Strips common Markdown formatting tokens so TTS speaks clean natural prose.
pub fn sanitize_for_speech(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_code_fence = false;
    for line in input.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence {
            continue;
        }
        let cleaned = trimmed
            .trim_start_matches('#')
            .trim_start_matches("- ")
            .trim_start_matches("* ")
            .replace("**", "")
            .replace("__", "")
            .replace('`', "");
        if !cleaned.is_empty() {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&cleaned);
        }
    }
    out
}

/// Streaming sentence splitter: feeds LLM token deltas and flushes speakable clauses on punctuation
/// so TTS can start speaking on sentence #1 rather than waiting for the full response.
#[derive(Debug, Default)]
pub struct SentenceChunker {
    buf: String,
}

impl SentenceChunker {
    pub fn new() -> Self {
        Self { buf: String::new() }
    }

    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        self.buf.push_str(delta);
        let mut ready = Vec::new();

        loop {
            let split_idx = self.find_split_boundary();
            match split_idx {
                Some(idx) => {
                    let raw: String = self.buf.drain(..idx).collect();
                    let cleaned = sanitize_for_speech(&raw);
                    if !cleaned.is_empty() {
                        ready.push(cleaned);
                    }
                }
                None => break,
            }
        }
        ready
    }

    pub fn flush(&mut self) -> Option<String> {
        if self.buf.trim().is_empty() {
            self.buf.clear();
            return None;
        }
        let raw = std::mem::take(&mut self.buf);
        let cleaned = sanitize_for_speech(&raw);
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }

    fn find_split_boundary(&self) -> Option<usize> {
        let mut char_count = 0usize;
        for (byte_idx, ch) in self.buf.char_indices() {
            char_count += 1;
            let end_byte = byte_idx + ch.len_utf8();
            let is_cn_break = matches!(ch, '。' | '！' | '？' | '；' | '\n');
            let is_en_break = matches!(ch, '.' | '!' | '?' | ';')
                && self
                    .buf
                    .get(end_byte..)
                    .map(|rest| rest.is_empty() || rest.starts_with(' ') || rest.starts_with('\n'))
                    .unwrap_or(false);

            if (is_cn_break || is_en_break) && char_count >= 4 {
                return Some(end_byte);
            }
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct TtsSpeechOptions {
    pub mode: TtsMode,
    pub rate: f32,
    pub cooldown_ms: u64,
    pub qwen_tts_base_url: String,
    pub qwen_tts_model: String,
    pub qwen_tts_voice: String,
}

impl TtsSpeechOptions {
    pub fn from_config(cfg: &AppConfig) -> Self {
        Self {
            mode: cfg.tts_mode,
            rate: cfg.tts_rate,
            cooldown_ms: cfg.tts_echo_cooldown_ms,
            qwen_tts_base_url: cfg.qwen_tts_base_url.clone(),
            qwen_tts_model: cfg.qwen_tts_model.clone(),
            qwen_tts_voice: cfg.qwen_tts_voice.clone(),
        }
    }
}

enum TtsCmd {
    Speak {
        sentence: String,
        opts: TtsSpeechOptions,
    },
    StopNow,
}

/// Offline + Cloud (Qwen-Audio-3.1-TTS-Flash) TTS controller tightly coupled to AudioEngine's EchoGate.
/// Prevents acoustic feedback loops (TTS output re-triggering VAD) and supports instant Barge-in stop.
#[derive(Clone)]
pub struct TtsController {
    tx: mpsc::Sender<TtsCmd>,
    echo_suppressed: Arc<AtomicBool>,
    is_speaking: Arc<AtomicBool>,
    cancel_playback: Arc<AtomicBool>,
}

impl TtsController {
    pub fn spawn(echo_suppressed: Arc<AtomicBool>) -> Self {
        let (tx, rx) = mpsc::channel::<TtsCmd>();
        let is_speaking = Arc::new(AtomicBool::new(false));
        let cancel_playback = Arc::new(AtomicBool::new(false));
        let echo_c = Arc::clone(&echo_suppressed);
        let speaking_c = Arc::clone(&is_speaking);
        let cancel_c = Arc::clone(&cancel_playback);

        thread::Builder::new()
            .name("audiopilot-tts".into())
            .spawn(move || tts_worker_loop(rx, echo_c, speaking_c, cancel_c))
            .expect("Failed to spawn audiopilot-tts thread");

        Self {
            tx,
            echo_suppressed,
            is_speaking,
            cancel_playback,
        }
    }

    pub fn enqueue_sentence(&self, sentence: String, opts: TtsSpeechOptions) {
        if sentence.trim().is_empty() {
            return;
        }
        self.cancel_playback.store(false, Ordering::Release);
        // Assert EchoGate immediately before audio starts so VAD won't race
        self.echo_suppressed.store(true, Ordering::Release);
        let _ = self.tx.send(TtsCmd::Speak { sentence, opts });
    }

    /// Instant Barge-in cancellation: stops CPAL/OS speech synthesis and clears pending sentences.
    pub fn stop_immediately(&self) {
        self.cancel_playback.store(true, Ordering::Release);
        let _ = self.tx.send(TtsCmd::StopNow);
        self.is_speaking.store(false, Ordering::Release);
        self.echo_suppressed.store(false, Ordering::Release);
    }

    pub fn is_speaking(&self) -> bool {
        self.is_speaking.load(Ordering::Acquire)
    }
}

/// Synthesizes a sentence using Alibaba Cloud DashScope `qwen-audio-3.1-tts-flash`
/// (`POST /api/v1/services/audio/tts/SpeechSynthesizer`) and returns raw 24kHz WAV bytes.
pub async fn synthesize_qwen_tts_wav(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    voice: &str,
    api_key: &str,
    text: &str,
) -> AppResult<Vec<u8>> {
    if api_key.trim().is_empty() {
        return Err(AppError::Ai("Qwen API Key 未配置，无法调用 qwen-audio-3.1-tts-flash".into()));
    }

    let endpoint = format!(
        "{}/api/v1/services/audio/tts/SpeechSynthesizer",
        base_url.trim_end_matches('/')
    );
    let effective_model = if model.trim().is_empty() {
        "qwen-audio-3.1-tts-flash"
    } else {
        model.trim()
    };
    let effective_voice = if voice.trim().is_empty() {
        "longanhuan_v3.1"
    } else {
        voice.trim()
    };

    let body = json!({
        "model": effective_model,
        "input": {
            "text": text,
            "voice": effective_voice,
            "format": "wav",
            "sample_rate": 24000
        }
    });

    let resp = client
        .post(&endpoint)
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await?;

    if !resp.status().is_success() {
        let status = resp.status();
        let err_text = resp.text().await.unwrap_or_default();
        return Err(AppError::Ai(format!(
            "Qwen TTS error ({status}): {}",
            &err_text[..err_text.len().min(240)]
        )));
    }

    let val: Value = resp.json().await?;
    if let Some(b64) = val.pointer("/output/audio/data").and_then(|v| v.as_str()) {
        if !b64.is_empty() {
            let decoded = BASE64
                .decode(b64)
                .map_err(|e| AppError::Ai(format!("Qwen TTS base64 decode failed: {e}")))?;
            return Ok(decoded);
        }
    }

    if let Some(url) = val.pointer("/output/audio/url").and_then(|v| v.as_str()) {
        if !url.is_empty() {
            let wav_resp = client.get(url).send().await?;
            if !wav_resp.status().is_success() {
                return Err(AppError::Ai(format!(
                    "Qwen TTS audio download failed ({})",
                    wav_resp.status()
                )));
            }
            return Ok(wav_resp.bytes().await?.to_vec());
        }
    }

    Err(AppError::Ai("Qwen TTS 响应中未包含 audio.url 或 audio.data".into()))
}

/// Decodes a WAV buffer (16-bit int or 32-bit float) into mono f32 samples + sample rate.
pub fn decode_wav_to_f32_mono(wav_bytes: &[u8]) -> AppResult<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::new(Cursor::new(wav_bytes))
        .map_err(|e| AppError::Audio(format!("WAV decode error: {e}")))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;

    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_amp = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) - 1).max(1) as f32;
            reader
                .samples::<i32>()
                .filter_map(Result::ok)
                .map(|s| (s as f32 / max_amp).clamp(-1.0, 1.0))
                .collect()
        }
        hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
    };

    if ch == 1 {
        return Ok((raw, spec.sample_rate));
    }

    let frames = raw.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    for frame in raw.chunks_exact(ch) {
        let sum: f32 = frame.iter().sum();
        mono.push(sum / ch as f32);
    }
    Ok((mono, spec.sample_rate))
}

/// Fast linear resampler for TTS playback (e.g., 24 kHz WAV -> 48 kHz WASAPI output).
pub fn resample_linear_mono(src: &[f32], in_rate: u32, out_rate: u32) -> Vec<f32> {
    if src.is_empty() || in_rate == 0 || out_rate == 0 || in_rate == out_rate {
        return src.to_vec();
    }
    let ratio = in_rate as f64 / out_rate as f64;
    let out_len = ((src.len() as f64) / ratio).ceil() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        if idx + 1 < src.len() {
            out.push(src[idx] * (1.0 - frac) + src[idx + 1] * frac);
        } else if idx < src.len() {
            out.push(src[idx]);
        }
    }
    out
}

/// Plays mono f32 samples directly through the default CPAL audio output device,
/// aborting within ~15ms if `cancel_flag` is raised (Barge-in).
fn play_mono_f32_blocking(
    samples: &[f32],
    in_rate: u32,
    cancel_flag: &Arc<AtomicBool>,
) -> AppResult<()> {
    if samples.is_empty() || cancel_flag.load(Ordering::Acquire) {
        return Ok(());
    }

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| AppError::Audio("No default audio output device for TTS playback".into()))?;
    let supported = device
        .default_output_config()
        .map_err(|e| AppError::Audio(format!("Failed getting output config: {e}")))?;
    let sample_format = supported.sample_format();
    let out_rate = supported.sample_rate().0;
    let out_channels = supported.channels().max(1) as usize;
    let config: cpal::StreamConfig = supported.into();

    let resampled = Arc::new(resample_linear_mono(samples, in_rate, out_rate));
    let total_frames = resampled.len();
    let cursor = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));

    let cur_c = Arc::clone(&cursor);
    let done_c = Arc::clone(&done);
    let cancel_c = Arc::clone(cancel_flag);
    let data_c = Arc::clone(&resampled);

    let err_fn = |err| warn!("TTS playback stream error: {err}");

    let stream = match sample_format {
        SampleFormat::F32 => device
            .build_output_stream(
                &config,
                move |out: &mut [f32], _| {
                    if cancel_c.load(Ordering::Acquire) {
                        out.fill(0.0);
                        done_c.store(true, Ordering::Release);
                        return;
                    }
                    let mut idx = cur_c.load(Ordering::Relaxed);
                    for frame in out.chunks_exact_mut(out_channels) {
                        let s = if idx < data_c.len() {
                            let v = data_c[idx];
                            idx += 1;
                            v
                        } else {
                            0.0
                        };
                        frame.fill(s);
                    }
                    cur_c.store(idx, Ordering::Relaxed);
                    if idx >= data_c.len() {
                        done_c.store(true, Ordering::Release);
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| AppError::Audio(format!("Failed building f32 output stream: {e}")))?,
        SampleFormat::I16 => device
            .build_output_stream(
                &config,
                move |out: &mut [i16], _| {
                    if cancel_c.load(Ordering::Acquire) {
                        out.fill(0);
                        done_c.store(true, Ordering::Release);
                        return;
                    }
                    let mut idx = cur_c.load(Ordering::Relaxed);
                    for frame in out.chunks_exact_mut(out_channels) {
                        let s = if idx < data_c.len() {
                            let v = (data_c[idx].clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                            idx += 1;
                            v
                        } else {
                            0
                        };
                        frame.fill(s);
                    }
                    cur_c.store(idx, Ordering::Relaxed);
                    if idx >= data_c.len() {
                        done_c.store(true, Ordering::Release);
                    }
                },
                err_fn,
                None,
            )
            .map_err(|e| AppError::Audio(format!("Failed building i16 output stream: {e}")))?,
        other => {
            return Err(AppError::Audio(format!(
                "Unsupported output sample format: {other:?}"
            )))
        }
    };

    stream
        .play()
        .map_err(|e| AppError::Audio(format!("Failed starting TTS playback stream: {e}")))?;

    let max_wait = Duration::from_secs(((total_frames as u64) / (out_rate.max(1) as u64)) + 5);
    let start = Instant::now();
    while !done.load(Ordering::Acquire)
        && !cancel_flag.load(Ordering::Acquire)
        && start.elapsed() < max_wait
    {
        thread::sleep(Duration::from_millis(15));
    }

    // Small tail drain so last hardware buffer finishes cleanly if not cancelled
    if !cancel_flag.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(60));
    }
    drop(stream);
    Ok(())
}

fn tts_worker_loop(
    rx: mpsc::Receiver<TtsCmd>,
    echo_suppressed: Arc<AtomicBool>,
    is_speaking: Arc<AtomicBool>,
    cancel_playback: Arc<AtomicBool>,
) {
    let mut native_engine = match tts::Tts::default() {
        Ok(t) => {
            info!("Initialized native OS TTS engine");
            Some(t)
        }
        Err(e) => {
            warn!("Native OS TTS unavailable on this environment: {e}");
            None
        }
    };

    let http_rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok();
    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_default();

    let mut pending_cooldown_until: Option<Instant> = None;

    loop {
        match rx.recv_timeout(Duration::from_millis(40)) {
            Ok(TtsCmd::StopNow) => {
                while rx.try_recv().is_ok() {}
                if let Some(ref mut tts) = native_engine {
                    let _ = tts.stop();
                }
                is_speaking.store(false, Ordering::Release);
                echo_suppressed.store(false, Ordering::Release);
                pending_cooldown_until = None;
            }
            Ok(TtsCmd::Speak { sentence, opts }) => {
                if cancel_playback.load(Ordering::Acquire) {
                    continue;
                }
                echo_suppressed.store(true, Ordering::Release);
                is_speaking.store(true, Ordering::Release);
                pending_cooldown_until = None;

                let mut spoke_cloud = false;
                if opts.mode == TtsMode::QwenDashScope {
                    if let (Some(ref rt), Some(api_key)) = (
                        &http_rt,
                        SecretStore::get(SecretSlot::QwenApiKey)
                            .or_else(|| SecretStore::get(SecretSlot::TtsApiKey)),
                    ) {
                        match rt.block_on(synthesize_qwen_tts_wav(
                            &http_client,
                            &opts.qwen_tts_base_url,
                            &opts.qwen_tts_model,
                            &opts.qwen_tts_voice,
                            &api_key,
                            &sentence,
                        )) {
                            Ok(wav_bytes) => match decode_wav_to_f32_mono(&wav_bytes) {
                                Ok((pcm, sr)) => {
                                    if let Err(e) =
                                        play_mono_f32_blocking(&pcm, sr, &cancel_playback)
                                    {
                                        warn!("CPAL playback for Qwen TTS failed: {e}");
                                    } else {
                                        spoke_cloud = true;
                                        pending_cooldown_until = Some(
                                            Instant::now()
                                                + Duration::from_millis(opts.cooldown_ms),
                                        );
                                    }
                                }
                                Err(e) => warn!("Failed decoding Qwen TTS WAV: {e}"),
                            },
                            Err(e) => {
                                warn!("Qwen TTS synthesis failed, falling back to native TTS: {e}");
                            }
                        }
                    }
                }

                if !spoke_cloud && !cancel_playback.load(Ordering::Acquire) {
                    if let Some(ref mut tts) = native_engine {
                        let min_r = tts.min_rate();
                        let max_r = tts.max_rate();
                        let norm_r = tts.normal_rate();
                        let target_rate = (norm_r * opts.rate.clamp(0.5, 2.0)).clamp(min_r, max_r);
                        let _ = tts.set_rate(target_rate);

                        if let Err(e) = tts.speak(&sentence, false) {
                            warn!("Native TTS speak failed: {e}");
                        } else {
                            let start = Instant::now();
                            loop {
                                if cancel_playback.load(Ordering::Acquire)
                                    || matches!(rx.try_recv(), Ok(TtsCmd::StopNow))
                                {
                                    while rx.try_recv().is_ok() {}
                                    let _ = tts.stop();
                                    is_speaking.store(false, Ordering::Release);
                                    echo_suppressed.store(false, Ordering::Release);
                                    break;
                                }
                                let still_busy = tts.is_speaking().unwrap_or(false);
                                if !still_busy || start.elapsed() > Duration::from_secs(45) {
                                    pending_cooldown_until = Some(
                                        Instant::now() + Duration::from_millis(opts.cooldown_ms),
                                    );
                                    break;
                                }
                                thread::sleep(Duration::from_millis(30));
                            }
                        }
                    } else {
                        is_speaking.store(false, Ordering::Release);
                        echo_suppressed.store(false, Ordering::Release);
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Some(until) = pending_cooldown_until {
                    if Instant::now() >= until {
                        is_speaking.store(false, Ordering::Release);
                        echo_suppressed.store(false, Ordering::Release);
                        pending_cooldown_until = None;
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::encoder::encode_wav_i16_mono;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn test_sentence_chunker_cn_en_and_markdown_clean() {
        let mut chunker = SentenceChunker::new();
        assert!(chunker.push_delta("**你好").is_empty());
        let s1 = chunker.push_delta("世界**！接下来是第二句。最后尾巴");
        assert_eq!(s1, vec!["你好世界！", "接下来是第二句。"]);
        assert_eq!(chunker.flush(), Some("最后尾巴".to_string()));
    }

    #[tokio::test]
    async fn test_qwen_tts_synthesis_and_wav_decode() {
        let wav = encode_wav_i16_mono(&vec![0.25f32; 2400], 24_000).unwrap();
        let wav_b64 = BASE64.encode(&wav);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("qwen-audio-3.1-tts-flash"));
            assert!(req.contains("longanhuan_v3.1"));

            let body = format!(r#"{{"output":{{"audio":{{"data":"{wav_b64}","url":""}}}}}}"#);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let client = reqwest::Client::new();
        let out_wav = synthesize_qwen_tts_wav(
            &client,
            &format!("http://{addr}"),
            "qwen-audio-3.1-tts-flash",
            "longanhuan_v3.1",
            "sk-ws-test",
            "测试千问语音合成",
        )
        .await
        .unwrap();

        let (pcm, sr) = decode_wav_to_f32_mono(&out_wav).unwrap();
        assert_eq!(sr, 24_000);
        assert_eq!(pcm.len(), 2400);

        let resampled = resample_linear_mono(&pcm, 24_000, 48_000);
        assert_eq!(resampled.len(), 4800);
    }
}
