use hound::{SampleFormat, WavSpec, WavWriter};
use serde::Serialize;
use std::io::{Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodedAudioFormat {
    Wav,
    OggOpus,
}

impl EncodedAudioFormat {
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::OggOpus => "audio/ogg",
        }
    }

    pub fn file_extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::OggOpus => "ogg",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodedAudio {
    pub bytes: Vec<u8>,
    pub format: EncodedAudioFormat,
    pub sample_rate: u32,
    pub duration_ms: u64,
}

/// Trims trailing silence samples safely, always keeping at least `min_keep_samples`.
pub fn trim_trailing_samples(samples: &[f32], trim_count: usize, min_keep_samples: usize) -> &[f32] {
    if trim_count == 0 || samples.len() <= min_keep_samples {
        return samples;
    }
    let target_len = samples.len().saturating_sub(trim_count).max(min_keep_samples);
    &samples[..target_len]
}

/// Encodes mono f32 samples into 16-bit PCM WAV bytes in memory (ideal for Whisper / Gemini / GPT-4o Audio).
pub fn encode_wav_i16_mono(samples: &[f32], sample_rate: u32) -> AppResult<Vec<u8>> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(samples.len() * 2 + 64));
    {
        let mut writer = WavWriter::new(&mut cursor, spec)
            .map_err(|e| AppError::Audio(format!("WAV header error: {e}")))?;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let q = (clamped * i16::MAX as f32).round() as i16;
            writer
                .write_sample(q)
                .map_err(|e| AppError::Audio(format!("WAV write error: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| AppError::Audio(format!("WAV finalize error: {e}")))?;
    }
    Ok(cursor.into_inner())
}

/// Encodes audio for AI upload: uses FFmpeg Ogg/Opus (24 kbps, ~10x smaller) when requested and available,
/// seamlessly falling back to lossless 16 kHz 16-bit WAV.
pub fn encode_for_ai(
    samples_16k: &[f32],
    sample_rate: u32,
    prefer_opus: bool,
) -> AppResult<EncodedAudio> {
    let duration_ms = ((samples_16k.len() as u64) * 1000) / (sample_rate.max(1) as u64);
    let wav_bytes = encode_wav_i16_mono(samples_16k, sample_rate)?;

    if prefer_opus {
        if let Ok(opus_bytes) = transcode_wav_to_ogg_opus(&wav_bytes) {
            if !opus_bytes.is_empty() {
                return Ok(EncodedAudio {
                    bytes: opus_bytes,
                    format: EncodedAudioFormat::OggOpus,
                    sample_rate,
                    duration_ms,
                });
            }
        }
    }

    Ok(EncodedAudio {
        bytes: wav_bytes,
        format: EncodedAudioFormat::Wav,
        sample_rate,
        duration_ms,
    })
}

/// Optional FFmpeg pipe transcoding WAV -> Ogg/Opus 24kbps mono for low-bandwidth LLM upload.
fn transcode_wav_to_ogg_opus(wav_bytes: &[u8]) -> AppResult<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            "24k",
            "-vbr",
            "on",
            "-application",
            "voip",
            "-f",
            "ogg",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| AppError::Audio(format!("FFmpeg spawn failed: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(wav_bytes)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(AppError::Audio(format!(
            "FFmpeg opus encode failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    Ok(output.stdout)
}

/// Exports raw interleaved 32-bit float samples from SQLite SampleBlocks to an Audacity-grade WAV file.
pub fn export_wav_file(
    path: &Path,
    interleaved_f32: &[f32],
    sample_rate: u32,
    channels: u16,
    as_float32: bool,
) -> AppResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let spec = if as_float32 {
        WavSpec {
            channels: channels.max(1),
            sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        }
    } else {
        WavSpec {
            channels: channels.max(1),
            sample_rate,
            bits_per_sample: 16,
            sample_format: SampleFormat::Int,
        }
    };

    let mut writer = WavWriter::create(path, spec)
        .map_err(|e| AppError::Audio(format!("Failed to create WAV file: {e}")))?;

    if as_float32 {
        for &s in interleaved_f32 {
            writer
                .write_sample(s)
                .map_err(|e| AppError::Audio(format!("WAV f32 write error: {e}")))?;
        }
    } else {
        for &s in interleaved_f32 {
            let q = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
            writer
                .write_sample(q)
                .map_err(|e| AppError::Audio(format!("WAV i16 write error: {e}")))?;
        }
    }

    writer
        .finalize()
        .map_err(|e| AppError::Audio(format!("WAV file finalize error: {e}")))?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub samples_f32: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Decodes a local audio file into interleaved f32 PCM samples.
/// - Audacity `.aup4` / `.aup3` SQLite projects are decoded natively in pure Rust (`audio::aup`).
/// - Standard WAV files (8/16/24/32-bit PCM or 32-bit Float) are decoded directly in pure Rust via `hound`.
/// - Other formats (MP3, M4A, FLAC, OGG, OPUS, AAC, WMA, WEBM, MP4, etc.) fall back to FFmpeg decoding.
pub fn decode_audio_file_to_pcm(path: &Path) -> AppResult<DecodedAudio> {
    if !path.is_file() {
        return Err(AppError::Audio(format!(
            "音频文件不存在: {}",
            path.display()
        )));
    }

    // Native pure-Rust Audacity 4 (.aup4) / Audacity 3 (.aup3) project decoding
    if crate::audio::aup::is_audacity_project_file(path) {
        return crate::audio::aup::decode_aup_project(path);
    }

    // Fast path: native pure-Rust WAV decoding via hound (preserves original sample rate & channels)
    let is_wav_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav"))
        .unwrap_or(false);

    if is_wav_ext {
        if let Ok(decoded) = decode_wav_native(path) {
            if !decoded.samples_f32.is_empty() {
                return Ok(decoded);
            }
        }
    }

    // Universal fallback: FFmpeg decodes MP3/M4A/FLAC/OGG/OPUS/AAC/WMA/MP4 and non-PCM WAV
    decode_audio_via_ffmpeg(path)
}

fn decode_wav_native(path: &Path) -> AppResult<DecodedAudio> {
    let mut reader = hound::WavReader::open(path)
        .map_err(|e| AppError::Audio(format!("WAV 解析失败: {e}")))?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate.max(1);
    let channels = spec.channels.max(1);

    let samples_f32: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.map_err(|e| AppError::Audio(format!("WAV f32 读取失败: {e}"))))
            .collect::<AppResult<Vec<f32>>>()?,
        SampleFormat::Int => {
            let bits = spec.bits_per_sample.clamp(1, 32);
            let scale = if bits >= 32 {
                (i32::MAX as f64) + 1.0
            } else {
                (1_i64 << (bits - 1)) as f64
            };
            reader
                .samples::<i32>()
                .map(|s| {
                    s.map(|v| ((v as f64) / scale).clamp(-1.0, 1.0) as f32)
                        .map_err(|e| AppError::Audio(format!("WAV PCM 读取失败: {e}")))
                })
                .collect::<AppResult<Vec<f32>>>()?
        }
    };

    if samples_f32.is_empty() {
        return Err(AppError::Audio("导入的 WAV 文件没有任何音频采样".into()));
    }

    Ok(DecodedAudio {
        samples_f32,
        sample_rate,
        channels,
    })
}

fn decode_audio_via_ffmpeg(path: &Path) -> AppResult<DecodedAudio> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
    ])
    .arg(path)
    .args([
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "f32le",
        "pipe:1",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let output = cmd.output().map_err(|e| {
        AppError::Audio(format!(
            "无法调用 FFmpeg 解码该音频格式（{e}）。请安装 FFmpeg 或先转换为 WAV 格式后导入"
        ))
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AppError::Audio(format!(
            "FFmpeg 解码音频失败: {}",
            stderr.trim()
        )));
    }

    if output.stdout.len() < 4 {
        return Err(AppError::Audio("导入的音频文件为空或不包含有效音轨".into()));
    }

    let mut samples_f32 = Vec::with_capacity(output.stdout.len() / 4);
    for chunk in output.stdout.chunks_exact(4) {
        samples_f32.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    Ok(DecodedAudio {
        samples_f32,
        sample_rate: 16_000,
        channels: 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_encode_wav_16k_and_export_file() {
        let samples: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5)
            .collect();
        let encoded = encode_for_ai(&samples, 16_000, false).unwrap();
        assert_eq!(encoded.format, EncodedAudioFormat::Wav);
        assert_eq!(encoded.duration_ms, 1000);
        assert_eq!(&encoded.bytes[0..4], b"RIFF");
        assert!(encoded.bytes.len() > 32_000);

        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("export_test.wav");
        export_wav_file(&out_path, &samples, 16_000, 1, true).unwrap();
        let reader = hound::WavReader::open(&out_path).unwrap();
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().bits_per_sample, 32);

        let decoded = decode_audio_file_to_pcm(&out_path).unwrap();
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.channels, 1);
        assert_eq!(decoded.samples_f32.len(), 16_000);

        let out_i16 = dir.path().join("export_i16.wav");
        export_wav_file(&out_i16, &samples, 16_000, 1, false).unwrap();
        let decoded_i16 = decode_audio_file_to_pcm(&out_i16).unwrap();
        assert_eq!(decoded_i16.sample_rate, 16_000);
        assert_eq!(decoded_i16.samples_f32.len(), 16_000);
    }
}
