use rubato::{FftFixedIn, Resampler};

use crate::error::{AppError, AppResult};

/// High-quality streaming resampler (pure-Rust Rubato FFT equivalent to Audacity's libsoxr).
/// Converts arbitrary hardware sample rate & channel count into 16 kHz mono f32 for VAD & AI.
pub struct MonoResampler {
    in_rate: u32,
    out_rate: u32,
    channels: u16,
    chunk_size_in: usize,
    resampler: Option<FftFixedIn<f32>>,
    staging: Vec<f32>,
}

impl MonoResampler {
    pub fn new(in_rate: u32, out_rate: u32, channels: u16) -> AppResult<Self> {
        if in_rate == 0 || out_rate == 0 {
            return Err(AppError::Audio(format!(
                "Invalid sample rates: in={}, out={}",
                in_rate, out_rate
            )));
        }

        let chunk_size_in = 1024usize;
        let resampler = if in_rate == out_rate {
            None
        } else {
            let r = FftFixedIn::<f32>::new(
                in_rate as usize,
                out_rate as usize,
                chunk_size_in,
                2,
                1,
            )
            .map_err(|e| AppError::Audio(format!("Failed to initialize resampler: {e}")))?;
            Some(r)
        };

        Ok(Self {
            in_rate,
            out_rate,
            channels: channels.max(1),
            chunk_size_in,
            resampler,
            staging: Vec::with_capacity(chunk_size_in * 2),
        })
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Feeds interleaved hardware PCM samples and appends resampled mono samples to `out`.
    pub fn process_interleaved(&mut self, interleaved: &[f32], out: &mut Vec<f32>) -> AppResult<()> {
        let ch = self.channels as usize;
        if interleaved.len() < ch {
            return Ok(());
        }

        if ch == 1 {
            self.staging.extend_from_slice(interleaved);
        } else {
            let frames = interleaved.len() / ch;
            self.staging.reserve(frames);
            for frame in interleaved.chunks_exact(ch) {
                let mut sum = 0.0f32;
                for &s in frame {
                    sum += s;
                }
                self.staging.push(sum / ch as f32);
            }
        }

        if self.resampler.is_none() {
            out.extend_from_slice(&self.staging);
            self.staging.clear();
            return Ok(());
        }

        let resampler = self.resampler.as_mut().unwrap();
        while self.staging.len() >= self.chunk_size_in {
            let block: Vec<f32> = self.staging.drain(..self.chunk_size_in).collect();
            let input_frames = vec![block];
            let resampled = resampler
                .process(&input_frames, None)
                .map_err(|e| AppError::Audio(format!("Resample process error: {e}")))?;
            if let Some(mono) = resampled.first() {
                out.extend_from_slice(mono);
            }
        }

        Ok(())
    }

    /// Flushes any remaining partial input frames at the end of a recording.
    pub fn flush(&mut self, out: &mut Vec<f32>) -> AppResult<()> {
        if self.staging.is_empty() {
            return Ok(());
        }
        if self.resampler.is_none() {
            out.extend_from_slice(&self.staging);
            self.staging.clear();
            return Ok(());
        }

        let valid_in = self.staging.len();
        let expected_out = ((valid_in as f64) * (self.out_rate as f64) / (self.in_rate as f64)).round() as usize;
        self.staging.resize(self.chunk_size_in, 0.0);
        let block: Vec<f32> = self.staging.drain(..self.chunk_size_in).collect();
        let resampler = self.resampler.as_mut().unwrap();
        let resampled = resampler
            .process(&[block], None)
            .map_err(|e| AppError::Audio(format!("Resample flush error: {e}")))?;
        if let Some(mono) = resampled.first() {
            let take = expected_out.min(mono.len());
            out.extend_from_slice(&mono[..take]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn test_resample_48k_stereo_to_16k_mono() {
        let mut rs = MonoResampler::new(48_000, 16_000, 2).unwrap();
        let duration_sec = 1.0f32;
        let frames = (48_000.0 * duration_sec) as usize;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = (2.0 * PI * 440.0 * (i as f32) / 48_000.0).sin() * 0.6;
            interleaved.push(s);
            interleaved.push(s);
        }

        let mut out = Vec::new();
        for chunk in interleaved.chunks(1024) {
            rs.process_interleaved(chunk, &mut out).unwrap();
        }
        rs.flush(&mut out).unwrap();

        // Expected ~16,000 samples (allow small FFT filter latency tolerance)
        assert!(
            (out.len() as isize - 16_000).abs() < 600,
            "Unexpected resampled len: {}",
            out.len()
        );
        let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!((peak - 0.6).abs() < 0.08, "Unexpected peak: {}", peak);
    }

    #[test]
    fn test_passthrough_16k_mono() {
        let mut rs = MonoResampler::new(16_000, 16_000, 1).unwrap();
        let src = vec![0.1, -0.2, 0.3, -0.4];
        let mut out = Vec::new();
        rs.process_interleaved(&src, &mut out).unwrap();
        assert_eq!(out, src);
    }
}
