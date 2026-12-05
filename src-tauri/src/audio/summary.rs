use serde::{Deserialize, Serialize};

/// Number of mono-equivalent frames summarized per WaveformPeak bucket (Audacity-style 256-sample summary).
pub const SUMMARY_WINDOW_FRAMES: usize = 256;

/// Compact waveform peak summary for 60fps zoomable timeline rendering without scanning raw PCM.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaveformPeak {
    pub min: f32,
    pub max: f32,
    pub rms: f32,
}

impl WaveformPeak {
    pub const BYTE_SIZE: usize = 12;

    pub fn to_le_bytes(self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0u8; Self::BYTE_SIZE];
        out[0..4].copy_from_slice(&self.min.to_le_bytes());
        out[4..8].copy_from_slice(&self.max.to_le_bytes());
        out[8..12].copy_from_slice(&self.rms.to_le_bytes());
        out
    }

    pub fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::BYTE_SIZE {
            return None;
        }
        Some(Self {
            min: f32::from_le_bytes(bytes[0..4].try_into().ok()?),
            max: f32::from_le_bytes(bytes[4..8].try_into().ok()?),
            rms: f32::from_le_bytes(bytes[8..12].try_into().ok()?),
        })
    }
}

/// Computes `WaveformPeak` buckets from interleaved f32 samples (downmixing channels on-the-fly).
pub fn compute_peaks_interleaved(samples: &[f32], channels: u16) -> Vec<WaveformPeak> {
    let ch = channels.max(1) as usize;
    let total_frames = samples.len() / ch;
    if total_frames == 0 {
        return Vec::new();
    }

    let mut peaks = Vec::with_capacity((total_frames + SUMMARY_WINDOW_FRAMES - 1) / SUMMARY_WINDOW_FRAMES);
    let mut frame_idx = 0usize;

    while frame_idx < total_frames {
        let end_frame = (frame_idx + SUMMARY_WINDOW_FRAMES).min(total_frames);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum_sq = 0.0f64;
        let count = (end_frame - frame_idx) as f64;

        for f in frame_idx..end_frame {
            let base = f * ch;
            let mono = if ch == 1 {
                samples[base]
            } else {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    acc += samples[base + c];
                }
                acc / ch as f32
            };
            if mono < min_v {
                min_v = mono;
            }
            if mono > max_v {
                max_v = mono;
            }
            sum_sq += (mono as f64) * (mono as f64);
        }

        peaks.push(WaveformPeak {
            min: if min_v.is_finite() { min_v } else { 0.0 },
            max: if max_v.is_finite() { max_v } else { 0.0 },
            rms: (sum_sq / count).sqrt() as f32,
        });
        frame_idx = end_frame;
    }

    peaks
}

pub fn serialize_peaks(peaks: &[WaveformPeak]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(peaks.len() * WaveformPeak::BYTE_SIZE);
    for p in peaks {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    bytes
}

pub fn deserialize_peaks(bytes: &[u8]) -> Vec<WaveformPeak> {
    bytes
        .chunks_exact(WaveformPeak::BYTE_SIZE)
        .filter_map(WaveformPeak::from_le_bytes)
        .collect()
}

/// Downsamples a large sequence of `WaveformPeak` into at most `target_bins` for fast Canvas rendering.
pub fn downsample_peaks(peaks: &[WaveformPeak], target_bins: usize) -> Vec<WaveformPeak> {
    if target_bins == 0 || peaks.len() <= target_bins {
        return peaks.to_vec();
    }
    let mut out = Vec::with_capacity(target_bins);
    let step = peaks.len() as f64 / target_bins as f64;
    for i in 0..target_bins {
        let start = (i as f64 * step).floor() as usize;
        let end = (((i + 1) as f64 * step).ceil() as usize).min(peaks.len()).max(start + 1);
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut sum_sq = 0.0f64;
        for p in &peaks[start..end] {
            if p.min < min_v {
                min_v = p.min;
            }
            if p.max > max_v {
                max_v = p.max;
            }
            sum_sq += (p.rms as f64) * (p.rms as f64);
        }
        let n = (end - start) as f64;
        out.push(WaveformPeak {
            min: min_v,
            max: max_v,
            rms: (sum_sq / n).sqrt() as f32,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_summary_serialize_and_downsample() {
        let samples: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.05).sin() * 0.8)
            .collect();
        let peaks = compute_peaks_interleaved(&samples, 1);
        assert_eq!(peaks.len(), 4);

        let blob = serialize_peaks(&peaks);
        assert_eq!(blob.len(), 4 * WaveformPeak::BYTE_SIZE);
        let restored = deserialize_peaks(&blob);
        assert_eq!(restored, peaks);

        let ds = downsample_peaks(&peaks, 2);
        assert_eq!(ds.len(), 2);
        assert!(ds[0].max <= 0.81 && ds[0].min >= -0.81);
    }
}
