use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Snapshot emitted to UI at 30–60 Hz for real-time audio level meter rendering.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct LevelMeterSnapshot {
    pub peak: f32,
    pub rms: f32,
    pub db_peak: f32,
    pub db_rms: f32,
    pub clipping: bool,
}

/// Lock-free atomic level meter updated directly inside the Real-Time audio callback.
#[derive(Debug)]
pub struct AtomicLevelMeter {
    peak_bits: AtomicU32,
    rms_bits: AtomicU32,
    clipping: AtomicBool,
}

impl Default for AtomicLevelMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl AtomicLevelMeter {
    pub fn new() -> Self {
        Self {
            peak_bits: AtomicU32::new(0.0f32.to_bits()),
            rms_bits: AtomicU32::new(0.0f32.to_bits()),
            clipping: AtomicBool::new(false),
        }
    }

    /// Real-time safe: scans slice using stack variables only, then commits two relaxed atomic stores.
    #[inline]
    pub fn update_f32(&self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f64;
        for &s in samples {
            let abs = s.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (s as f64) * (s as f64);
        }
        let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
        self.peak_bits.store(peak.to_bits(), Ordering::Relaxed);
        self.rms_bits.store(rms.to_bits(), Ordering::Relaxed);
        self.clipping.store(peak >= 0.99, Ordering::Relaxed);
    }

    #[inline]
    pub fn update_i16(&self, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f64;
        for &s in samples {
            let f = s as f32 / 32768.0;
            let abs = f.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (f as f64) * (f as f64);
        }
        let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
        self.peak_bits.store(peak.to_bits(), Ordering::Relaxed);
        self.rms_bits.store(rms.to_bits(), Ordering::Relaxed);
        self.clipping.store(peak >= 0.99, Ordering::Relaxed);
    }

    pub fn reset(&self) {
        self.peak_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        self.rms_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
        self.clipping.store(false, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> LevelMeterSnapshot {
        let peak = f32::from_bits(self.peak_bits.load(Ordering::Relaxed));
        let rms = f32::from_bits(self.rms_bits.load(Ordering::Relaxed));
        let clipping = self.clipping.load(Ordering::Relaxed);
        LevelMeterSnapshot {
            peak,
            rms,
            db_peak: linear_to_db(peak),
            db_rms: linear_to_db(rms),
            clipping,
        }
    }
}

#[inline]
pub fn linear_to_db(val: f32) -> f32 {
    if val <= 1e-6 {
        -120.0
    } else {
        (20.0 * val.log10()).clamp(-120.0, 6.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_meter_peak_and_rms() {
        let meter = AtomicLevelMeter::new();
        let samples = vec![0.5f32, -0.5, 0.5, -0.5];
        meter.update_f32(&samples);
        let snap = meter.snapshot();
        assert!((snap.peak - 0.5).abs() < 1e-5);
        assert!((snap.rms - 0.5).abs() < 1e-5);
        assert!(!snap.clipping);
        assert!((snap.db_peak - (-6.0206)).abs() < 0.05);

        meter.update_f32(&[1.0, -0.2]);
        assert!(meter.snapshot().clipping);
    }
}
