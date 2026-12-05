use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Telemetry counters shared lock-free between Real-Time producer and background consumer.
#[derive(Debug, Default)]
pub struct RingBufferStats {
    overruns: AtomicU64,
    samples_written: AtomicU64,
    samples_read: AtomicU64,
    capacity: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RingBufferMetrics {
    pub capacity_samples: usize,
    pub overrun_count: u64,
    pub samples_written: u64,
    pub samples_read: u64,
}

impl RingBufferStats {
    fn new(capacity: usize) -> Self {
        Self {
            overruns: AtomicU64::new(0),
            samples_written: AtomicU64::new(0),
            samples_read: AtomicU64::new(0),
            capacity,
        }
    }

    pub fn snapshot(&self) -> RingBufferMetrics {
        RingBufferMetrics {
            capacity_samples: self.capacity,
            overrun_count: self.overruns.load(Ordering::Relaxed),
            samples_written: self.samples_written.load(Ordering::Relaxed),
            samples_read: self.samples_read.load(Ordering::Relaxed),
        }
    }

    pub fn overrun_count(&self) -> u64 {
        self.overruns.load(Ordering::Relaxed)
    }
}

/// Real-time safe producer handle (owned exclusively by CPAL audio callback thread).
/// Guarantees zero heap allocation and zero mutex contention.
pub struct AudioRingProducer {
    inner: HeapProd<f32>,
    stats: Arc<RingBufferStats>,
}

impl AudioRingProducer {
    /// Pushes interleaved 32-bit float PCM samples into the lock-free SPSC ring.
    /// If the ring buffer is full, excess samples are dropped and `overruns` is incremented
    /// instead of blocking the real-time audio thread.
    #[inline]
    pub fn push_slice(&mut self, samples: &[f32]) -> usize {
        let written = self.inner.push_slice(samples);
        self.stats
            .samples_written
            .fetch_add(written as u64, Ordering::Relaxed);
        if written < samples.len() {
            self.stats.overruns.fetch_add(1, Ordering::Relaxed);
        }
        written
    }

    /// Converts i16 hardware samples to normalized f32 without heap allocation and pushes them.
    #[inline]
    pub fn push_i16_slice(&mut self, samples: &[i16]) -> usize {
        let mut stack_buf = [0.0f32; 512];
        let mut total_written = 0;
        for chunk in samples.chunks(stack_buf.len()) {
            for (dst, &src) in stack_buf.iter_mut().zip(chunk.iter()) {
                *dst = src as f32 / 32768.0;
            }
            total_written += self.push_slice(&stack_buf[..chunk.len()]);
        }
        total_written
    }

    /// Converts u16 unsigned hardware samples to normalized f32 without heap allocation and pushes them.
    #[inline]
    pub fn push_u16_slice(&mut self, samples: &[u16]) -> usize {
        let mut stack_buf = [0.0f32; 512];
        let mut total_written = 0;
        for chunk in samples.chunks(stack_buf.len()) {
            for (dst, &src) in stack_buf.iter_mut().zip(chunk.iter()) {
                *dst = (src as f32 / 32768.0) - 1.0;
            }
            total_written += self.push_slice(&stack_buf[..chunk.len()]);
        }
        total_written
    }
}

/// Consumer handle owned exclusively by the background AudioThread.
pub struct AudioRingConsumer {
    inner: HeapCons<f32>,
    stats: Arc<RingBufferStats>,
}

impl AudioRingConsumer {
    #[inline]
    pub fn pop_slice(&mut self, dst: &mut [f32]) -> usize {
        let read = self.inner.pop_slice(dst);
        self.stats
            .samples_read
            .fetch_add(read as u64, Ordering::Relaxed);
        read
    }

    /// Drains all currently queued samples into `out`.
    pub fn drain_into(&mut self, out: &mut Vec<f32>) -> usize {
        let available = self.inner.occupied_len();
        if available == 0 {
            return 0;
        }
        let start = out.len();
        out.resize(start + available, 0.0);
        let read = self.inner.pop_slice(&mut out[start..]);
        out.truncate(start + read);
        self.stats
            .samples_read
            .fetch_add(read as u64, Ordering::Relaxed);
        read
    }

    pub fn occupied_len(&self) -> usize {
        self.inner.occupied_len()
    }
}

/// Creates a lock-free SPSC audio ring buffer sized for `duration_secs` of audio (rounded up to power of 2).
pub fn create_audio_ring_buffer(
    sample_rate: u32,
    channels: u16,
    duration_secs: usize,
) -> (AudioRingProducer, AudioRingConsumer, Arc<RingBufferStats>) {
    let raw_cap = (sample_rate as usize)
        .saturating_mul(channels.max(1) as usize)
        .saturating_mul(duration_secs.max(1))
        .max(4096);
    let capacity = raw_cap.next_power_of_two();
    let rb = HeapRb::<f32>::new(capacity);
    let (prod, cons) = rb.split();
    let stats = Arc::new(RingBufferStats::new(capacity));
    (
        AudioRingProducer {
            inner: prod,
            stats: Arc::clone(&stats),
        },
        AudioRingConsumer {
            inner: cons,
            stats: Arc::clone(&stats),
        },
        stats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_spsc_basic_roundtrip_and_overrun() {
        let (mut prod, mut cons, stats) = create_audio_ring_buffer(1024, 1, 1);
        assert!(stats.snapshot().capacity_samples >= 4096);

        let input: Vec<f32> = (0..500).map(|i| i as f32 / 500.0).collect();
        assert_eq!(prod.push_slice(&input), 500);
        assert_eq!(stats.overrun_count(), 0);

        let mut out = Vec::new();
        assert_eq!(cons.drain_into(&mut out), 500);
        assert_eq!(out, input);

        // Force overrun by filling past capacity without consuming
        let huge = vec![0.25f32; stats.snapshot().capacity_samples + 100];
        let written = prod.push_slice(&huge);
        assert_eq!(written, stats.snapshot().capacity_samples);
        assert_eq!(stats.overrun_count(), 1);
    }

    #[test]
    fn test_spsc_concurrent_streaming_zero_loss() {
        let (mut prod, mut cons, stats) = create_audio_ring_buffer(48_000, 1, 4);
        let total_samples = 200_000usize;
        let chunk = 512usize;

        let producer_handle = thread::spawn(move || {
            let mut sent = 0usize;
            while sent < total_samples {
                let n = chunk.min(total_samples - sent);
                let data: Vec<f32> = (sent..sent + n).map(|i| (i % 1024) as f32 / 1024.0).collect();
                let mut offset = 0;
                while offset < data.len() {
                    let w = prod.push_slice(&data[offset..]);
                    offset += w;
                    if w == 0 {
                        thread::yield_now();
                    }
                }
                sent += n;
            }
        });

        let mut received = Vec::with_capacity(total_samples);
        while received.len() < total_samples {
            if cons.drain_into(&mut received) == 0 {
                thread::yield_now();
            }
        }
        producer_handle.join().unwrap();

        assert_eq!(received.len(), total_samples);
        for (i, &v) in received.iter().enumerate() {
            let expected = (i % 1024) as f32 / 1024.0;
            assert!((v - expected).abs() < 1e-6);
        }
        assert_eq!(stats.snapshot().samples_read as usize, total_samples);
    }
}
