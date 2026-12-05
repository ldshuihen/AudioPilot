use rusqlite::params;
use serde::Serialize;

use crate::audio::summary::{
    compute_peaks_interleaved, deserialize_peaks, downsample_peaks, serialize_peaks, WaveformPeak,
};
use crate::error::{AppError, AppResult};
use crate::storage::db::Database;

/// ~1 MB per immutable SampleBlock (262,144 f32 samples = 1,048,576 bytes, Audacity .aup3 style).
pub const SAMPLE_BLOCK_FLOATS: usize = 262_144;

#[derive(Debug, Clone, Serialize)]
pub struct RecoveredRecording {
    pub id: String,
    pub session_id: String,
    pub duration_ms: i64,
    pub total_samples: i64,
}

#[derive(Debug, Clone)]
pub struct BlockStore {
    db: Database,
}

impl BlockStore {
    pub fn new(db: Database) -> Self {
        Self { db }
    }

    /// Appends an immutable SampleBlock (raw f32 little-endian PCM + waveform summary) atomically.
    pub fn append_block(
        &self,
        recording_id: &str,
        seq_no: i64,
        interleaved_f32: &[f32],
        channels: u16,
        precomputed_peaks: Option<&[WaveformPeak]>,
    ) -> AppResult<Vec<WaveformPeak>> {
        if interleaved_f32.is_empty() {
            return Ok(Vec::new());
        }

        let ch = channels.max(1) as usize;
        let num_frames = (interleaved_f32.len() / ch) as i64;

        let computed_owned;
        let peaks = match precomputed_peaks {
            Some(p) => p,
            None => {
                computed_owned = compute_peaks_interleaved(interleaved_f32, channels);
                &computed_owned
            }
        };

        let mut pcm_blob = Vec::with_capacity(interleaved_f32.len() * 4);
        for &s in interleaved_f32 {
            pcm_blob.extend_from_slice(&s.to_le_bytes());
        }
        let summary_blob = serialize_peaks(peaks);

        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "INSERT INTO sample_blocks (recording_id, seq_no, num_samples, pcm_blob, summary_blob)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                params![recording_id, seq_no, num_frames, pcm_blob, summary_blob],
            )?;
            tx.execute(
                "UPDATE recordings
                 SET total_samples = total_samples + ?1,
                     duration_ms = CAST(((total_samples + ?1) * 1000) / MAX(sample_rate, 1) AS INTEGER)
                 WHERE id = ?2",
                params![num_frames, recording_id],
            )?;
            tx.commit()?;
            Ok(())
        })?;

        Ok(peaks.to_vec())
    }

    /// Reads all raw interleaved f32 PCM samples for a recording in block order (for WAV export / AI retry).
    pub fn read_recording_pcm(&self, recording_id: &str) -> AppResult<Vec<f32>> {
        self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT pcm_blob FROM sample_blocks WHERE recording_id = ?1 ORDER BY seq_no ASC",
            )?;
            let rows = stmt.query_map(params![recording_id], |row| row.get::<_, Vec<u8>>(0))?;
            let mut out = Vec::new();
            for r in rows {
                let blob = r?;
                out.reserve(blob.len() / 4);
                for chunk in blob.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            Ok(out)
        })
    }

    /// Reads precomputed waveform peaks (summary_blob only — zero raw PCM scan) and downsamples to `target_bins`.
    pub fn read_recording_waveform(
        &self,
        recording_id: &str,
        target_bins: usize,
    ) -> AppResult<Vec<WaveformPeak>> {
        self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT summary_blob FROM sample_blocks WHERE recording_id = ?1 ORDER BY seq_no ASC",
            )?;
            let rows = stmt.query_map(params![recording_id], |row| row.get::<_, Vec<u8>>(0))?;
            let mut all_peaks = Vec::new();
            for r in rows {
                let blob = r?;
                all_peaks.extend(deserialize_peaks(&blob));
            }
            Ok(downsample_peaks(&all_peaks, target_bins))
        })
    }

    /// Crash recovery (Audacity style): scans recordings left in 'recording' status after sudden power loss/kill,
    /// recalculates total_samples/duration from persisted SampleBlocks, and marks them 'recovered'.
    pub fn recover_unclosed_recordings(&self) -> AppResult<Vec<RecoveredRecording>> {
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            let mut unclosed = Vec::new();
            {
                let mut stmt = tx.prepare(
                    "SELECT r.id, r.session_id, r.sample_rate, COALESCE(SUM(b.num_samples), 0)
                     FROM recordings r
                     LEFT JOIN sample_blocks b ON b.recording_id = r.id
                     WHERE r.status = 'recording'
                     GROUP BY r.id",
                )?;
                let rows = stmt.query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, i64>(3)?,
                    ))
                })?;
                for r in rows {
                    unclosed.push(r?);
                }
            }

            let mut recovered = Vec::new();
            for (id, session_id, sample_rate, total_samples) in unclosed {
                if total_samples == 0 {
                    tx.execute(
                        "UPDATE recordings SET status = 'aborted', total_samples = 0, duration_ms = 0 WHERE id = ?1",
                        params![id],
                    )?;
                } else {
                    let duration_ms = (total_samples * 1000) / sample_rate.max(1);
                    tx.execute(
                        "UPDATE recordings SET status = 'recovered', total_samples = ?1, duration_ms = ?2 WHERE id = ?3",
                        params![total_samples, duration_ms, id],
                    )?;
                    recovered.push(RecoveredRecording {
                        id,
                        session_id,
                        duration_ms,
                        total_samples,
                    });
                }
            }
            tx.commit()?;
            Ok(recovered)
        })
    }

    pub fn block_count(&self, recording_id: &str) -> AppResult<i64> {
        self.db.with_conn(|conn| {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sample_blocks WHERE recording_id = ?1",
                    params![recording_id],
                    |r| r.get(0),
                )
                .map_err(AppError::from)?;
            Ok(count)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::repo::{NewRecording, Repository};

    #[test]
    fn test_block_store_append_read_waveform_and_crash_recovery() {
        let db = Database::open_in_memory().unwrap();
        let repo = Repository::new(db.clone());
        let store = BlockStore::new(db.clone());

        let session = repo.create_session("Test Session", "", "native_audio").unwrap();
        let rec = repo
            .create_recording(&NewRecording {
                session_id: session.id.clone(),
                device_name: "Test Mic".into(),
                source_type: "mic".into(),
                sample_rate: 48_000,
                channels: 1,
                trigger_mode: "manual".into(),
            })
            .unwrap();

        // Append two blocks (simulating live recording)
        let block0: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.01).sin() * 0.7).collect();
        let block1: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.02).cos() * 0.5).collect();
        store.append_block(&rec.id, 0, &block0, 1, None).unwrap();
        store.append_block(&rec.id, 1, &block1, 1, None).unwrap();

        assert_eq!(store.block_count(&rec.id).unwrap(), 2);

        // Simulate abrupt crash (status stayed 'recording') and restart recovery
        let recovered = store.recover_unclosed_recordings().unwrap();
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].id, rec.id);
        assert_eq!(recovered[0].total_samples, 9600);
        assert_eq!(recovered[0].duration_ms, 200);

        // Verify raw PCM roundtrip
        let pcm = store.read_recording_pcm(&rec.id).unwrap();
        assert_eq!(pcm.len(), 9600);
        assert!((pcm[100] - block0[100]).abs() < 1e-6);

        // Verify waveform summary fast path
        let wf = store.read_recording_waveform(&rec.id, 16).unwrap();
        assert_eq!(wf.len(), 16);
    }
}
