use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{AppError, AppResult};
use crate::storage::db::Database;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub title: String,
    pub system_prompt: String,
    pub ai_mode: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordingRecord {
    pub id: String,
    pub session_id: String,
    pub device_name: String,
    pub source_type: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub sample_format: String,
    pub total_samples: i64,
    pub duration_ms: i64,
    pub trigger_mode: String,
    pub status: String,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct NewRecording {
    pub session_id: String,
    pub device_name: String,
    pub source_type: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub trigger_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MessageRecord {
    pub id: String,
    pub session_id: String,
    pub recording_id: Option<String>,
    pub role: String,
    pub transcript: Option<String>,
    pub content: String,
    pub model_name: Option<String>,
    pub ttft_ms: Option<i64>,
    pub total_ms: Option<i64>,
    pub prompt_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub status: String,
    pub error_message: Option<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone)]
pub struct Repository {
    db: Database,
}

impl Repository {
    pub fn new(db: Database) -> Self {
        Self { db }
    }

    pub fn ensure_default_session(&self, system_prompt: &str, ai_mode: &str) -> AppResult<SessionRecord> {
        let existing = self.list_sessions()?;
        if let Some(first) = existing.into_iter().next() {
            return Ok(first);
        }
        self.create_session("默认对话", system_prompt, ai_mode)
    }

    pub fn create_session(
        &self,
        title: &str,
        system_prompt: &str,
        ai_mode: &str,
    ) -> AppResult<SessionRecord> {
        let now = Utc::now().timestamp_millis();
        let id = Uuid::now_v7().to_string();
        let rec = SessionRecord {
            id: id.clone(),
            title: title.to_string(),
            system_prompt: system_prompt.to_string(),
            ai_mode: ai_mode.to_string(),
            created_at: now,
            updated_at: now,
        };
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO sessions (id, title, system_prompt, ai_mode, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    rec.id,
                    rec.title,
                    rec.system_prompt,
                    rec.ai_mode,
                    rec.created_at,
                    rec.updated_at
                ],
            )?;
            Ok(())
        })?;
        Ok(rec)
    }

    pub fn list_sessions(&self) -> AppResult<Vec<SessionRecord>> {
        self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title, system_prompt, ai_mode, created_at, updated_at
                 FROM sessions ORDER BY updated_at DESC",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(SessionRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    system_prompt: r.get(2)?,
                    ai_mode: r.get(3)?,
                    created_at: r.get(4)?,
                    updated_at: r.get(5)?,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    pub fn get_session(&self, session_id: &str) -> AppResult<SessionRecord> {
        self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT id, title, system_prompt, ai_mode, created_at, updated_at
                 FROM sessions WHERE id = ?1",
                params![session_id],
                |r| {
                    Ok(SessionRecord {
                        id: r.get(0)?,
                        title: r.get(1)?,
                        system_prompt: r.get(2)?,
                        ai_mode: r.get(3)?,
                        created_at: r.get(4)?,
                        updated_at: r.get(5)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| AppError::NotFound(format!("Session {session_id}")))
        })
    }

    pub fn delete_session(&self, session_id: &str) -> AppResult<()> {
        self.db.with_conn(|conn| {
            conn.execute("DELETE FROM sessions WHERE id = ?1", params![session_id])?;
            Ok(())
        })
    }

    pub fn rename_session(&self, session_id: &str, title: &str) -> AppResult<()> {
        let now = Utc::now().timestamp_millis();
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE sessions SET title = ?1, updated_at = ?2 WHERE id = ?3",
                params![title, now, session_id],
            )?;
            Ok(())
        })
    }

    pub fn update_session_system_prompt(
        &self,
        session_id: &str,
        system_prompt: &str,
    ) -> AppResult<()> {
        let now = Utc::now().timestamp_millis();
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE sessions SET system_prompt = ?1, updated_at = ?2 WHERE id = ?3",
                params![system_prompt, now, session_id],
            )?;
            Ok(())
        })
    }

    pub fn create_recording(&self, input: &NewRecording) -> AppResult<RecordingRecord> {
        let now = Utc::now().timestamp_millis();
        let id = Uuid::now_v7().to_string();
        let rec = RecordingRecord {
            id: id.clone(),
            session_id: input.session_id.clone(),
            device_name: input.device_name.clone(),
            source_type: input.source_type.clone(),
            sample_rate: input.sample_rate,
            channels: input.channels,
            sample_format: "f32le".to_string(),
            total_samples: 0,
            duration_ms: 0,
            trigger_mode: input.trigger_mode.clone(),
            status: "recording".to_string(),
            created_at: now,
        };
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO recordings
                 (id, session_id, device_name, source_type, sample_rate, channels, sample_format,
                  total_samples, duration_ms, trigger_mode, status, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 0, 0, ?8, 'recording', ?9)",
                params![
                    rec.id,
                    rec.session_id,
                    rec.device_name,
                    rec.source_type,
                    rec.sample_rate,
                    rec.channels,
                    rec.sample_format,
                    rec.trigger_mode,
                    rec.created_at
                ],
            )?;
            conn.execute(
                "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
                params![now, rec.session_id],
            )?;
            Ok(())
        })?;
        Ok(rec)
    }

    pub fn update_recording_status(&self, recording_id: &str, status: &str) -> AppResult<()> {
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE recordings SET status = ?1 WHERE id = ?2",
                params![status, recording_id],
            )?;
            Ok(())
        })
    }

    /// Deletes a recording row (cascading all its `sample_blocks` and unlinking `messages`).
    pub fn delete_recording(&self, recording_id: &str) -> AppResult<()> {
        self.db.with_conn(|conn| {
            conn.execute("DELETE FROM recordings WHERE id = ?1", params![recording_id])?;
            Ok(())
        })
    }

    /// Reclaims freed SQLite disk space after deleting large imported audio blocks.
    /// Returns the resulting database file size in bytes (0 for in-memory DB).
    pub fn vacuum_storage(&self) -> AppResult<u64> {
        let db_path = self.db.path().to_path_buf();
        self.db.with_conn(|conn| {
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            conn.execute_batch("VACUUM;")?;
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            Ok(())
        })?;
        let size = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
        Ok(size)
    }

    pub fn get_recording(&self, recording_id: &str) -> AppResult<RecordingRecord> {
        self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT id, session_id, device_name, source_type, sample_rate, channels, sample_format,
                        total_samples, duration_ms, trigger_mode, status, created_at
                 FROM recordings WHERE id = ?1",
                params![recording_id],
                |r| {
                    Ok(RecordingRecord {
                        id: r.get(0)?,
                        session_id: r.get(1)?,
                        device_name: r.get(2)?,
                        source_type: r.get(3)?,
                        sample_rate: r.get(4)?,
                        channels: r.get(5)?,
                        sample_format: r.get(6)?,
                        total_samples: r.get(7)?,
                        duration_ms: r.get(8)?,
                        trigger_mode: r.get(9)?,
                        status: r.get(10)?,
                        created_at: r.get(11)?,
                    })
                },
            )
            .optional()?
            .ok_or_else(|| AppError::NotFound(format!("Recording {recording_id}")))
        })
    }

    pub fn list_recordings(&self, session_id: &str) -> AppResult<Vec<RecordingRecord>> {
        self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, session_id, device_name, source_type, sample_rate, channels, sample_format,
                        total_samples, duration_ms, trigger_mode, status, created_at
                 FROM recordings WHERE session_id = ?1 ORDER BY created_at DESC",
            )?;
            let rows = stmt.query_map(params![session_id], |r| {
                Ok(RecordingRecord {
                    id: r.get(0)?,
                    session_id: r.get(1)?,
                    device_name: r.get(2)?,
                    source_type: r.get(3)?,
                    sample_rate: r.get(4)?,
                    channels: r.get(5)?,
                    sample_format: r.get(6)?,
                    total_samples: r.get(7)?,
                    duration_ms: r.get(8)?,
                    trigger_mode: r.get(9)?,
                    status: r.get(10)?,
                    created_at: r.get(11)?,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    pub fn insert_message(
        &self,
        session_id: &str,
        recording_id: Option<&str>,
        role: &str,
        transcript: Option<&str>,
        content: &str,
        model_name: Option<&str>,
        status: &str,
    ) -> AppResult<MessageRecord> {
        let now = Utc::now().timestamp_millis();
        let id = Uuid::now_v7().to_string();
        let rec = MessageRecord {
            id: id.clone(),
            session_id: session_id.to_string(),
            recording_id: recording_id.map(|s| s.to_string()),
            role: role.to_string(),
            transcript: transcript.map(|s| s.to_string()),
            content: content.to_string(),
            model_name: model_name.map(|s| s.to_string()),
            ttft_ms: None,
            total_ms: None,
            prompt_tokens: None,
            output_tokens: None,
            status: status.to_string(),
            error_message: None,
            created_at: now,
        };
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO messages
                 (id, session_id, recording_id, role, transcript, content, model_name, status, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    rec.id,
                    rec.session_id,
                    rec.recording_id,
                    rec.role,
                    rec.transcript,
                    rec.content,
                    rec.model_name,
                    rec.status,
                    rec.created_at
                ],
            )?;
            conn.execute(
                "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
                params![now, session_id],
            )?;
            Ok(())
        })?;
        Ok(rec)
    }

    pub fn update_message_model_name(&self, message_id: &str, model_name: &str) -> AppResult<()> {
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE messages SET model_name = ?1 WHERE id = ?2",
                params![model_name, message_id],
            )?;
            Ok(())
        })
    }

    pub fn finalize_message(
        &self,
        message_id: &str,
        content: &str,
        transcript: Option<&str>,
        status: &str,
        ttft_ms: Option<i64>,
        total_ms: Option<i64>,
        prompt_tokens: Option<i64>,
        output_tokens: Option<i64>,
        error_message: Option<&str>,
    ) -> AppResult<()> {
        self.db.with_conn(|conn| {
            conn.execute(
                "UPDATE messages
                 SET content = ?1,
                     transcript = COALESCE(?2, transcript),
                     status = ?3,
                     ttft_ms = COALESCE(?4, ttft_ms),
                     total_ms = COALESCE(?5, total_ms),
                     prompt_tokens = COALESCE(?6, prompt_tokens),
                     output_tokens = COALESCE(?7, output_tokens),
                     error_message = ?8
                 WHERE id = ?9",
                params![
                    content,
                    transcript,
                    status,
                    ttft_ms,
                    total_ms,
                    prompt_tokens,
                    output_tokens,
                    error_message,
                    message_id
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_messages(&self, session_id: &str) -> AppResult<Vec<MessageRecord>> {
        self.db.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, session_id, recording_id, role, transcript, content, model_name,
                        ttft_ms, total_ms, prompt_tokens, output_tokens, status, error_message, created_at
                 FROM messages WHERE session_id = ?1 ORDER BY created_at ASC",
            )?;
            let rows = stmt.query_map(params![session_id], |r| {
                Ok(MessageRecord {
                    id: r.get(0)?,
                    session_id: r.get(1)?,
                    recording_id: r.get(2)?,
                    role: r.get(3)?,
                    transcript: r.get(4)?,
                    content: r.get(5)?,
                    model_name: r.get(6)?,
                    ttft_ms: r.get(7)?,
                    total_ms: r.get(8)?,
                    prompt_tokens: r.get(9)?,
                    output_tokens: r.get(10)?,
                    status: r.get(11)?,
                    error_message: r.get(12)?,
                    created_at: r.get(13)?,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    /// Deletes previous messages and older recordings in the session while preserving `keep_recording_id`
    /// so the current recording remains intact for playback, WAV export, and retry.
    pub fn clear_previous_turn_for_session(
        &self,
        session_id: &str,
        keep_recording_id: &str,
    ) -> AppResult<()> {
        self.db.with_conn(|conn| {
            let tx = conn.transaction()?;
            tx.execute(
                "DELETE FROM messages WHERE session_id = ?1",
                params![session_id],
            )?;
            tx.execute(
                "DELETE FROM recordings WHERE session_id = ?1 AND id != ?2 AND source_type != 'import'",
                params![session_id, keep_recording_id],
            )?;
            tx.commit()?;
            Ok(())
        })
    }

    /// Loads recent completed user/assistant turns for multi-turn LLM context window.
    pub fn recent_history(&self, session_id: &str, max_messages: usize) -> AppResult<Vec<(String, String)>> {
        let all = self.list_messages(session_id)?;
        let filtered: Vec<(String, String)> = all
            .into_iter()
            .filter(|m| (m.role == "user" || m.role == "assistant") && m.status == "done" && !m.content.trim().is_empty())
            .map(|m| {
                let text = if m.role == "user" {
                    m.transcript.unwrap_or(m.content)
                } else {
                    m.content
                };
                (m.role, text)
            })
            .collect();
        let skip = filtered.len().saturating_sub(max_messages);
        Ok(filtered.into_iter().skip(skip).collect())
    }
}
