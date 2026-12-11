use chrono::{DateTime, Local};
use directories::UserDirs;
use serde::Serialize;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Emitter, Manager, PhysicalSize, Position, Size, State, WebviewWindow};
use tauri_plugin_dialog::DialogExt;

use crate::ai::quick_qa::{QuickQaConfig, QuickQaMatchResult};
use crate::ai::resume::{
    analyze_resume_to_profile, enhance_resume_with_llm, extract_resume_text_from_path,
    ResumeProfile,
};
use crate::ai::secrets::{SecretSlot, SecretStatus, SecretStore};
use crate::ai::skills::{SkillRecord, UpsertSkillInput};
use crate::audio::device::{list_audio_devices, AudioDeviceInfo};
use crate::audio::encoder::{decode_audio_file_to_pcm, export_wav_file};
use crate::audio::engine::{EnginePhase, EngineStatusSnapshot};
use crate::audio::meter::LevelMeterSnapshot;
use crate::audio::playback::PlaybackStateSnapshot;
use crate::audio::summary::WaveformPeak;
use crate::config::{AppConfig, AudioSourceType, TriggerMode};
use crate::error::{AppError, AppResult};
use crate::state::{AppState, OverlayState};
use crate::storage::block_store::{RecoveredRecording, SAMPLE_BLOCK_FLOATS};
use crate::storage::repo::{MessageRecord, NewRecording, RecordingRecord, SessionRecord};

// ==================== M1: Real-time Audio Capture ====================

#[tauri::command]
pub fn list_devices() -> AppResult<Vec<AudioDeviceInfo>> {
    list_audio_devices()
}

#[tauri::command]
pub fn get_engine_status(state: State<'_, AppState>) -> EngineStatusSnapshot {
    state.audio_engine.status_snapshot()
}

#[tauri::command]
pub fn get_level_meter(state: State<'_, AppState>) -> LevelMeterSnapshot {
    state.audio_engine.meter_snapshot()
}

#[tauri::command]
pub fn start_recording(
    state: State<'_, AppState>,
    session_id: String,
) -> AppResult<EngineStatusSnapshot> {
    // M4 Barge-in: starting a new recording immediately interrupts any active AI stream / TTS
    state.ai_pipeline.cancel_active();

    if let Ok(mut active) = state.active_session_id.write() {
        *active = session_id.clone();
    }
    let cfg = state.current_config();
    state.audio_engine.start(session_id, cfg)
}

#[tauri::command]
pub fn stop_recording(state: State<'_, AppState>) -> AppResult<()> {
    state.audio_engine.stop()
}

#[tauri::command]
pub fn abort_recording(state: State<'_, AppState>) -> AppResult<()> {
    state.audio_engine.abort()
}

#[tauri::command]
pub fn force_cut_utterance(state: State<'_, AppState>) -> bool {
    state.audio_engine.force_cut_utterance()
}

#[tauri::command]
pub fn toggle_recording(
    state: State<'_, AppState>,
    session_id: Option<String>,
) -> AppResult<EngineStatusSnapshot> {
    let cur = state.audio_engine.status_snapshot();
    if cur.phase == EnginePhase::Idle {
        let sid = session_id.unwrap_or_else(|| {
            state
                .active_session_id
                .read()
                .map(|s| s.clone())
                .unwrap_or_default()
        });
        state.ai_pipeline.cancel_active();
        let cfg = state.current_config();
        state.audio_engine.start(sid, cfg)
    } else {
        state.audio_engine.stop()?;
        Ok(state.audio_engine.status_snapshot())
    }
}

// ==================== M2: SQLite Storage, Waveform & Export ====================

#[tauri::command]
pub fn list_sessions(state: State<'_, AppState>) -> AppResult<Vec<SessionRecord>> {
    state.repo.list_sessions()
}

#[tauri::command]
pub fn create_session(
    state: State<'_, AppState>,
    title: String,
    system_prompt: Option<String>,
) -> AppResult<SessionRecord> {
    let cfg = state.current_config();
    let prompt = system_prompt.unwrap_or(cfg.system_prompt);
    let mode = serde_json::to_string(&cfg.ai_mode)
        .unwrap_or_else(|_| "\"native_audio\"".into())
        .trim_matches('"')
        .to_string();
    let created = state.repo.create_session(&title, &prompt, &mode)?;
    if let Ok(mut active) = state.active_session_id.write() {
        *active = created.id.clone();
    }
    Ok(created)
}

#[tauri::command]
pub fn rename_session(
    state: State<'_, AppState>,
    session_id: String,
    title: String,
) -> AppResult<()> {
    state.repo.rename_session(&session_id, &title)
}

#[tauri::command]
pub fn delete_session(state: State<'_, AppState>, session_id: String) -> AppResult<()> {
    state.repo.delete_session(&session_id)
}

#[tauri::command]
pub fn list_recordings(
    state: State<'_, AppState>,
    session_id: String,
) -> AppResult<Vec<RecordingRecord>> {
    state.repo.list_recordings(&session_id)
}

#[tauri::command]
pub async fn delete_recording(
    state: State<'_, AppState>,
    recording_id: String,
    reclaim_space: Option<bool>,
) -> AppResult<u64> {
    // Stop playback first if this recording is currently playing
    let cur_pb = state.playback.snapshot();
    if cur_pb.recording_id.as_deref() == Some(recording_id.as_str()) {
        let was_rwp = state.playback.is_recording_while_playing();
        let _ = state.playback.stop();
        if was_rwp && state.audio_engine.status_snapshot().phase != EnginePhase::Idle {
            let _ = state.audio_engine.stop();
        }
    }

    let repo = state.repo.clone();
    let should_vacuum = reclaim_space.unwrap_or(true);
    let rec_id = recording_id.clone();

    tokio::task::spawn_blocking(move || -> AppResult<u64> {
        repo.delete_recording(&rec_id)?;
        if should_vacuum {
            repo.vacuum_storage()
        } else {
            Ok(0)
        }
    })
    .await
    .map_err(|e| AppError::Storage(format!("删除音频任务异常中断: {e}")))?
}

#[tauri::command]
pub fn list_messages(
    state: State<'_, AppState>,
    session_id: String,
) -> AppResult<Vec<MessageRecord>> {
    state.repo.list_messages(&session_id)
}

#[tauri::command]
pub fn get_recording_waveform(
    state: State<'_, AppState>,
    recording_id: String,
    target_bins: Option<usize>,
) -> AppResult<Vec<WaveformPeak>> {
    let bins = target_bins.unwrap_or(400).clamp(16, 4096);
    state.block_store.read_recording_waveform(&recording_id, bins)
}

#[tauri::command]
pub async fn export_recording_wav(
    app: AppHandle,
    state: State<'_, AppState>,
    recording_id: String,
    float32: Option<bool>,
    target_path: Option<String>,
) -> AppResult<Option<String>> {
    let rec = state.repo.get_recording(&recording_id)?;
    let pcm = state.block_store.read_recording_pcm(&recording_id)?;
    if pcm.is_empty() {
        return Err(AppError::Storage("该录音没有可导出的音频块".into()));
    }

    let raw_out_path = if let Some(explicit) = target_path
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        PathBuf::from(explicit)
    } else {
        let cfg = state.current_config();
        let default_name = build_default_export_filename(&recording_id, rec.created_at);
        let initial_dir = resolve_initial_export_dir(cfg.last_export_dir.as_deref(), &state.data_dir);

        let mut dialog = app
            .dialog()
            .file()
            .set_title("选择音频导出位置")
            .set_file_name(&default_name)
            .add_filter("WAV 无损音频", &["wav"])
            .add_filter("所有文件", &["*"]);

        if let Some(dir) = initial_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(main_win) = app.get_webview_window("main") {
            dialog = dialog.set_parent(&main_win);
        }

        let (tx, rx) = tokio::sync::oneshot::channel();
        dialog.save_file(move |picked| {
            let _ = tx.send(picked);
        });

        let Some(picked_file) = rx
            .await
            .map_err(|_| AppError::Audio("文件保存对话框已关闭".into()))?
        else {
            // User clicked Cancel in the OS Save As dialog
            return Ok(None);
        };

        picked_file
            .into_path()
            .map_err(|e| AppError::Audio(format!("无法解析所选保存路径: {e}")))?
    };

    let out_path = ensure_wav_extension(&raw_out_path);
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let write_path = out_path.clone();
    let sample_rate = rec.sample_rate;
    let channels = rec.channels;
    let use_float32 = float32.unwrap_or(false);
    tokio::task::spawn_blocking(move || {
        export_wav_file(&write_path, &pcm, sample_rate, channels, use_float32)
    })
    .await
    .map_err(|e| AppError::Audio(format!("音频导出任务异常中断: {e}")))??;

    // Remember the chosen directory for next export
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let mut cfg = state.current_config();
        cfg.last_export_dir = Some(parent.to_string_lossy().to_string());
        let _ = cfg.save(&state.config_path);
        if let Ok(mut guard) = state.config.write() {
            *guard = cfg;
        }
    }

    Ok(Some(out_path.to_string_lossy().to_string()))
}

fn build_default_export_filename(recording_id: &str, created_at_ms: i64) -> String {
    let short_id = &recording_id[..8.min(recording_id.len())];
    if let Some(dt_utc) = DateTime::from_timestamp_millis(created_at_ms) {
        let local: DateTime<Local> = dt_utc.with_timezone(&Local);
        format!("AudioPilot_{}_{}.wav", local.format("%Y%m%d_%H%M%S"), short_id)
    } else {
        format!("AudioPilot_{}.wav", short_id)
    }
}

fn ensure_wav_extension(path: &Path) -> PathBuf {
    if path.extension().is_none() {
        path.with_extension("wav")
    } else {
        path.to_path_buf()
    }
}

fn resolve_initial_export_dir(last_export_dir: Option<&str>, data_dir: &Path) -> Option<PathBuf> {
    if let Some(saved) = last_export_dir {
        let p = PathBuf::from(saved);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(user_dirs) = UserDirs::new() {
        if let Some(desktop) = user_dirs.desktop_dir() {
            if desktop.is_dir() {
                return Some(desktop.to_path_buf());
            }
        }
        if let Some(docs) = user_dirs.document_dir() {
            if docs.is_dir() {
                return Some(docs.to_path_buf());
            }
        }
        if let Some(audio) = user_dirs.audio_dir() {
            if audio.is_dir() {
                return Some(audio.to_path_buf());
            }
        }
    }
    let fallback = data_dir.join("exports");
    if fallback.is_dir() {
        Some(fallback)
    } else {
        None
    }
}

#[tauri::command]
pub async fn import_audio_file(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    auto_reply: Option<bool>,
    source_path: Option<String>,
) -> AppResult<Option<RecordingRecord>> {
    // Ensure target session exists before opening the file picker
    let _ = state.repo.get_session(&session_id)?;

    let picked_path = if let Some(explicit) = source_path
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        PathBuf::from(explicit)
    } else {
        let cfg = state.current_config();
        let initial_dir = resolve_initial_export_dir(
            cfg.last_import_dir
                .as_deref()
                .or(cfg.last_export_dir.as_deref()),
            &state.data_dir,
        );

        let mut dialog = app
            .dialog()
            .file()
            .set_title("选择要导入的音频或 Audacity 工程文件")
            .add_filter(
                "音频与工程文件",
                &[
                    "wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "wma", "webm", "mp4",
                    "aup4", "aup3",
                ],
            )
            .add_filter("Audacity 工程 (*.aup4, *.aup3)", &["aup4", "aup3"])
            .add_filter("WAV 无损音频", &["wav"])
            .add_filter("所有文件", &["*"]);

        if let Some(dir) = initial_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(main_win) = app.get_webview_window("main") {
            dialog = dialog.set_parent(&main_win);
        }

        let (tx, rx) = tokio::sync::oneshot::channel();
        dialog.pick_file(move |picked| {
            let _ = tx.send(picked);
        });

        let Some(picked_file) = rx
            .await
            .map_err(|_| AppError::Audio("音频选择对话框已关闭".into()))?
        else {
            // User clicked Cancel
            return Ok(None);
        };

        picked_file
            .into_path()
            .map_err(|e| AppError::Audio(format!("无法解析所选音频路径: {e}")))?
    };

    let file_name = picked_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "audio".to_string());

    // Remember the chosen folder for next import
    if let Some(parent) = picked_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let mut cfg = state.current_config();
        cfg.last_import_dir = Some(parent.to_string_lossy().to_string());
        let _ = cfg.save(&state.config_path);
        if let Ok(mut guard) = state.config.write() {
            *guard = cfg;
        }
    }

    // Decode audio off the async executor thread
    let decode_path = picked_path.clone();
    let decoded = tokio::task::spawn_blocking(move || decode_audio_file_to_pcm(&decode_path))
        .await
        .map_err(|e| AppError::Audio(format!("音频解码任务异常中断: {e}")))??;

    // Persist into SQLite recordings + immutable SampleBlocks (with precomputed waveform summary)
    let repo = state.repo.clone();
    let block_store = state.block_store.clone();
    let sid_for_db = session_id.clone();
    let display_name = format!("导入: {file_name}");
    let finished = tokio::task::spawn_blocking(move || {
        persist_imported_audio_blocks(
            &repo,
            &block_store,
            &sid_for_db,
            &display_name,
            &decoded.samples_f32,
            decoded.sample_rate,
            decoded.channels,
        )
    })
    .await
    .map_err(|e| AppError::Storage(format!("写入音频块任务异常中断: {e}")))??;

    let _ = app.emit(
        "audio:recording_completed",
        serde_json::json!({
            "session_id": finished.session_id,
            "recording_id": finished.id,
            "duration_ms": finished.duration_ms.max(0) as u64,
        }),
    );

    let cfg = state.current_config();
    if auto_reply.unwrap_or(false) {
        let pipeline = state.ai_pipeline.clone();
        let ui_tx = state.ai_event_tx.clone();
        let rec_id = finished.id.clone();
        tauri::async_runtime::spawn(async move {
            let _ = pipeline.retry_recording(&rec_id, cfg, ui_tx).await;
        });
    }

    Ok(Some(finished))
}

// ==================== Audio Playback & Play-While-Recording Commands ====================

#[tauri::command]
pub fn get_playback_state(state: State<'_, AppState>) -> PlaybackStateSnapshot {
    state.playback.snapshot()
}

#[tauri::command]
pub async fn play_recording(
    app: AppHandle,
    state: State<'_, AppState>,
    recording_id: String,
    record_while_playing: Option<bool>,
    start_ms: Option<u64>,
) -> AppResult<PlaybackStateSnapshot> {
    let repo = state.repo.clone();
    let block_store = state.block_store.clone();
    let rec_id = recording_id.clone();

    let (rec, pcm) = tokio::task::spawn_blocking(move || -> AppResult<(RecordingRecord, Vec<f32>)> {
        let rec = repo.get_recording(&rec_id)?;
        let pcm = block_store.read_recording_pcm(&rec_id)?;
        if pcm.is_empty() {
            return Err(AppError::Storage("该音频没有可播放的采样块".into()));
        }
        Ok((rec, pcm))
    })
    .await
    .map_err(|e| AppError::Audio(format!("加载音频采样失败: {e}")))??;

    let rwp = record_while_playing.unwrap_or(false);
    if rwp {
        // Silence any active TTS / AI stream so EchoGate is clear before Loopback capture begins
        state.ai_pipeline.cancel_active();
        if state.audio_engine.status_snapshot().phase != EnginePhase::Idle {
            let _ = state.audio_engine.stop();
        }

        let mut loopback_cfg = state.current_config();
        loopback_cfg.source_type = AudioSourceType::Loopback;
        loopback_cfg.input_device_name = None; // default output endpoint matches CPAL playback device
        loopback_cfg.trigger_mode = TriggerMode::Vad;
        loopback_cfg.continuous_vad_after_reply = true;
        loopback_cfg.auto_reply_enabled = true;

        let target_sid = state
            .active_session_id
            .read()
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| s.clone())
            .unwrap_or_else(|| rec.session_id.clone());

        let snap = state.audio_engine.start(target_sid, loopback_cfg)?;
        let _ = app.emit("audio:status", &snap);
    }

    match state.playback.start(
        rec.id,
        rec.device_name,
        pcm,
        rec.sample_rate,
        rec.channels,
        start_ms.unwrap_or(0),
        rwp,
    ) {
        Ok(pb_snap) => Ok(pb_snap),
        Err(e) => {
            if rwp && state.audio_engine.status_snapshot().phase != EnginePhase::Idle {
                let _ = state.audio_engine.abort();
            }
            Err(e)
        }
    }
}

#[tauri::command]
pub fn pause_playback(state: State<'_, AppState>) -> PlaybackStateSnapshot {
    state.playback.pause()
}

#[tauri::command]
pub fn resume_playback(state: State<'_, AppState>) -> PlaybackStateSnapshot {
    state.playback.resume()
}

#[tauri::command]
pub fn seek_playback(state: State<'_, AppState>, position_ms: u64) -> PlaybackStateSnapshot {
    state.playback.seek(position_ms)
}

#[tauri::command]
pub fn set_playback_speed(
    state: State<'_, AppState>,
    speed: f32,
) -> AppResult<PlaybackStateSnapshot> {
    state.playback.set_speed(speed)
}

#[tauri::command]
pub fn set_playback_volume(
    state: State<'_, AppState>,
    volume: f32,
) -> PlaybackStateSnapshot {
    state.playback.set_volume(volume)
}

#[tauri::command]
pub fn stop_playback(
    state: State<'_, AppState>,
    stop_recording_if_linked: Option<bool>,
) -> PlaybackStateSnapshot {
    let was_rwp = state.playback.is_recording_while_playing();
    let snap = state.playback.stop();
    if was_rwp
        && stop_recording_if_linked.unwrap_or(true)
        && state.audio_engine.status_snapshot().phase != EnginePhase::Idle
    {
        let _ = state.audio_engine.stop();
    }
    snap
}

fn persist_imported_audio_blocks(
    repo: &crate::storage::repo::Repository,
    block_store: &crate::storage::block_store::BlockStore,
    session_id: &str,
    device_name: &str,
    samples_f32: &[f32],
    sample_rate: u32,
    channels: u16,
) -> AppResult<RecordingRecord> {
    if samples_f32.is_empty() {
        return Err(AppError::Audio("导入的音频不含有效采样数据".into()));
    }
    let ch = channels.max(1) as usize;
    let rec = repo.create_recording(&NewRecording {
        session_id: session_id.to_string(),
        device_name: device_name.to_string(),
        source_type: "import".to_string(),
        sample_rate: sample_rate.max(1),
        channels: channels.max(1),
        trigger_mode: "import".to_string(),
    })?;

    // Align chunk size to channel frame boundary (~1 MB per SampleBlock)
    let chunk_floats = (SAMPLE_BLOCK_FLOATS / ch).max(1) * ch;
    for (seq, chunk) in samples_f32.chunks(chunk_floats).enumerate() {
        block_store.append_block(&rec.id, seq as i64, chunk, channels.max(1), None)?;
    }

    repo.update_recording_status(&rec.id, "completed")?;
    repo.get_recording(&rec.id)
}

#[tauri::command]
pub fn get_recovered_recordings(state: State<'_, AppState>) -> Vec<RecoveredRecording> {
    state
        .recovered_on_startup
        .read()
        .map(|v| v.clone())
        .unwrap_or_default()
}

// ==================== M3: Config & AI Auto-Reply Retry ====================

#[tauri::command]
pub fn get_config(state: State<'_, AppState>) -> AppConfig {
    state.current_config()
}

#[tauri::command]
pub fn save_config(
    app: AppHandle,
    state: State<'_, AppState>,
    mut new_config: AppConfig,
) -> AppResult<AppConfig> {
    let prev_cfg = state.current_config();
    if new_config.last_export_dir.is_none() {
        new_config.last_export_dir = prev_cfg.last_export_dir.clone();
    }
    if new_config.last_import_dir.is_none() {
        new_config.last_import_dir = prev_cfg.last_import_dir.clone();
    }
    if new_config.overlay_width.is_none() {
        new_config.overlay_width = prev_cfg.overlay_width;
    }
    if new_config.overlay_height.is_none() {
        new_config.overlay_height = prev_cfg.overlay_height;
    }
    new_config.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = new_config.clone();
    }

    // Sync updated system_prompt to active session so DB stays consistent with settings
    if let Ok(active_sid) = state.active_session_id.read() {
        if !active_sid.is_empty() {
            let _ = state
                .repo
                .update_session_system_prompt(&active_sid, &new_config.system_prompt);
        }
    }

    // Apply overlay window flags immediately when settings change (non-blocking via main thread)
    let clamped_opacity = new_config.overlay_opacity.clamp(0.25, 0.95);
    let clamped_scale = new_config.overlay_scale.clamp(0.6, 1.8);
    let scale_changed = (prev_cfg.overlay_scale - clamped_scale).abs() > 0.001;
    let hide_on_capture = new_config.overlay_hide_on_capture;
    let click_through = new_config.overlay_click_through;
    let overlay_enabled = new_config.overlay_enabled;
    let (base_w, base_h) = resolved_overlay_base_size(&new_config);
    let app_for_ov = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            let _ = ov_win.set_content_protected(hide_on_capture);
            let _ = ov_win.set_ignore_cursor_events(click_through);
            if scale_changed {
                resize_overlay_anchored_top_right_on_main(&ov_win, base_w, base_h, clamped_scale);
            }
            if !overlay_enabled {
                let _ = ov_win.hide();
            }
        }
    });
    if let Ok(mut ov) = state.overlay_state.write() {
        ov.enabled = new_config.overlay_enabled;
        ov.hide_on_capture = new_config.overlay_hide_on_capture;
        ov.click_through = new_config.overlay_click_through;
        ov.show_question = new_config.overlay_show_question;
        ov.opacity = clamped_opacity;
        ov.scale = clamped_scale;
        ov.hotkey_toggle_click_through = new_config.hotkey_toggle_click_through.clone();
        if !new_config.overlay_enabled {
            ov.visible = false;
        }
        let _ = app.emit("overlay:state", &*ov);
    }

    Ok(new_config)
}

#[tauri::command]
pub fn apply_qwen_preset(state: State<'_, AppState>) -> AppResult<AppConfig> {
    let mut cfg = state.current_config();
    cfg.apply_qwen_preset();
    cfg.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }
    Ok(cfg)
}

#[tauri::command]
pub fn apply_deepseek_preset(state: State<'_, AppState>) -> AppResult<AppConfig> {
    let mut cfg = state.current_config();
    cfg.apply_deepseek_preset();
    cfg.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }
    Ok(cfg)
}

#[tauri::command]
pub fn apply_offline_preset(state: State<'_, AppState>) -> AppResult<AppConfig> {
    let mut cfg = state.current_config();
    cfg.apply_offline_preset();
    cfg.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }
    Ok(cfg)
}

#[tauri::command]
pub async fn retry_ai_reply(
    state: State<'_, AppState>,
    recording_id: String,
    skip_quick_qa: Option<bool>,
) -> AppResult<()> {
    let cfg = state.current_config();
    let pipeline = state.ai_pipeline.clone();
    let ui_tx = state.ai_event_tx.clone();
    let skip = skip_quick_qa.unwrap_or(false);
    tauri::async_runtime::spawn(async move {
        let _ = pipeline
            .retry_recording_with_options(&recording_id, cfg, ui_tx, skip)
            .await;
    });
    Ok(())
}

// ==================== M4: Barge-in, TTS Control, Keyring Secrets & Offline Health ====================

#[tauri::command]
pub fn cancel_ai_reply(state: State<'_, AppState>) {
    state.ai_pipeline.cancel_active();
}

#[tauri::command]
pub fn stop_tts(state: State<'_, AppState>) {
    state.ai_pipeline.tts().stop_immediately();
}

#[tauri::command]
pub fn get_secret_statuses() -> Vec<SecretStatus> {
    SecretStore::status_all()
}

#[tauri::command]
pub fn set_secret(slot: String, value: String) -> AppResult<SecretStatus> {
    let parsed = SecretSlot::from_name(&slot)
        .ok_or_else(|| AppError::Secret(format!("Unknown secret slot: {slot}")))?;
    SecretStore::set(parsed, &value)?;
    Ok(SecretStore::status_one(parsed))
}

#[tauri::command]
pub fn delete_secret(slot: String) -> AppResult<SecretStatus> {
    let parsed = SecretSlot::from_name(&slot)
        .ok_or_else(|| AppError::Secret(format!("Unknown secret slot: {slot}")))?;
    SecretStore::delete(parsed)?;
    Ok(SecretStore::status_one(parsed))
}

#[derive(Debug, Serialize)]
pub struct LocalServiceHealth {
    pub ollama_reachable: bool,
    pub ollama_models: Vec<String>,
    pub ffmpeg_available: bool,
}

#[tauri::command]
pub async fn check_local_services(state: State<'_, AppState>) -> AppResult<LocalServiceHealth> {
    let cfg = state.current_config();
    let base = cfg
        .llm_base_url
        .trim_end_matches('/')
        .trim_end_matches("/v1");
    let tags_url = format!("{base}/api/tags");

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap_or_default();

    let (ollama_reachable, ollama_models) = match client.get(&tags_url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let mut models = Vec::new();
            if let Ok(json) = resp.json::<serde_json::Value>().await {
                if let Some(arr) = json.get("models").and_then(|m| m.as_array()) {
                    for item in arr {
                        if let Some(name) = item.get("name").and_then(|n| n.as_str()) {
                            models.push(name.to_string());
                        }
                    }
                }
            }
            (true, models)
        }
        _ => (false, Vec::new()),
    };

    let ffmpeg_available = std::process::Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    Ok(LocalServiceHealth {
        ollama_reachable,
        ollama_models,
        ffmpeg_available,
    })
}

// ==================== Desktop Floating Overlay HUD Commands ====================

pub const OVERLAY_DEFAULT_WIDTH: f64 = 720.0;
pub const OVERLAY_DEFAULT_HEIGHT: f64 = 380.0;
pub const OVERLAY_MIN_WIDTH: f64 = 360.0;
pub const OVERLAY_MIN_HEIGHT: f64 = 160.0;
pub const OVERLAY_TOP_MARGIN: f64 = 22.0;

pub fn resolved_overlay_base_size(cfg: &AppConfig) -> (f64, f64) {
    let w = cfg
        .overlay_width
        .unwrap_or(OVERLAY_DEFAULT_WIDTH)
        .clamp(OVERLAY_MIN_WIDTH, 2400.0);
    let h = cfg
        .overlay_height
        .unwrap_or(OVERLAY_DEFAULT_HEIGHT)
        .clamp(OVERLAY_MIN_HEIGHT, 1600.0);
    (w, h)
}

pub fn compute_overlay_top_center_with_width(app: &AppHandle, width_logical: f64) -> (f64, f64) {
    if let Ok(Some(monitor)) = app.primary_monitor() {
        let monitor_scale = monitor.scale_factor();
        let logical_w = monitor.size().width as f64 / monitor_scale;
        let x = ((logical_w - width_logical) / 2.0).max(20.0);
        (x, OVERLAY_TOP_MARGIN)
    } else {
        (320.0, OVERLAY_TOP_MARGIN)
    }
}

pub fn compute_overlay_top_center(app: &AppHandle, scale: f32) -> (f64, f64) {
    let w = OVERLAY_DEFAULT_WIDTH * scale.clamp(0.6, 1.8) as f64;
    compute_overlay_top_center_with_width(app, w)
}

#[derive(Debug, Clone, Serialize)]
pub struct OverlayBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub work_x: f64,
    pub work_y: f64,
    pub work_width: f64,
    pub work_height: f64,
}

#[tauri::command]
pub fn get_overlay_state(state: State<'_, AppState>) -> OverlayState {
    state.current_overlay_state()
}

#[tauri::command]
pub async fn set_overlay_visible(
    app: AppHandle,
    state: State<'_, AppState>,
    visible: bool,
) -> AppResult<OverlayState> {
    let cur_cfg = state.current_config();
    let app_for_ov = app.clone();
    let hide_on_capture = cur_cfg.overlay_hide_on_capture;
    let click_through = cur_cfg.overlay_click_through;
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            if visible {
                let _ = ov_win.set_content_protected(hide_on_capture);
                let _ = ov_win.set_ignore_cursor_events(click_through);
                let _ = ov_win.set_always_on_top(true);
                let _ = ov_win.show();
            } else {
                let _ = ov_win.hide();
            }
        }
    });

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.visible = visible;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);
    Ok(snap)
}

#[tauri::command]
pub async fn set_overlay_hide_on_capture(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> AppResult<OverlayState> {
    let mut cfg = state.current_config();
    cfg.overlay_hide_on_capture = enabled;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }

    let app_for_ov = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            let _ = ov_win.set_content_protected(enabled);
        }
    });

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.hide_on_capture = enabled;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);

    let config_path = state.config_path.clone();
    tokio::task::spawn_blocking(move || {
        let _ = cfg.save(&config_path);
    });
    Ok(snap)
}

#[tauri::command]
pub async fn set_overlay_click_through(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> AppResult<OverlayState> {
    let mut cfg = state.current_config();
    cfg.overlay_click_through = enabled;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }

    let app_for_ov = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            let _ = ov_win.set_ignore_cursor_events(enabled);
        }
    });

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.click_through = enabled;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);

    let config_path = state.config_path.clone();
    tokio::task::spawn_blocking(move || {
        let _ = cfg.save(&config_path);
    });
    Ok(snap)
}

#[tauri::command]
pub async fn set_overlay_scale(
    app: AppHandle,
    state: State<'_, AppState>,
    scale: f32,
) -> AppResult<OverlayState> {
    let clamped = (scale.clamp(0.6, 1.8) * 10.0).round() / 10.0;
    let mut cfg = state.current_config();
    cfg.overlay_scale = clamped;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }

    // Schedule Tauri's native set_position + set_size asynchronously on the Win32/tao main thread:
    // - Never blocks WebView2 IPC (zero reentrancy deadlock!)
    // - Always invokes tao/wry WebView2 controller.SetBounds so DOM 100% matches window size 1:1
    //   with zero edge clipping and zero missing header buttons.
    let (base_w, base_h) = resolved_overlay_base_size(&cfg);
    let app_for_ov = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            resize_overlay_anchored_top_right_on_main(&ov_win, base_w, base_h, clamped);
        }
    });

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.scale = clamped;
        ov.maximized = false;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);

    // Persist config asynchronously so disk I/O never stalls rapid zoom gestures
    let config_path = state.config_path.clone();
    tokio::task::spawn_blocking(move || {
        let _ = cfg.save(&config_path);
    });

    Ok(snap)
}

#[tauri::command]
pub async fn set_overlay_maximized(
    app: AppHandle,
    state: State<'_, AppState>,
    maximized: bool,
) -> AppResult<OverlayState> {
    let cur_cfg = state.current_config();
    let scale = cur_cfg.overlay_scale.clamp(0.6, 1.8);
    let (base_w, base_h) = resolved_overlay_base_size(&cur_cfg);
    let prev_rect_arc = std::sync::Arc::clone(&state.overlay_prev_rect);
    let app_for_ov = app.clone();

    let _ = app.run_on_main_thread(move || {
        let Some(ov_win) = app_for_ov.get_webview_window("overlay") else {
            return;
        };

        if maximized {
            // Save pre-maximize physical rect so Restore returns to the exact previous position & size
            if let (Ok(pos), Ok(size)) = (ov_win.outer_position(), ov_win.outer_size()) {
                if let Ok(mut guard) = prev_rect_arc.lock() {
                    *guard = Some((pos.x, pos.y, size.width, size.height));
                }
            }

            if let Ok(Some(mon)) = ov_win
                .current_monitor()
                .or_else(|_| app_for_ov.primary_monitor())
            {
                let wa = mon.work_area();
                let _ = ov_win.set_position(Position::Physical(wa.position));
                let _ = ov_win.set_size(Size::Physical(wa.size));
            }
        } else {
            let saved = prev_rect_arc.lock().ok().and_then(|mut g| g.take());
            if let Some((x, y, w, h)) = saved {
                let _ = ov_win.set_size(Size::Physical(PhysicalSize::new(w, h)));
                let _ = ov_win.set_position(Position::Physical(tauri::PhysicalPosition::new(x, y)));
            } else {
                let sf = ov_win.scale_factor().unwrap_or(1.0);
                let w = (base_w * scale as f64 * sf).round().max(120.0) as u32;
                let h = (base_h * scale as f64 * sf).round().max(80.0) as u32;
                let (lx, ly) = compute_overlay_top_center_with_width(&app_for_ov, base_w * scale as f64);
                let _ = ov_win.set_size(Size::Physical(PhysicalSize::new(w, h)));
                let _ = ov_win.set_position(Position::Logical(tauri::LogicalPosition::new(lx, ly)));
            }
        }
    });

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.maximized = maximized;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);
    Ok(snap)
}

/// Computes the new top-left window coordinate so the **top-right corner** stays fixed:
/// - Enlarging expands toward the LEFT and BOTTOM.
/// - Shrinking contracts back toward the top-right corner.
pub fn compute_top_right_anchored_position(
    old_x: i32,
    old_y: i32,
    old_w: u32,
    new_w: u32,
) -> (i32, i32) {
    let right_edge = old_x as i64 + old_w as i64;
    let new_x = (right_edge - new_w as i64) as i32;
    (new_x, old_y)
}

/// Must be called on the main UI thread (via `app.run_on_main_thread`).
/// Uses Tauri's native window APIs so WebView2's inner viewport bounds stay 100% synced.
fn resize_overlay_anchored_top_right_on_main(
    ov_win: &WebviewWindow,
    base_w: f64,
    base_h: f64,
    clamped_scale: f32,
) {
    let sf = ov_win.scale_factor().unwrap_or(1.0);
    let new_w_phys = (base_w * clamped_scale as f64 * sf)
        .round()
        .max(OVERLAY_MIN_WIDTH * sf) as u32;
    let new_h_phys = (base_h * clamped_scale as f64 * sf)
        .round()
        .max(OVERLAY_MIN_HEIGHT * sf) as u32;
    let new_size = Size::Physical(PhysicalSize::new(new_w_phys, new_h_phys));

    if let (Ok(old_pos), Ok(old_size)) = (ov_win.outer_position(), ov_win.outer_size()) {
        let (mut new_x, mut new_y) =
            compute_top_right_anchored_position(old_pos.x, old_pos.y, old_size.width, new_w_phys);

        // Keep window cleanly inside the current monitor bounds so header buttons are never off-screen
        if let Ok(Some(mon)) = ov_win.current_monitor() {
            let mon_pos = mon.position();
            let mon_size = mon.size();
            let min_x = mon_pos.x;
            let max_x = mon_pos.x + mon_size.width as i32 - new_w_phys as i32;
            if max_x >= min_x {
                new_x = new_x.clamp(min_x, max_x);
            } else {
                new_x = min_x;
            }
            new_y = new_y.max(mon_pos.y);
        }

        let new_pos = Position::Physical(tauri::PhysicalPosition::new(new_x, new_y));
        if new_w_phys >= old_size.width {
            let _ = ov_win.set_position(new_pos);
            let _ = ov_win.set_size(new_size);
        } else {
            let _ = ov_win.set_size(new_size);
            let _ = ov_win.set_position(new_pos);
        }
    } else {
        let _ = ov_win.set_size(new_size);
    }
}

#[tauri::command]
pub async fn set_overlay_show_question(
    app: AppHandle,
    state: State<'_, AppState>,
    enabled: bool,
) -> AppResult<OverlayState> {
    let mut cfg = state.current_config();
    cfg.overlay_show_question = enabled;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.show_question = enabled;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);

    let config_path = state.config_path.clone();
    tokio::task::spawn_blocking(move || {
        let _ = cfg.save(&config_path);
    });

    Ok(snap)
}

#[tauri::command]
pub async fn set_overlay_opacity(
    app: AppHandle,
    state: State<'_, AppState>,
    opacity: f32,
) -> AppResult<OverlayState> {
    let clamped = (opacity.clamp(0.25, 0.95) * 20.0).round() / 20.0;
    let mut cfg = state.current_config();
    cfg.overlay_opacity = clamped;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }

    let snap = {
        let mut ov = state.overlay_state.write().unwrap();
        ov.opacity = clamped;
        ov.clone()
    };
    let _ = app.emit("overlay:state", &snap);

    let config_path = state.config_path.clone();
    tokio::task::spawn_blocking(move || {
        let _ = cfg.save(&config_path);
    });

    Ok(snap)
}

/// Returns current floating overlay window bounds and current monitor work area in logical DIPs
/// (matching Chromium `MouseEvent.screenX` / `screenY` 1:1 on all DPI scaling factors).
#[tauri::command]
pub async fn get_overlay_bounds(app: AppHandle) -> AppResult<OverlayBounds> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let app_for_ov = app.clone();
    app.run_on_main_thread(move || {
        let res = (|| {
            let ov_win = app_for_ov
                .get_webview_window("overlay")
                .ok_or_else(|| AppError::Config("未找到浮窗窗口".into()))?;
            let sf = ov_win.scale_factor().unwrap_or(1.0).max(0.5);
            let pos = ov_win
                .outer_position()
                .map_err(|e| AppError::Config(format!("获取浮窗位置失败: {e}")))?;
            let size = ov_win
                .outer_size()
                .map_err(|e| AppError::Config(format!("获取浮窗尺寸失败: {e}")))?;
            let (work_x, work_y, work_width, work_height) = if let Ok(Some(mon)) = ov_win
                .current_monitor()
                .or_else(|_| app_for_ov.primary_monitor())
            {
                let wa = mon.work_area();
                (
                    wa.position.x as f64 / sf,
                    wa.position.y as f64 / sf,
                    wa.size.width as f64 / sf,
                    wa.size.height as f64 / sf,
                )
            } else {
                (0.0, 0.0, 1920.0, 1080.0)
            };
            Ok(OverlayBounds {
                x: pos.x as f64 / sf,
                y: pos.y as f64 / sf,
                width: size.width as f64 / sf,
                height: size.height as f64 / sf,
                work_x,
                work_y,
                work_width,
                work_height,
            })
        })();
        let _ = tx.send(res);
    })
    .map_err(|e| AppError::Config(format!("调度主线程失败: {e}")))?;

    rx.await
        .map_err(|_| AppError::Config("获取浮窗边界被取消".into()))?
}

/// Applies custom drag-resized overlay bounds (logical DIPs) asynchronously on the main UI thread
/// without enabling native `WS_THICKFRAME` (zero transparent border artifacts, zero WebView2 deadlock).
#[tauri::command]
pub async fn set_overlay_bounds(
    app: AppHandle,
    state: State<'_, AppState>,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    persist: Option<bool>,
) -> AppResult<()> {
    let clamped_w = width.clamp(OVERLAY_MIN_WIDTH, 3200.0);
    let clamped_h = height.clamp(OVERLAY_MIN_HEIGHT, 2000.0);
    let app_for_ov = app.clone();

    let _ = app.run_on_main_thread(move || {
        let Some(ov_win) = app_for_ov.get_webview_window("overlay") else {
            return;
        };
        let sf = ov_win.scale_factor().unwrap_or(1.0).max(0.5);
        let new_w_phys = (clamped_w * sf).round().max(OVERLAY_MIN_WIDTH * sf) as u32;
        let new_h_phys = (clamped_h * sf).round().max(OVERLAY_MIN_HEIGHT * sf) as u32;
        let mut new_x_phys = (x * sf).round() as i32;
        let mut new_y_phys = (y * sf).round() as i32;

        if let Ok(Some(mon)) = ov_win
            .current_monitor()
            .or_else(|_| app_for_ov.primary_monitor())
        {
            let wa = mon.work_area();
            let max_x = wa.position.x + wa.size.width as i32 - 80;
            let min_x = wa.position.x - new_w_phys as i32 + 80;
            let max_y = wa.position.y + wa.size.height as i32 - 60;
            new_x_phys = new_x_phys.clamp(min_x, max_x);
            new_y_phys = new_y_phys.clamp(wa.position.y, max_y);
        }

        let new_size = Size::Physical(PhysicalSize::new(new_w_phys, new_h_phys));
        let new_pos = Position::Physical(tauri::PhysicalPosition::new(new_x_phys, new_y_phys));

        if let (Ok(old_pos), Ok(old_size)) = (ov_win.outer_position(), ov_win.outer_size()) {
            let pos_changed =
                (old_pos.x - new_x_phys).abs() > 1 || (old_pos.y - new_y_phys).abs() > 1;
            if !pos_changed {
                let _ = ov_win.set_size(new_size);
            } else if new_w_phys >= old_size.width || new_h_phys >= old_size.height {
                let _ = ov_win.set_position(new_pos);
                let _ = ov_win.set_size(new_size);
            } else {
                let _ = ov_win.set_size(new_size);
                let _ = ov_win.set_position(new_pos);
            }
        } else {
            let _ = ov_win.set_position(new_pos);
            let _ = ov_win.set_size(new_size);
        }
    });

    if persist.unwrap_or(false) {
        let mut cfg = state.current_config();
        let cur_scale = cfg.overlay_scale.clamp(0.6, 1.8) as f64;
        cfg.overlay_width = Some((clamped_w / cur_scale).round().clamp(OVERLAY_MIN_WIDTH, 2400.0));
        cfg.overlay_height = Some((clamped_h / cur_scale).round().clamp(OVERLAY_MIN_HEIGHT, 1600.0));
        if let Ok(mut guard) = state.config.write() {
            *guard = cfg.clone();
        }
        if let Ok(mut ov) = state.overlay_state.write() {
            if ov.maximized {
                ov.maximized = false;
                let _ = app.emit("overlay:state", &*ov);
            }
        }
        let config_path = state.config_path.clone();
        tokio::task::spawn_blocking(move || {
            let _ = cfg.save(&config_path);
        });
    }

    Ok(())
}

#[tauri::command]
pub async fn reset_overlay_position(app: AppHandle, state: State<'_, AppState>) -> AppResult<()> {
    let cur_cfg = state.current_config();
    let scale = cur_cfg.overlay_scale.clamp(0.6, 1.8);
    let (base_w, _) = resolved_overlay_base_size(&cur_cfg);
    let app_for_ov = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ov_win) = app_for_ov.get_webview_window("overlay") {
            let (x, y) = compute_overlay_top_center_with_width(&app_for_ov, base_w * scale as f64);
            let _ = ov_win.set_position(Position::Logical(tauri::LogicalPosition::new(x, y)));
        }
    });
    Ok(())
}

// ==================== Skills (SKILL.md) Management Commands ====================

#[tauri::command]
pub fn get_skills_dir(state: State<'_, AppState>) -> String {
    state.skill_store.root_dir().to_string_lossy().to_string()
}

#[tauri::command]
pub fn list_skills(state: State<'_, AppState>) -> AppResult<Vec<SkillRecord>> {
    let cfg = state.current_config();
    state.skill_store.list_skills(&cfg.active_skill_ids)
}

#[tauri::command]
pub fn toggle_skill(
    state: State<'_, AppState>,
    skill_id: String,
    enabled: bool,
) -> AppResult<Vec<SkillRecord>> {
    let mut cfg = state.current_config();
    cfg.active_skill_ids.retain(|id| id != &skill_id);
    if enabled {
        cfg.active_skill_ids.push(skill_id);
    }
    cfg.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }
    state.skill_store.list_skills(&cfg.active_skill_ids)
}

#[tauri::command]
pub fn save_skill(
    state: State<'_, AppState>,
    input: UpsertSkillInput,
    enable_now: Option<bool>,
) -> AppResult<Vec<SkillRecord>> {
    let saved = state.skill_store.upsert_skill(&input)?;
    let mut cfg = state.current_config();
    if enable_now.unwrap_or(false) && !cfg.active_skill_ids.iter().any(|id| id == &saved.id) {
        cfg.active_skill_ids.push(saved.id);
        cfg.save(&state.config_path)?;
        if let Ok(mut guard) = state.config.write() {
            *guard = cfg.clone();
        }
    }
    state.skill_store.list_skills(&cfg.active_skill_ids)
}

#[tauri::command]
pub fn delete_skill(state: State<'_, AppState>, skill_id: String) -> AppResult<Vec<SkillRecord>> {
    state.skill_store.delete_skill(&skill_id)?;
    let mut cfg = state.current_config();
    cfg.active_skill_ids.retain(|id| id != &skill_id);
    cfg.save(&state.config_path)?;
    if let Ok(mut guard) = state.config.write() {
        *guard = cfg.clone();
    }
    state.skill_store.list_skills(&cfg.active_skill_ids)
}

// ==================== Resume Upload, Profile Generation & DeepSeek Enhancement ====================

#[tauri::command]
pub fn get_resume_profile(state: State<'_, AppState>) -> ResumeProfile {
    state.resume_store.get()
}

#[tauri::command]
pub fn save_resume_profile(
    state: State<'_, AppState>,
    profile: ResumeProfile,
) -> AppResult<ResumeProfile> {
    state.resume_store.save(profile)
}

#[tauri::command]
pub async fn upload_resume_file(
    app: AppHandle,
    state: State<'_, AppState>,
    source_path: Option<String>,
) -> AppResult<Option<ResumeProfile>> {
    let picked_path = if let Some(explicit) = source_path
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        PathBuf::from(explicit)
    } else {
        let cfg = state.current_config();
        let initial_dir = resolve_initial_export_dir(
            cfg.last_import_dir
                .as_deref()
                .or(cfg.last_export_dir.as_deref()),
            &state.data_dir,
        );

        let mut dialog = app
            .dialog()
            .file()
            .set_title("选择要上传的个人简历文件（PDF / Word / TXT）")
            .add_filter("简历文档", &["pdf", "docx", "doc", "txt", "md"])
            .add_filter("PDF 文档 (*.pdf)", &["pdf"])
            .add_filter("Word 文档 (*.docx, *.doc)", &["docx", "doc"])
            .add_filter("所有文件", &["*"]);

        if let Some(dir) = initial_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(main_win) = app.get_webview_window("main") {
            dialog = dialog.set_parent(&main_win);
        }

        let (tx, rx) = tokio::sync::oneshot::channel();
        dialog.pick_file(move |picked| {
            let _ = tx.send(picked);
        });

        let Some(picked_file) = rx
            .await
            .map_err(|_| AppError::Config("简历选择对话框已关闭".into()))?
        else {
            return Ok(None);
        };

        picked_file
            .into_path()
            .map_err(|e| AppError::Config(format!("无法解析简历文件路径: {e}")))?
    };

    let file_name = picked_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "resume".to_string());

    let parse_path = picked_path.clone();
    let extracted_text =
        tokio::task::spawn_blocking(move || extract_resume_text_from_path(&parse_path))
            .await
            .map_err(|e| AppError::Config(format!("简历解析任务异常中断: {e}")))??;

    let mut cur = state.resume_store.get();
    cur.source_file_name = Some(file_name);
    cur.raw_text = extracted_text;
    let saved = state.resume_store.save(cur)?;
    Ok(Some(saved))
}

#[tauri::command]
pub async fn analyze_resume_profile(
    state: State<'_, AppState>,
    provider_choice: Option<String>,
    raw_text: Option<String>,
    target_role: Option<String>,
    target_jd: Option<String>,
) -> AppResult<ResumeProfile> {
    let mut cur = state.resume_store.get();
    if let Some(text) = raw_text {
        cur.raw_text = text;
    }
    if let Some(role) = target_role {
        cur.target_role = role;
    }
    if let Some(jd) = target_jd {
        cur.target_jd = jd;
    }

    let cfg = state.current_config();
    let provider = provider_choice.unwrap_or_else(|| "auto".to_string());
    let (profile_md, model_label) = analyze_resume_to_profile(
        state.ai_pipeline.http_client(),
        &cfg,
        &provider,
        &cur.raw_text,
        &cur.target_role,
        &cur.target_jd,
    )
    .await?;

    cur.profile_markdown = profile_md;
    cur.enabled_in_prompt = true;
    cur.last_model_used = Some(model_label);
    state.resume_store.save(cur)
}

#[tauri::command]
pub async fn enhance_resume_content(
    state: State<'_, AppState>,
    provider_choice: Option<String>,
    raw_text: Option<String>,
    target_role: Option<String>,
    target_jd: Option<String>,
    extra_instructions: Option<String>,
) -> AppResult<ResumeProfile> {
    let mut cur = state.resume_store.get();
    if let Some(text) = raw_text {
        cur.raw_text = text;
    }
    if let Some(role) = target_role {
        cur.target_role = role;
    }
    if let Some(jd) = target_jd {
        cur.target_jd = jd;
    }

    let cfg = state.current_config();
    let provider = provider_choice.unwrap_or_else(|| "auto".to_string());
    let extra = extra_instructions.unwrap_or_default();
    let (enhanced_md, model_label) = enhance_resume_with_llm(
        state.ai_pipeline.http_client(),
        &cfg,
        &provider,
        &cur.raw_text,
        &cur.target_role,
        &cur.target_jd,
        &extra,
    )
    .await?;

    cur.enhanced_markdown = enhanced_md;
    cur.last_model_used = Some(model_label);
    state.resume_store.save(cur)
}

#[tauri::command]
pub async fn export_enhanced_resume(
    app: AppHandle,
    state: State<'_, AppState>,
    content: Option<String>,
) -> AppResult<Option<String>> {
    let cur = state.resume_store.get();
    let body = content
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(cur.enhanced_markdown);
    if body.trim().is_empty() {
        return Err(AppError::Config("当前没有可导出的完善版简历内容".into()));
    }

    let cfg = state.current_config();
    let initial_dir = resolve_initial_export_dir(cfg.last_export_dir.as_deref(), &state.data_dir);
    let default_name = format!(
        "AudioPilot_完善版简历_{}.md",
        Local::now().format("%Y%m%d_%H%M%S")
    );

    let mut dialog = app
        .dialog()
        .file()
        .set_title("选择完善版简历保存位置")
        .set_file_name(&default_name)
        .add_filter("Markdown 文档 (*.md)", &["md"])
        .add_filter("纯文本 (*.txt)", &["txt"])
        .add_filter("所有文件", &["*"]);

    if let Some(dir) = initial_dir {
        dialog = dialog.set_directory(dir);
    }
    if let Some(main_win) = app.get_webview_window("main") {
        dialog = dialog.set_parent(&main_win);
    }

    let (tx, rx) = tokio::sync::oneshot::channel();
    dialog.save_file(move |picked| {
        let _ = tx.send(picked);
    });

    let Some(picked_file) = rx
        .await
        .map_err(|_| AppError::Config("保存对话框已关闭".into()))?
    else {
        return Ok(None);
    };

    let raw_path = picked_file
        .into_path()
        .map_err(|e| AppError::Config(format!("无效的保存路径: {e}")))?;
    let out_path = if raw_path.extension().is_none() {
        raw_path.with_extension("md")
    } else {
        raw_path
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&out_path, body)?;

    Ok(Some(out_path.to_string_lossy().to_string()))
}

// ==================== Fixed Q&A (Quick Q&A Auto-Match + Instant Shortcut Trigger) ====================

#[tauri::command]
pub fn get_quick_qa_config(state: State<'_, AppState>) -> QuickQaConfig {
    state.quick_qa_store.snapshot()
}

#[tauri::command]
pub async fn save_quick_qa_config(
    app: AppHandle,
    state: State<'_, AppState>,
    config: QuickQaConfig,
) -> AppResult<QuickQaConfig> {
    let saved = state.quick_qa_store.save(config)?;

    // Push updated quick buttons to floating Overlay HUD & notify Main Window immediately
    let buttons = state.quick_qa_store.quick_buttons();
    if let Ok(mut ov) = state.overlay_state.write() {
        ov.quick_buttons = buttons;
        let _ = app.emit("overlay:state", &*ov);
    }
    let _ = app.emit("quick_qa:updated", &saved);

    // Dynamically re-register global hotkeys on a blocking worker thread so saving returns
    // immediately and never blocks or re-enters WebView2's IPC main-thread callback.
    let app_for_hotkeys = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        if let Some(st) = app_for_hotkeys.try_state::<AppState>() {
            crate::sync_quick_qa_hotkeys(&app_for_hotkeys, &st);
        }
    });

    Ok(saved)
}

#[tauri::command]
pub fn test_quick_qa_match(
    state: State<'_, AppState>,
    question: String,
) -> Option<QuickQaMatchResult> {
    let cfg = state.quick_qa_store.snapshot();
    crate::ai::quick_qa::match_quick_qa_rules(&cfg.rules, &question)
}

#[tauri::command]
pub async fn trigger_quick_qa(
    state: State<'_, AppState>,
    rule_id: String,
) -> AppResult<()> {
    let rule = state
        .quick_qa_store
        .get_rule(&rule_id)
        .ok_or_else(|| AppError::Config(format!("未找到固定问答规则: {rule_id}")))?;
    if rule.answer.trim().is_empty() {
        return Err(AppError::Config("该固定问答规则尚未填写预设回答内容".into()));
    }

    let sid = state
        .active_session_id
        .read()
        .map(|s| s.clone())
        .unwrap_or_default();
    let cfg = state.current_config();
    let pipeline = state.ai_pipeline.clone();
    let ui_tx = state.ai_event_tx.clone();
    tauri::async_runtime::spawn(async move {
        let _ = pipeline.trigger_quick_qa(&sid, rule, cfg, ui_tx).await;
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_filename_and_extension_helpers() {
        let name = build_default_export_filename("abcdef1234567890", 1_764_842_880_000);
        assert!(name.starts_with("AudioPilot_"));
        assert!(name.ends_with("_abcdef12.wav"));

        assert_eq!(
            ensure_wav_extension(Path::new("C:/Exports/my_clip")),
            PathBuf::from("C:/Exports/my_clip.wav")
        );
        assert_eq!(
            ensure_wav_extension(Path::new("C:/Exports/my_clip.wav")),
            PathBuf::from("C:/Exports/my_clip.wav")
        );
        assert_eq!(
            ensure_wav_extension(Path::new("C:/Exports/my_clip.WAV")),
            PathBuf::from("C:/Exports/my_clip.WAV")
        );
    }

    #[test]
    fn test_resolve_initial_export_dir_prefers_existing_saved_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let saved = tmp.path().join("custom_exports");
        std::fs::create_dir_all(&saved).unwrap();

        let resolved = resolve_initial_export_dir(saved.to_str(), tmp.path());
        assert_eq!(resolved, Some(saved));
    }

    #[test]
    fn test_top_right_anchored_overlay_resize_expands_left_and_down() {
        // Initial window: x=800, y=14, w=640 -> top-right corner is (1440, 14)
        let (x_enlarged, y_enlarged) = compute_top_right_anchored_position(800, 14, 640, 768);
        assert_eq!(x_enlarged, 672); // expanded 128px to the left
        assert_eq!(x_enlarged + 768, 1440); // right edge stays fixed at 1440
        assert_eq!(y_enlarged, 14); // top edge stays fixed -> height grows downward

        // Shrinking back to 640 returns to exact original (800, 14)
        let (x_shrunk, y_shrunk) = compute_top_right_anchored_position(x_enlarged, y_enlarged, 768, 640);
        assert_eq!((x_shrunk, y_shrunk), (800, 14));
    }

    #[test]
    fn test_persist_imported_audio_blocks_and_waveform() {
        let tmp = tempfile::tempdir().unwrap();
        let db = crate::storage::db::Database::open(&tmp.path().join("import_test.db")).unwrap();
        let repo = crate::storage::repo::Repository::new(db.clone());
        let block_store = crate::storage::block_store::BlockStore::new(db);
        let session = repo.create_session("导入测试", "sys", "qwen").unwrap();

        let samples = vec![0.25_f32; 16_000]; // 1 second mono @ 16kHz
        let rec = persist_imported_audio_blocks(
            &repo,
            &block_store,
            &session.id,
            "导入: demo.wav",
            &samples,
            16_000,
            1,
        )
        .unwrap();

        assert_eq!(rec.source_type, "import");
        assert_eq!(rec.status, "completed");
        assert_eq!(rec.duration_ms, 1000);
        assert_eq!(block_store.read_recording_pcm(&rec.id).unwrap().len(), 16_000);
        assert!(!block_store.read_recording_waveform(&rec.id, 64).unwrap().is_empty());

        // Deleting imported recording cascades its sample_blocks and supports vacuum
        repo.delete_recording(&rec.id).unwrap();
        assert!(repo.get_recording(&rec.id).is_err());
        assert!(block_store.read_recording_pcm(&rec.id).unwrap().is_empty());
        let db_size = repo.vacuum_storage().unwrap();
        assert!(db_size > 0);
    }
}
