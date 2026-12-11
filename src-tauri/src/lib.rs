pub mod ai;
pub mod audio;
pub mod commands;
pub mod config;
pub mod error;
pub mod state;
pub mod storage;

use tauri::{Emitter, Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
use tracing::{info, warn};

use crate::audio::engine::EnginePhase;
use crate::commands::{
    compute_overlay_top_center_with_width, resolved_overlay_base_size,
};
use crate::state::AppState;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "audiopilot_lib=info,info".into()),
        )
        .try_init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, shortcut, event| {
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }
                    let Some(state) = app.try_state::<AppState>() else {
                        return;
                    };

                    let cfg = state.current_config();
                    let click_through_str =
                        normalize_click_through_hotkey(&cfg.hotkey_toggle_click_through);
                    let click_through_shortcut = click_through_str.parse::<Shortcut>().ok();
                    let force_cut_str = normalize_force_cut_hotkey(&cfg.hotkey_force_cut);
                    let force_cut_shortcut = force_cut_str.parse::<Shortcut>().ok();

                    // Global hotkey 1: Ctrl+Shift+P toggles Overlay click-through on/off
                    if click_through_shortcut.as_ref() == Some(shortcut) {
                        let next = !cfg.overlay_click_through;
                        let mut updated = cfg;
                        updated.overlay_click_through = next;
                        updated.hotkey_toggle_click_through = click_through_str.clone();
                        let _ = updated.save(&state.config_path);
                        if let Ok(mut guard) = state.config.write() {
                            *guard = updated;
                        }
                        if let Some(ov_win) = app.get_webview_window("overlay") {
                            let _ = ov_win.set_ignore_cursor_events(next);
                        }
                        if let Ok(mut ov) = state.overlay_state.write() {
                            ov.click_through = next;
                            ov.hotkey_toggle_click_through = click_through_str.clone();
                            let _ = app.emit("overlay:state", &*ov);
                        }
                        info!(
                            "Toggled overlay click-through via '{}' -> {}",
                            click_through_str, next
                        );
                        return;
                    }

                    // Global hotkey 2: Alt+Shift+S manually cuts current utterance & sends to AI immediately
                    if force_cut_shortcut.as_ref() == Some(shortcut) {
                        let triggered = state.audio_engine.force_cut_utterance();
                        info!(
                            "Global force-cut shortcut '{}' pressed (triggered={})",
                            force_cut_str, triggered
                        );
                        return;
                    }

                    // Global hotkey 3: Fixed Quick Q&A instant trigger shortcuts (e.g. Alt+1..Alt+9)
                    let qa_cfg = state.quick_qa_store.snapshot();
                    for rule in qa_cfg.rules {
                        let hk = rule.hotkey.trim();
                        if hk.is_empty()
                            || rule.answer.trim().is_empty()
                            || (!rule.enabled && !rule.show_quick_button)
                        {
                            continue;
                        }
                        if hk.parse::<Shortcut>().ok().as_ref() == Some(shortcut) {
                            let sid = state
                                .active_session_id
                                .read()
                                .map(|s| s.clone())
                                .unwrap_or_default();
                            let pipeline = state.ai_pipeline.clone();
                            let ui_tx = state.ai_event_tx.clone();
                            let title = rule.title.clone();
                            info!("Global Quick Q&A shortcut '{}' triggered rule '{}'", hk, title);
                            tauri::async_runtime::spawn(async move {
                                let _ = pipeline.trigger_quick_qa(&sid, rule, cfg, ui_tx).await;
                            });
                            return;
                        }
                    }

                    // Global hotkey 4: Alt+Shift+R toggles recording
                    let record_shortcut = cfg.hotkey_toggle_record.trim().parse::<Shortcut>().ok();
                    if record_shortcut.as_ref() != Some(shortcut) {
                        return;
                    }
                    let cur = state.audio_engine.status_snapshot();
                    if cur.phase == EnginePhase::Idle {
                        state.ai_pipeline.cancel_active();
                        let sid = state
                            .active_session_id
                            .read()
                            .map(|s| s.clone())
                            .unwrap_or_default();
                        match state.audio_engine.start(sid, cfg) {
                            Ok(snap) => {
                                let _ = app.emit("audio:status", &snap);
                            }
                            Err(e) => {
                                let _ = app.emit("audio:error", e.to_string());
                            }
                        }
                    } else {
                        let _ = state.audio_engine.stop();
                    }
                })
                .build(),
        )
        .on_window_event(|window, event| match event {
            // Keep overlay alive when hidden/closed via OS; destroy it when main window closes
            WindowEvent::CloseRequested { api, .. } if window.label() == "overlay" => {
                api.prevent_close();
                let _ = window.hide();
                if let Some(state) = window.app_handle().try_state::<AppState>() {
                    if let Ok(mut ov) = state.overlay_state.write() {
                        ov.visible = false;
                        let _ = window.app_handle().emit("overlay:state", &*ov);
                    }
                }
            }
            WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed
                if window.label() == "main" =>
            {
                if let Some(ov) = window.app_handle().get_webview_window("overlay") {
                    let _ = ov.destroy();
                }
            }
            _ => {}
        })
        .setup(|app| {
            let handle = app.handle().clone();
            let app_state = AppState::initialize(handle.clone())?;
            let mut cfg = app_state.current_config();
            let click_through_hotkey =
                normalize_click_through_hotkey(&cfg.hotkey_toggle_click_through);
            let force_cut_hotkey = normalize_force_cut_hotkey(&cfg.hotkey_force_cut);
            if cfg.hotkey_toggle_click_through != click_through_hotkey
                || cfg.hotkey_force_cut != force_cut_hotkey
            {
                cfg.hotkey_toggle_click_through = click_through_hotkey.clone();
                cfg.hotkey_force_cut = force_cut_hotkey.clone();
                let _ = cfg.save(&app_state.config_path);
                if let Ok(mut guard) = app_state.config.write() {
                    *guard = cfg.clone();
                }
                if let Ok(mut ov) = app_state.overlay_state.write() {
                    ov.hotkey_toggle_click_through = click_through_hotkey.clone();
                }
            }

            if let Err(e) = app
                .global_shortcut()
                .register(cfg.hotkey_toggle_record.as_str())
            {
                warn!(
                    "Could not register record shortcut '{}': {}",
                    cfg.hotkey_toggle_record, e
                );
            } else {
                info!("Registered record shortcut '{}'", cfg.hotkey_toggle_record);
            }

            if let Err(e) = app
                .global_shortcut()
                .register(click_through_hotkey.as_str())
            {
                warn!(
                    "Could not register click-through shortcut '{}': {}",
                    click_through_hotkey, e
                );
            } else {
                info!(
                    "Registered click-through shortcut '{}'",
                    click_through_hotkey
                );
            }

            if let Err(e) = app
                .global_shortcut()
                .register(force_cut_hotkey.as_str())
            {
                warn!(
                    "Could not register force-cut shortcut '{}': {}",
                    force_cut_hotkey, e
                );
            } else {
                info!("Registered force-cut shortcut '{}'", force_cut_hotkey);
            }

            sync_quick_qa_hotkeys(&handle, &app_state);

            // Build top-center transparent floating Desktop Overlay HUD window
            let initial_scale = cfg.overlay_scale.clamp(0.6, 1.8);
            let (base_w, base_h) = resolved_overlay_base_size(&cfg);
            let init_w = base_w * initial_scale as f64;
            let init_h = base_h * initial_scale as f64;
            let (ov_x, ov_y) = compute_overlay_top_center_with_width(&handle, init_w);
            match WebviewWindowBuilder::new(
                app,
                "overlay",
                WebviewUrl::App("index.html?window=overlay".into()),
            )
            .title("AudioPilot 浮窗")
            .inner_size(init_w, init_h)
            .position(ov_x, ov_y)
            .decorations(false)
            .transparent(true)
            .always_on_top(true)
            .skip_taskbar(true)
            .focused(false)
            .visible(false)
            .resizable(false)
            .shadow(false)
            .build()
            {
                Ok(ov_win) => {
                    let _ = ov_win.set_content_protected(cfg.overlay_hide_on_capture);
                    let _ = ov_win.set_ignore_cursor_events(cfg.overlay_click_through);
                    info!(
                        "Initialized top-docked desktop overlay HUD at ({:.0}, {:.0})",
                        ov_x, ov_y
                    );
                }
                Err(e) => {
                    warn!("Failed creating overlay HUD window: {e}");
                }
            }

            app.manage(app_state);

            if let Some(win) = app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.unminimize();
                let _ = win.set_focus();
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::list_devices,
            commands::get_engine_status,
            commands::get_level_meter,
            commands::start_recording,
            commands::stop_recording,
            commands::abort_recording,
            commands::force_cut_utterance,
            commands::toggle_recording,
            commands::list_sessions,
            commands::create_session,
            commands::rename_session,
            commands::delete_session,
            commands::list_recordings,
            commands::delete_recording,
            commands::list_messages,
            commands::get_recording_waveform,
            commands::export_recording_wav,
            commands::import_audio_file,
            commands::get_playback_state,
            commands::play_recording,
            commands::pause_playback,
            commands::resume_playback,
            commands::seek_playback,
            commands::set_playback_speed,
            commands::set_playback_volume,
            commands::stop_playback,
            commands::get_recovered_recordings,
            commands::get_config,
            commands::save_config,
            commands::apply_qwen_preset,
            commands::apply_deepseek_preset,
            commands::apply_offline_preset,
            commands::retry_ai_reply,
            commands::cancel_ai_reply,
            commands::stop_tts,
            commands::get_secret_statuses,
            commands::set_secret,
            commands::delete_secret,
            commands::check_local_services,
            commands::get_overlay_state,
            commands::set_overlay_visible,
            commands::set_overlay_hide_on_capture,
            commands::set_overlay_click_through,
            commands::set_overlay_scale,
            commands::set_overlay_maximized,
            commands::set_overlay_show_question,
            commands::set_overlay_opacity,
            commands::get_overlay_bounds,
            commands::set_overlay_bounds,
            commands::reset_overlay_position,
            commands::get_skills_dir,
            commands::list_skills,
            commands::toggle_skill,
            commands::save_skill,
            commands::delete_skill,
            commands::get_resume_profile,
            commands::save_resume_profile,
            commands::upload_resume_file,
            commands::analyze_resume_profile,
            commands::enhance_resume_content,
            commands::export_enhanced_resume,
            commands::get_quick_qa_config,
            commands::save_quick_qa_config,
            commands::test_quick_qa_match,
            commands::trigger_quick_qa,
        ])
        .run(tauri::generate_context!())
        .expect("Error while running AudioPilot Tauri application");
}

fn normalize_click_through_hotkey(configured: &str) -> String {
    let trimmed = configured.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("ppp") {
        "Ctrl+Shift+P".to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_force_cut_hotkey(configured: &str) -> String {
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        "Alt+Shift+S".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Synchronizes global shortcuts registered for active Quick Q&A rules (e.g. `Alt+1`..`Alt+9`).
/// Safely unregisters previously registered QA shortcuts without touching core app shortcuts.
pub fn sync_quick_qa_hotkeys(app: &tauri::AppHandle, state: &AppState) {
    let cfg = state.current_config();
    let reserved: Vec<Option<Shortcut>> = vec![
        cfg.hotkey_toggle_record.trim().parse::<Shortcut>().ok(),
        normalize_click_through_hotkey(&cfg.hotkey_toggle_click_through)
            .parse::<Shortcut>()
            .ok(),
        normalize_force_cut_hotkey(&cfg.hotkey_force_cut)
            .parse::<Shortcut>()
            .ok(),
    ];

    let mut reg_guard = match state.registered_qa_hotkeys.lock() {
        Ok(g) => g,
        Err(_) => return,
    };

    for old_hk in reg_guard.drain(..) {
        let _ = app.global_shortcut().unregister(old_hk.as_str());
    }

    let qa_cfg = state.quick_qa_store.snapshot();
    let mut seen_shortcuts: Vec<Shortcut> = Vec::new();
    for rule in qa_cfg.rules {
        let hk = rule.hotkey.trim();
        if hk.is_empty()
            || rule.answer.trim().is_empty()
            || (!rule.enabled && !rule.show_quick_button)
        {
            continue;
        }
        let Ok(parsed) = hk.parse::<Shortcut>() else {
            warn!("Ignoring invalid Quick Q&A shortcut '{}' on rule '{}'", hk, rule.title);
            continue;
        };
        if reserved.iter().any(|r| r.as_ref() == Some(&parsed)) || seen_shortcuts.contains(&parsed) {
            warn!(
                "Skipping conflicting Quick Q&A shortcut '{}' on rule '{}'",
                hk, rule.title
            );
            continue;
        }
        match app.global_shortcut().register(hk) {
            Ok(()) => {
                info!(
                    "Registered Quick Q&A global shortcut '{}' for '{}'",
                    hk, rule.title
                );
                seen_shortcuts.push(parsed);
                reg_guard.push(hk.to_string());
            }
            Err(e) => {
                warn!(
                    "Could not register Quick Q&A shortcut '{}' for '{}': {}",
                    hk, rule.title, e
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_global_shortcuts_parse_cleanly() {
        let parsed_ct = "Ctrl+Shift+P".parse::<Shortcut>();
        assert!(parsed_ct.is_ok(), "Ctrl+Shift+P must parse as a valid Tauri Shortcut");
        assert_eq!(normalize_click_through_hotkey("PPP"), "Ctrl+Shift+P");

        let parsed_cut = "Alt+Shift+S".parse::<Shortcut>();
        assert!(parsed_cut.is_ok(), "Alt+Shift+S must parse as a valid Tauri Shortcut");
        assert_eq!(normalize_force_cut_hotkey(""), "Alt+Shift+S");

        for idx in 1..=9 {
            let hk = format!("Alt+{idx}");
            assert!(
                hk.parse::<Shortcut>().is_ok(),
                "{hk} must parse as a valid Quick Q&A shortcut"
            );
        }
    }
}
