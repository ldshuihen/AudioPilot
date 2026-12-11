use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde_json::{json, Value};
use std::io::Cursor;
use std::time::Duration;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tracing::{info, warn};

use crate::ai::native_audio::{
    stream_openai_sse, stream_openai_sse_hit_only, stream_openai_sse_with_transcript_split,
    truncate_err,
};
use crate::ai::provider::{
    AiReplyProvider, AutoReplyRequest, HistoryTurn, ReplyStreamEvent, TranscriptPrefixSplitter,
    MULTIMODAL_QUESTION_USER_PROMPT,
};
use crate::audio::encoder::EncodedAudio;
use crate::error::{AppError, AppResult};
use tokio_util::sync::CancellationToken;

/// Returns true when the configured Qwen model uses Alibaba Cloud DashScope's
/// WebSocket Realtime protocol (e.g. `qwen-audio-3.1-realtime-plus`,
/// `qwen-audio-3.1-realtime-flash`, `qwen3.8-omni-flash-realtime`).
pub fn is_qwen_realtime_model(model: &str) -> bool {
    model.trim().to_ascii_lowercase().contains("realtime")
}

/// Ensures Qwen multimodal voice chat uses a valid Omni or Realtime audio model.
/// If a pure TTS model (e.g. `qwen-audio-3.1-tts-flash`) is entered in the chat box,
/// it transparently routes speech understanding to `qwen3.8-omni-flash` while
/// `qwen-audio-3.1-tts-flash` handles voice synthesis in the TTS engine.
pub fn resolve_qwen_chat_model(configured: &str) -> String {
    let trimmed = configured.trim();
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty() || lower.contains("-tts-") || lower.ends_with("-tts") {
        "qwen3.8-omni-flash".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolves an HTTP OpenAI-compatible Qwen text model (used by text-only features such as
/// resume profiling/enhancement). Realtime WebSocket speech models automatically fall back
/// to `qwen3.8-omni-flash` so text HTTP endpoints continue working seamlessly.
pub fn resolve_qwen_text_llm_model(configured: &str) -> String {
    let chat_model = resolve_qwen_chat_model(configured);
    if is_qwen_realtime_model(&chat_model) {
        "qwen3.8-omni-flash".to_string()
    } else {
        chat_model
    }
}

/// Derives the DashScope Realtime WebSocket URL from either an HTTP compatible-mode base URL
/// (e.g. `https://dashscope.aliyuncs.com/compatible-mode/v1` or
/// `https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`)
/// or an explicit `ws://` / `wss://` endpoint.
pub fn resolve_qwen_realtime_ws_url(base_url: &str, model: &str) -> AppResult<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let raw = if trimmed.is_empty() {
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    } else {
        trimmed
    };
    let lower = raw.to_ascii_lowercase();

    if lower.starts_with("ws://") || lower.starts_with("wss://") {
        if lower.contains("model=") {
            return Ok(raw.to_string());
        }
        if lower.contains("/realtime") || lower.contains("/api-ws/") {
            let sep = if raw.contains('?') { '&' } else { '?' };
            return Ok(format!("{raw}{sep}model={model}"));
        }
        return Ok(format!("{raw}/api-ws/v1/realtime?model={model}"));
    }

    let parsed = reqwest::Url::parse(raw)
        .map_err(|e| AppError::Config(format!("无效的 Qwen Base URL `{raw}`: {e}")))?;
    let ws_scheme = match parsed.scheme() {
        "http" => "ws",
        "https" => "wss",
        other => {
            return Err(AppError::Config(format!(
                "不支持的 Qwen Base URL 协议 `{other}`（请使用 https:// 或 wss://）"
            )))
        }
    };
    let host = parsed
        .host_str()
        .ok_or_else(|| AppError::Config(format!("Qwen Base URL 缺少主机名: `{raw}`")))?;
    let authority = match parsed.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_string(),
    };
    Ok(format!("{ws_scheme}://{authority}/api-ws/v1/realtime?model={model}"))
}

/// Extracts raw 16-bit little-endian PCM bytes from an encoded WAV buffer (or returns raw bytes as-is).
fn extract_pcm16le_bytes(audio_bytes: &[u8]) -> AppResult<Vec<u8>> {
    if audio_bytes.len() >= 12 && &audio_bytes[0..4] == b"RIFF" && &audio_bytes[8..12] == b"WAVE" {
        let mut reader = hound::WavReader::new(Cursor::new(audio_bytes))
            .map_err(|e| AppError::Audio(format!("解析 WAV 以发送给 Qwen Realtime 失败: {e}")))?;
        let spec = reader.spec();
        let mut pcm = Vec::with_capacity(audio_bytes.len());
        match spec.sample_format {
            hound::SampleFormat::Int => {
                for sample in reader.samples::<i16>() {
                    let s = sample
                        .map_err(|e| AppError::Audio(format!("读取 WAV PCM 采样失败: {e}")))?;
                    pcm.extend_from_slice(&s.to_le_bytes());
                }
            }
            hound::SampleFormat::Float => {
                for sample in reader.samples::<f32>() {
                    let f = sample
                        .map_err(|e| AppError::Audio(format!("读取 WAV 浮点采样失败: {e}")))?;
                    let s = (f.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    pcm.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        return Ok(pcm);
    }
    Ok(audio_bytes.to_vec())
}

fn compose_realtime_instructions(system_prompt: &str, history: &[HistoryTurn]) -> String {
    let mut out = system_prompt.trim().to_string();
    if !history.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str("【最近对话上下文】\n");
        for turn in history {
            let role_label = match turn.role.as_str() {
                "assistant" => "助手",
                "system" => "系统",
                _ => "用户",
            };
            let content = turn.content.trim();
            if !content.is_empty() {
                out.push_str(role_label);
                out.push('：');
                out.push_str(content);
                out.push('\n');
            }
        }
    }
    out
}

fn extract_ws_error_message(ev: &Value) -> String {
    if let Some(msg) = ev.pointer("/error/message").and_then(|v| v.as_str()) {
        let code = ev
            .pointer("/error/code")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if code.is_empty() {
            return msg.to_string();
        }
        return format!("{code}: {msg}");
    }
    if let Some(msg) = ev.get("message").and_then(|v| v.as_str()) {
        return msg.to_string();
    }
    truncate_err(&ev.to_string())
}

/// Fast lightweight DashScope ASR (`qwen3-asr-flash`) over OpenAI-compatible `/chat/completions`,
/// reusing the user's Qwen API key for Quick Q&A pre-check interception and overlay question display.
pub async fn transcribe_qwen_asr(
    client: &Client,
    base_url: &str,
    api_key: &str,
    audio: &EncodedAudio,
    cancel: &CancellationToken,
) -> AppResult<String> {
    transcribe_qwen_asr_with_context(client, base_url, api_key, audio, None, cancel).await
}

/// Same as `transcribe_qwen_asr` with optional DashScope ASR contextual-biasing hints.
/// Automatically retries without `system` context if DashScope rejects the context payload,
/// guaranteeing pre-check ASR never breaks due to vocabulary formatting.
pub async fn transcribe_qwen_asr_with_context(
    client: &Client,
    base_url: &str,
    api_key: &str,
    audio: &EncodedAudio,
    context_hints: Option<&str>,
    cancel: &CancellationToken,
) -> AppResult<String> {
    let clean_ctx = context_hints.map(str::trim).filter(|s| !s.is_empty());
    match transcribe_qwen_asr_once(client, base_url, api_key, audio, clean_ctx, cancel).await {
        Ok(t) => Ok(t),
        Err(AppError::Cancelled) => Err(AppError::Cancelled),
        Err(err) if clean_ctx.is_some() => {
            warn!("Qwen ASR with context hints failed ({err}); retrying plain qwen3-asr-flash without context");
            transcribe_qwen_asr_once(client, base_url, api_key, audio, None, cancel).await
        }
        Err(err) => Err(err),
    }
}

async fn transcribe_qwen_asr_once(
    client: &Client,
    base_url: &str,
    api_key: &str,
    audio: &EncodedAudio,
    context_hints: Option<&str>,
    cancel: &CancellationToken,
) -> AppResult<String> {
    if api_key.trim().is_empty() {
        return Err(AppError::Ai("未配置 Qwen API Key，无法执行 Qwen ASR 预检".into()));
    }
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let audio_b64 = BASE64.encode(&audio.bytes);
    let data_uri = format!("data:{};base64,{audio_b64}", audio.format.mime_type());

    let mut messages = Vec::with_capacity(2);
    if let Some(ctx) = context_hints {
        messages.push(json!({
            "role": "system",
            "content": [
                { "text": ctx }
            ]
        }));
    }
    messages.push(json!({
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": data_uri
                }
            }
        ]
    }));

    let body = json!({
        "model": "qwen3-asr-flash",
        "messages": messages,
        "stream": false,
        "asr_options": {
            "enable_itn": true
        }
    });

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::Cancelled),
        res = tokio::time::timeout(
            Duration::from_secs(12),
            client.post(&url).bearer_auth(api_key).json(&body).send()
        ) => {
            match res {
                Ok(r) => r?,
                Err(_) => return Err(AppError::Ai("Qwen ASR 预检超时 (12s)".into())),
            }
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(AppError::Ai(format!(
            "Qwen ASR error ({status}): {}",
            truncate_err(&text)
        )));
    }

    let body_text = resp.text().await?;
    let val: Value = serde_json::from_str(&body_text)
        .map_err(|e| AppError::Ai(format!("Invalid Qwen ASR JSON: {e}")))?;

    if let Some(s) = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
    {
        return Ok(s.trim().to_string());
    }
    if let Some(parts) = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_array())
    {
        let mut combined = String::new();
        for p in parts {
            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                combined.push_str(t);
            }
        }
        return Ok(combined.trim().to_string());
    }

    Ok(String::new())
}

/// First-class Alibaba Cloud DashScope Qwen Multimodal & Realtime Audio Provider.
/// - For standard Omni models (`qwen3.8-omni-flash`, `qwen3.5-omni-plus`, etc.):
///   sends WAV via DashScope OpenAI-compatible HTTP `/chat/completions` (`input_audio`).
/// - For Realtime speech models (`qwen-audio-3.1-realtime-plus`, `qwen3.8-omni-flash-realtime`, etc.):
///   streams 16 kHz PCM16 over DashScope Realtime WebSocket `/api-ws/v1/realtime`.
pub struct QwenOmniProvider {
    client: Client,
    base_url: String,
    configured_model: String,
    enable_thinking: bool,
    api_key: String,
}

impl QwenOmniProvider {
    pub fn new(
        client: Client,
        base_url: String,
        configured_model: String,
        enable_thinking: bool,
        api_key: String,
    ) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            configured_model,
            enable_thinking,
            api_key,
        }
    }

    async fn stream_http_omni(&self, api_model: &str, req: AutoReplyRequest) -> AppResult<()> {
        let url = format!("{}/chat/completions", self.base_url);

        let mut messages = Vec::new();
        if !req.system_prompt.trim().is_empty() {
            messages.push(json!({
                "role": "system",
                "content": req.system_prompt
            }));
        }
        for turn in &req.history {
            messages.push(json!({
                "role": turn.role,
                "content": turn.content
            }));
        }

        let pre_text = req
            .pre_transcribed
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let has_pre_transcript = pre_text.is_some();

        if let Some(transcript_text) = pre_text {
            // Fast path: audio was already accurately transcribed by `qwen3-asr-flash` (or ASR precheck),
            // so send clean text directly without re-uploading base64 audio.
            messages.push(json!({
                "role": "user",
                "content": transcript_text
            }));
        } else {
            // Direct multimodal audio path: DashScope compatible-mode expects `data:;base64,<b64>`
            let audio_b64 = BASE64.encode(&req.audio.bytes);
            let data_uri = format!("data:;base64,{audio_b64}");
            messages.push(json!({
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": data_uri,
                            "format": req.audio.format.file_extension()
                        }
                    },
                    {
                        "type": "text",
                        "text": MULTIMODAL_QUESTION_USER_PROMPT
                    }
                ]
            }));
        }

        let body = json!({
            "model": api_model,
            "messages": messages,
            "stream": true,
            "enable_thinking": self.enable_thinking,
            "stream_options": { "include_usage": true }
        });

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send() => res?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AppError::Ai(format!(
                "Qwen DashScope API error ({status}): {}",
                truncate_err(&text)
            )));
        }

        if !has_pre_transcript {
            stream_openai_sse_with_transcript_split(resp, req.cancel, req.event_tx).await
        } else if req.quick_qa_inline_enabled {
            stream_openai_sse_hit_only(resp, req.cancel, req.event_tx).await
        } else {
            stream_openai_sse(resp, req.cancel, req.event_tx).await
        }
    }

    async fn stream_realtime_ws(&self, api_model: &str, req: AutoReplyRequest) -> AppResult<()> {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();

        let ws_url = resolve_qwen_realtime_ws_url(&self.base_url, api_model)?;
        let pcm_bytes = extract_pcm16le_bytes(&req.audio.bytes)?;
        if pcm_bytes.is_empty() {
            return Err(AppError::Ai("录音 PCM 数据为空，无法发送到 Qwen Realtime".into()));
        }

        info!("Connecting to Qwen Realtime WebSocket: {ws_url}");

        let mut ws_req = ws_url
            .as_str()
            .into_client_request()
            .map_err(|e| AppError::Ai(format!("构造 Qwen Realtime WebSocket 请求失败: {e}")))?;
        let auth_val = format!("Bearer {}", self.api_key.trim())
            .parse()
            .map_err(|e| AppError::Ai(format!("无效的 Qwen API Key 请求头: {e}")))?;
        ws_req.headers_mut().insert("Authorization", auth_val);

        let (mut ws_stream, _) = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = tokio::time::timeout(Duration::from_secs(15), connect_async(ws_req)) => {
                match res {
                    Ok(Ok(pair)) => pair,
                    Ok(Err(e)) => {
                        return Err(AppError::Ai(format!(
                            "连接 Qwen Realtime WebSocket 失败 ({api_model}): {e}"
                        )));
                    }
                    Err(_) => {
                        return Err(AppError::Ai(format!(
                            "连接 Qwen Realtime WebSocket 超时 (15s, {api_model})"
                        )));
                    }
                }
            }
        };

        // 1. Briefly wait for server `session.created` (official DashScope flow)
        let wait_created = tokio::time::timeout(Duration::from_secs(4), async {
            while let Some(frame) = ws_stream.next().await {
                match frame {
                    Ok(WsMessage::Text(txt)) => {
                        if let Ok(ev) = serde_json::from_str::<Value>(txt.as_str()) {
                            match ev.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                                "session.created" => return Ok(()),
                                "error" => {
                                    return Err(AppError::Ai(format!(
                                        "Qwen Realtime 初始化失败: {}",
                                        extract_ws_error_message(&ev)
                                    )));
                                }
                                _ => {}
                            }
                        }
                    }
                    Ok(WsMessage::Ping(p)) => {
                        let _ = ws_stream.send(WsMessage::Pong(p)).await;
                    }
                    Ok(WsMessage::Close(c)) => {
                        return Err(AppError::Ai(format!(
                            "Qwen Realtime 连接在初始化阶段关闭: {:?}",
                            c
                        )));
                    }
                    Err(e) => {
                        return Err(AppError::Ai(format!(
                            "Qwen Realtime 读取 session.created 失败: {e}"
                        )));
                    }
                    _ => {}
                }
            }
            Ok(())
        });

        tokio::select! {
            _ = req.cancel.cancelled() => {
                let _ = ws_stream.close(None).await;
                return Err(AppError::Cancelled);
            }
            res = wait_created => {
                if let Ok(inner) = res {
                    inner?;
                }
            }
        }

        // 2. Configure Realtime session:
        //    - Prefer enabling native input audio transcription so the overlay displays the real question
        //    - Try text-only first; auto-fallback to text+audio (or without input_audio_transcription) if rejected
        let instructions = compose_realtime_instructions(&req.system_prompt, &req.history);
        let mut session_attempts = vec![
            json!({
                "event_id": "evt_session_update_1",
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": instructions,
                    "input_audio_format": "pcm",
                    "input_audio_transcription": {},
                    "turn_detection": Value::Null
                }
            }),
            json!({
                "event_id": "evt_session_update_2",
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "voice": "longanqian_v3.1",
                    "instructions": instructions,
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "input_audio_transcription": {},
                    "turn_detection": Value::Null
                }
            }),
            json!({
                "event_id": "evt_session_update_3",
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "voice": "longanqian_v3.1",
                    "instructions": instructions,
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "turn_detection": Value::Null
                }
            }),
            json!({
                "event_id": "evt_session_update_4",
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "voice": "longanqian_v3.1",
                    "instructions": instructions,
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "turn_detection": Value::Null
                }
            }),
        ];

        let mut last_session_err: Option<String> = None;
        let mut session_configured = false;

        for attempt in session_attempts.drain(..) {
            if req.cancel.is_cancelled() {
                let _ = ws_stream.close(None).await;
                return Err(AppError::Cancelled);
            }
            ws_stream
                .send(WsMessage::Text(attempt.to_string().into()))
                .await
                .map_err(|e| AppError::Ai(format!("发送 session.update 失败: {e}")))?;

            let wait_updated = tokio::time::timeout(Duration::from_secs(4), async {
                while let Some(frame) = ws_stream.next().await {
                    match frame {
                        Ok(WsMessage::Text(txt)) => {
                            if let Ok(ev) = serde_json::from_str::<Value>(txt.as_str()) {
                                match ev.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                                    "session.updated" => return Ok(Ok(())),
                                    "error" => return Ok(Err(extract_ws_error_message(&ev))),
                                    _ => {}
                                }
                            }
                        }
                        Ok(WsMessage::Ping(p)) => {
                            let _ = ws_stream.send(WsMessage::Pong(p)).await;
                        }
                        Ok(WsMessage::Close(c)) => {
                            return Err(AppError::Ai(format!(
                                "Qwen Realtime 在 session.update 后关闭连接: {:?}",
                                c
                            )));
                        }
                        Err(e) => {
                            return Err(AppError::Ai(format!(
                                "Qwen Realtime 读取 session.updated 失败: {e}"
                            )));
                        }
                        _ => {}
                    }
                }
                Err(AppError::Ai("Qwen Realtime 连接在会话配置期间意外断开".into()))
            });

            match tokio::select! {
                _ = req.cancel.cancelled() => {
                    let _ = ws_stream.close(None).await;
                    return Err(AppError::Cancelled);
                }
                res = wait_updated => res,
            } {
                Ok(Ok(Ok(()))) => {
                    session_configured = true;
                    break;
                }
                Ok(Ok(Err(err_msg))) => {
                    warn!("Qwen Realtime session.update attempt rejected ({api_model}): {err_msg}");
                    last_session_err = Some(err_msg);
                    continue;
                }
                Ok(Err(fatal)) => return Err(fatal),
                Err(_) => {
                    // Server didn't emit explicit session.updated within timeout; continue optimistically
                    session_configured = true;
                    break;
                }
            }
        }

        if !session_configured {
            let _ = ws_stream.close(None).await;
            return Err(AppError::Ai(format!(
                "Qwen Realtime 会话配置失败 ({api_model}): {}",
                last_session_err.unwrap_or_else(|| "未知错误".into())
            )));
        }

        // 3. Stream raw 16kHz PCM16LE audio in 100ms chunks (3200 bytes)
        for (idx, chunk) in pcm_bytes.chunks(3200).enumerate() {
            if req.cancel.is_cancelled() {
                let _ = ws_stream.close(None).await;
                return Err(AppError::Cancelled);
            }
            let append_msg = json!({
                "event_id": format!("evt_audio_{idx}"),
                "type": "input_audio_buffer.append",
                "audio": BASE64.encode(chunk)
            });
            ws_stream
                .send(WsMessage::Text(append_msg.to_string().into()))
                .await
                .map_err(|e| AppError::Ai(format!("发送 Qwen Realtime 音频帧失败: {e}")))?;
        }

        // 4. Commit input audio buffer & request model response
        ws_stream
            .send(WsMessage::Text(
                json!({
                    "event_id": "evt_commit",
                    "type": "input_audio_buffer.commit"
                })
                .to_string()
                .into(),
            ))
            .await
            .map_err(|e| AppError::Ai(format!("发送 input_audio_buffer.commit 失败: {e}")))?;

        ws_stream
            .send(WsMessage::Text(
                json!({
                    "event_id": "evt_response_create",
                    "type": "response.create"
                })
                .to_string()
                .into(),
            ))
            .await
            .map_err(|e| AppError::Ai(format!("发送 response.create 失败: {e}")))?;

        // 5. Consume streaming Realtime server events
        // Always route text through `TranscriptPrefixSplitter::new()` so both `[提问] ...\n`
        // and Plan B `[命中:<rule_id>]` (whether on line 1 or line 2) are parsed cleanly.
        let mut full_text = String::new();
        let mut realtime_transcript_buf = String::new();
        let mut saw_text_delta = false;
        let mut saw_transcript_delta = false;
        let mut hit_splitter = Some(TranscriptPrefixSplitter::new());

        loop {
            let next_frame = tokio::select! {
                _ = req.cancel.cancelled() => {
                    let _ = ws_stream.close(None).await;
                    return Err(AppError::Cancelled);
                }
                res = tokio::time::timeout(Duration::from_secs(60), ws_stream.next()) => {
                    match res {
                        Ok(item) => item,
                        Err(_) => {
                            let _ = ws_stream.close(None).await;
                            return Err(AppError::Ai(format!(
                                "等待 Qwen Realtime 响应超时 (60s, {api_model})"
                            )));
                        }
                    }
                }
            };

            let Some(frame_res) = next_frame else {
                break;
            };

            match frame_res {
                Ok(WsMessage::Text(txt)) => {
                    let Ok(ev) = serde_json::from_str::<Value>(txt.as_str()) else {
                        continue;
                    };
                    let ev_type = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ev_type {
                        "conversation.item.input_audio_transcription.delta" => {
                            let text_part = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            let stash_part = ev.get("stash").and_then(|v| v.as_str()).unwrap_or("");
                            let delta_part = ev.get("delta").and_then(|v| v.as_str()).unwrap_or("");
                            let combined = if !text_part.is_empty() || !stash_part.is_empty() {
                                format!("{text_part}{stash_part}")
                            } else {
                                realtime_transcript_buf.push_str(delta_part);
                                realtime_transcript_buf.clone()
                            };
                            let clean = combined.trim();
                            if !clean.is_empty() {
                                let _ = req
                                    .event_tx
                                    .send(ReplyStreamEvent::TranscriptReady(clean.to_string()));
                            }
                        }
                        "conversation.item.input_audio_transcription.completed" => {
                            if let Some(tr) = ev.get("transcript").and_then(|v| v.as_str()) {
                                let clean = tr.trim();
                                if !clean.is_empty() {
                                    let _ = req
                                        .event_tx
                                        .send(ReplyStreamEvent::TranscriptReady(clean.to_string()));
                                }
                            }
                        }
                        "response.text.delta" => {
                            if let Some(delta) = ev.get("delta").and_then(|v| v.as_str()) {
                                if !delta.is_empty() {
                                    saw_text_delta = true;
                                    if let Some(sp) = hit_splitter.as_mut() {
                                        sp.push_delta(delta, &req.event_tx);
                                        if sp.hit_emitted() {
                                            let _ = ws_stream.close(None).await;
                                            let _ = req
                                                .event_tx
                                                .send(ReplyStreamEvent::Done { full_text: String::new() });
                                            return Ok(());
                                        }
                                    } else {
                                        full_text.push_str(delta);
                                        let _ = req
                                            .event_tx
                                            .send(ReplyStreamEvent::TokenDelta(delta.to_string()));
                                    }
                                }
                            }
                        }
                        "response.audio_transcript.delta" => {
                            if !saw_text_delta {
                                if let Some(delta) = ev.get("delta").and_then(|v| v.as_str()) {
                                    if !delta.is_empty() {
                                        saw_transcript_delta = true;
                                        if let Some(sp) = hit_splitter.as_mut() {
                                            sp.push_delta(delta, &req.event_tx);
                                            if sp.hit_emitted() {
                                                let _ = ws_stream.close(None).await;
                                                let _ = req
                                                    .event_tx
                                                    .send(ReplyStreamEvent::Done { full_text: String::new() });
                                                return Ok(());
                                            }
                                        } else {
                                            full_text.push_str(delta);
                                            let _ = req
                                                .event_tx
                                                .send(ReplyStreamEvent::TokenDelta(delta.to_string()));
                                        }
                                    }
                                }
                            }
                        }
                        "response.text.done" => {
                            if !saw_text_delta && !saw_transcript_delta {
                                if let Some(text) = ev.get("text").and_then(|v| v.as_str()) {
                                    if !text.is_empty() {
                                        saw_text_delta = true;
                                        if let Some(sp) = hit_splitter.as_mut() {
                                            sp.push_delta(text, &req.event_tx);
                                            if sp.hit_emitted() {
                                                let _ = ws_stream.close(None).await;
                                                let _ = req.event_tx.send(ReplyStreamEvent::Done {
                                                    full_text: String::new(),
                                                });
                                                return Ok(());
                                            }
                                        } else {
                                            full_text.push_str(text);
                                            let _ = req
                                                .event_tx
                                                .send(ReplyStreamEvent::TokenDelta(text.to_string()));
                                        }
                                    }
                                }
                            }
                        }
                        "response.audio_transcript.done" => {
                            if !saw_text_delta && !saw_transcript_delta {
                                if let Some(text) = ev.get("transcript").and_then(|v| v.as_str()) {
                                    if !text.is_empty() {
                                        saw_transcript_delta = true;
                                        if let Some(sp) = hit_splitter.as_mut() {
                                            sp.push_delta(text, &req.event_tx);
                                            if sp.hit_emitted() {
                                                let _ = ws_stream.close(None).await;
                                                let _ = req.event_tx.send(ReplyStreamEvent::Done {
                                                    full_text: String::new(),
                                                });
                                                return Ok(());
                                            }
                                        } else {
                                            full_text.push_str(text);
                                            let _ = req
                                                .event_tx
                                                .send(ReplyStreamEvent::TokenDelta(text.to_string()));
                                        }
                                    }
                                }
                            }
                        }
                        "response.done" => {
                            if let Some(status) =
                                ev.pointer("/response/status").and_then(|v| v.as_str())
                            {
                                if status == "failed" {
                                    let detail = ev
                                        .pointer("/response/status_details/error/message")
                                        .and_then(|v| v.as_str())
                                        .or_else(|| {
                                            ev.pointer("/response/status_details/reason")
                                                .and_then(|v| v.as_str())
                                        })
                                        .unwrap_or("服务端返回 failed 状态");
                                    let _ = ws_stream.close(None).await;
                                    return Err(AppError::Ai(format!(
                                        "Qwen Realtime 生成失败 ({api_model}): {detail}"
                                    )));
                                }
                            }

                            if let Some(usage) = ev.pointer("/response/usage") {
                                let prompt_tokens = usage
                                    .get("input_tokens")
                                    .or_else(|| usage.get("prompt_tokens"))
                                    .and_then(|v| v.as_i64());
                                let output_tokens = usage
                                    .get("output_tokens")
                                    .or_else(|| usage.get("completion_tokens"))
                                    .and_then(|v| v.as_i64());
                                if prompt_tokens.is_some() || output_tokens.is_some() {
                                    let _ = req.event_tx.send(ReplyStreamEvent::Usage {
                                        prompt_tokens,
                                        output_tokens,
                                    });
                                }
                            }

                            // Flush splitter FIRST so `full_text` reflects streamed content and
                            // `response.output` fallback never duplicates already-streamed deltas.
                            let mut hit_was_emitted = false;
                            if let Some(sp) = hit_splitter.take() {
                                hit_was_emitted = sp.hit_emitted();
                                let flushed = sp.finish(&req.event_tx);
                                if !flushed.is_empty() {
                                    full_text = flushed;
                                }
                            }

                            if !hit_was_emitted && !saw_text_delta && !saw_transcript_delta && full_text.is_empty() {
                                if let Some(outputs) =
                                    ev.pointer("/response/output").and_then(|v| v.as_array())
                                {
                                    let mut fallback_sp = TranscriptPrefixSplitter::new();
                                    for item in outputs {
                                        if let Some(parts) =
                                            item.get("content").and_then(|v| v.as_array())
                                        {
                                            for part in parts {
                                                let txt_opt = part
                                                    .get("text")
                                                    .or_else(|| part.get("transcript"))
                                                    .and_then(|v| v.as_str());
                                                if let Some(t) = txt_opt {
                                                    if !t.is_empty() {
                                                        fallback_sp.push_delta(t, &req.event_tx);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    full_text = fallback_sp.finish(&req.event_tx);
                                }
                            }

                            let _ = ws_stream.close(None).await;
                            let _ = req.event_tx.send(ReplyStreamEvent::Done { full_text });
                            return Ok(());
                        }
                        "error" => {
                            let err_msg = extract_ws_error_message(&ev);
                            let _ = ws_stream.close(None).await;
                            return Err(AppError::Ai(format!(
                                "Qwen Realtime API error ({api_model}): {err_msg}"
                            )));
                        }
                        _ => {}
                    }
                }
                Ok(WsMessage::Ping(payload)) => {
                    let _ = ws_stream.send(WsMessage::Pong(payload)).await;
                }
                Ok(WsMessage::Close(_)) => break,
                Err(e) => {
                    return Err(AppError::Ai(format!(
                        "Qwen Realtime WebSocket 读取异常 ({api_model}): {e}"
                    )));
                }
                _ => {}
            }
        }

        if let Some(sp) = hit_splitter.take() {
            if sp.hit_emitted() {
                let _ = req.event_tx.send(ReplyStreamEvent::Done {
                    full_text: String::new(),
                });
                return Ok(());
            }
            let flushed = sp.finish(&req.event_tx);
            if !flushed.is_empty() {
                full_text = flushed;
            }
        }

        if full_text.is_empty() {
            return Err(AppError::Ai(format!(
                "Qwen Realtime 连接已关闭且未收到回复内容 ({api_model})"
            )));
        }
        let _ = req.event_tx.send(ReplyStreamEvent::Done { full_text });
        Ok(())
    }
}

#[async_trait]
impl AiReplyProvider for QwenOmniProvider {
    fn model_label(&self) -> String {
        let resolved = resolve_qwen_chat_model(&self.configured_model);
        format!("qwen:{resolved}")
    }

    async fn stream_reply(&self, req: AutoReplyRequest) -> AppResult<()> {
        if self.api_key.trim().is_empty() {
            return Err(AppError::Ai(
                "未配置 Qwen (DashScope) API Key（请在「设置 -> OS 安全凭据库」填写 Qwen API Key）"
                    .into(),
            ));
        }

        let api_model = resolve_qwen_chat_model(&self.configured_model);
        if is_qwen_realtime_model(&api_model) {
            self.stream_realtime_ws(&api_model, req).await
        } else {
            self.stream_http_omni(&api_model, req).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::encoder::{encode_wav_i16_mono, EncodedAudio, EncodedAudioFormat};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_tungstenite::accept_hdr_async;
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    use tokio_util::sync::CancellationToken;

    #[test]
    fn test_resolve_qwen_chat_and_text_models() {
        assert_eq!(
            resolve_qwen_chat_model("qwen-audio-3.1-tts-flash"),
            "qwen3.8-omni-flash"
        );
        assert_eq!(
            resolve_qwen_chat_model("qwen3.8-omni-flash"),
            "qwen3.8-omni-flash"
        );
        assert_eq!(
            resolve_qwen_chat_model("qwen-audio-3.1-realtime-plus"),
            "qwen-audio-3.1-realtime-plus"
        );
        assert!(is_qwen_realtime_model("qwen-audio-3.1-realtime-plus"));
        assert!(is_qwen_realtime_model("qwen3.8-omni-flash-realtime"));
        assert!(!is_qwen_realtime_model("qwen3.8-omni-flash"));

        // Text-only HTTP endpoints fall back from Realtime WS models to qwen3.8-omni-flash
        assert_eq!(
            resolve_qwen_text_llm_model("qwen-audio-3.1-realtime-plus"),
            "qwen3.8-omni-flash"
        );
        assert_eq!(
            resolve_qwen_text_llm_model("qwen3.5-omni-plus"),
            "qwen3.5-omni-plus"
        );
    }

    #[test]
    fn test_resolve_qwen_realtime_ws_url_variants() {
        assert_eq!(
            resolve_qwen_realtime_ws_url(
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                "qwen-audio-3.1-realtime-plus"
            )
            .unwrap(),
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-plus"
        );
        assert_eq!(
            resolve_qwen_realtime_ws_url(
                "https://ws-abc.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                "qwen-audio-3.1-realtime-plus"
            )
            .unwrap(),
            "wss://ws-abc.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-plus"
        );
        assert_eq!(
            resolve_qwen_realtime_ws_url(
                "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime",
                "qwen-audio-3.1-realtime-plus"
            )
            .unwrap(),
            "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-plus"
        );
        assert_eq!(
            resolve_qwen_realtime_ws_url(
                "http://127.0.0.1:9876",
                "qwen-audio-3.1-realtime-plus"
            )
            .unwrap(),
            "ws://127.0.0.1:9876/api-ws/v1/realtime?model=qwen-audio-3.1-realtime-plus"
        );
    }

    #[tokio::test]
    async fn test_qwen_omni_input_audio_sse_streaming() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16384];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("\"model\":\"qwen3.8-omni-flash\""));
            assert!(req.contains("\"enable_thinking\":false"));
            assert!(req.contains("data:;base64,"));

            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"你好，\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"千问已收到语音。\"}}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":8}}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider = QwenOmniProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "qwen3.8-omni-flash".into(),
            false,
            "sk-ws-test".into(),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: vec![1, 2, 3, 4],
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 400,
            },
            system_prompt: "test".into(),
            history: vec![],
            pre_transcribed: None,
            quick_qa_inline_enabled: false,
            cancel: CancellationToken::new(),
            event_tx: tx,
        };

        provider.stream_reply(req).await.unwrap();

        let mut text = String::new();
        while let Some(ev) = rx.recv().await {
            if let ReplyStreamEvent::TokenDelta(d) = ev {
                text.push_str(&d);
            }
        }
        assert_eq!(text, "你好，千问已收到语音。");
    }

    #[tokio::test]
    async fn test_qwen_omni_extracts_question_prefix_to_transcript_event() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 16384];
            let _ = sock.read(&mut buf).await.unwrap();

            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"[提问] 什么是 JVM\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\" 内存模型？\\nJVM 内存\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"分为堆、栈和方法区。\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider = QwenOmniProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "qwen3.8-omni-flash".into(),
            false,
            "sk-ws-test".into(),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: vec![1, 2, 3, 4],
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 400,
            },
            system_prompt: "test".into(),
            history: vec![],
            pre_transcribed: None,
            quick_qa_inline_enabled: false,
            cancel: CancellationToken::new(),
            event_tx: tx,
        };

        provider.stream_reply(req).await.unwrap();

        let mut transcript = String::new();
        let mut reply = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = t,
                ReplyStreamEvent::TokenDelta(d) => reply.push_str(&d),
                _ => {}
            }
        }
        assert_eq!(transcript, "什么是 JVM 内存模型？");
        assert_eq!(reply, "JVM 内存分为堆、栈和方法区。");
    }

    #[tokio::test]
    async fn test_qwen_audio_realtime_plus_ws_streaming_and_modality_fallback() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(sock, |req: &Request, resp: Response| {
                let uri = req.uri().to_string();
                assert!(uri.contains("/api-ws/v1/realtime"));
                assert!(uri.contains("model=qwen-audio-3.1-realtime-plus"));
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                assert_eq!(auth, "Bearer sk-realtime-test");
                Ok(resp)
            })
            .await
            .unwrap();

            // 1. Server greets with session.created
            ws.send(WsMessage::Text(
                json!({ "type": "session.created", "session": { "id": "sess_1" } })
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            // 2. First session.update (text-only) -> simulate server rejecting text-only modality
            let first_msg = ws.next().await.unwrap().unwrap();
            let first_val: Value = serde_json::from_str(first_msg.to_text().unwrap()).unwrap();
            assert_eq!(first_val["type"], "session.update");
            assert_eq!(first_val["session"]["modalities"], json!(["text"]));

            ws.send(WsMessage::Text(
                json!({
                    "type": "error",
                    "error": { "code": "invalid_parameter", "message": "modalities must include audio" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

            // 3. Second session.update (text + audio fallback) -> accept!
            let second_msg = ws.next().await.unwrap().unwrap();
            let second_val: Value = serde_json::from_str(second_msg.to_text().unwrap()).unwrap();
            assert_eq!(second_val["type"], "session.update");
            assert_eq!(
                second_val["session"]["modalities"],
                json!(["text", "audio"])
            );
            assert!(second_val["session"]["instructions"]
                .as_str()
                .unwrap()
                .contains("Java 面试官"));

            ws.send(WsMessage::Text(
                json!({ "type": "session.updated" }).to_string().into(),
            ))
            .await
            .unwrap();

            // 4. Expect audio chunks -> commit -> response.create
            let mut appended_bytes = 0usize;
            let mut saw_commit = false;
            while let Some(Ok(frame)) = ws.next().await {
                if let WsMessage::Text(t) = frame {
                    let v: Value = serde_json::from_str(t.as_str()).unwrap();
                    match v["type"].as_str().unwrap_or("") {
                        "input_audio_buffer.append" => {
                            let decoded = BASE64
                                .decode(v["audio"].as_str().unwrap())
                                .unwrap();
                            appended_bytes += decoded.len();
                        }
                        "input_audio_buffer.commit" => {
                            saw_commit = true;
                        }
                        "response.create" => break,
                        _ => {}
                    }
                }
            }
            assert!(appended_bytes > 0);
            assert!(saw_commit);

            // 5. Stream user transcript + audio transcript deltas + response.done
            ws.send(WsMessage::Text(
                json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "什么是 HashMap 的扩容机制？"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.audio_transcript.delta",
                    "delta": "HashMap 负载因子默认 0.75，"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.audio_transcript.delta",
                    "delta": "超过阈值后容量翻倍扩容。"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "usage": { "input_tokens": 42, "output_tokens": 18 }
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        });

        let wav = encode_wav_i16_mono(&vec![0.1f32; 1600], 16_000).unwrap();
        let provider = QwenOmniProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "qwen-audio-3.1-realtime-plus".into(),
            false,
            "sk-realtime-test".into(),
        );
        assert_eq!(provider.model_label(), "qwen:qwen-audio-3.1-realtime-plus");

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: wav,
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 100,
            },
            system_prompt: "你是 Java 面试官".into(),
            history: vec![],
            pre_transcribed: None,
            quick_qa_inline_enabled: false,
            cancel: CancellationToken::new(),
            event_tx: tx,
        };

        provider.stream_reply(req).await.unwrap();

        let mut transcript = String::new();
        let mut reply = String::new();
        let mut usage = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = t,
                ReplyStreamEvent::TokenDelta(d) => reply.push_str(&d),
                ReplyStreamEvent::Usage {
                    prompt_tokens,
                    output_tokens,
                } => usage = Some((prompt_tokens, output_tokens)),
                _ => {}
            }
        }
        assert_eq!(transcript, "什么是 HashMap 的扩容机制？");
        assert_eq!(reply, "HashMap 负载因子默认 0.75，超过阈值后容量翻倍扩容。");
        assert_eq!(usage, Some((Some(42), Some(18))));
    }

    #[tokio::test]
    async fn test_qwen_realtime_intercepts_question_and_plan_b_hit_without_duplication() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ws = accept_hdr_async(sock, |_req: &Request, resp: Response| Ok(resp))
                .await
                .unwrap();

            ws.send(WsMessage::Text(
                json!({ "type": "session.created" }).to_string().into(),
            ))
            .await
            .unwrap();

            let _ = ws.next().await; // session.update
            ws.send(WsMessage::Text(
                json!({ "type": "session.updated" }).to_string().into(),
            ))
            .await
            .unwrap();

            while let Some(Ok(frame)) = ws.next().await {
                if let WsMessage::Text(t) = frame {
                    let v: Value = serde_json::from_str(t.as_str()).unwrap();
                    if v["type"] == "response.create" {
                        break;
                    }
                }
            }

            ws.send(WsMessage::Text(
                json!({
                    "type": "response.text.delta",
                    "delta": "[提问] Could you please introduce yourself?\n"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.text.delta",
                    "delta": "[命中:tpl-self-intro]"
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
            ws.send(WsMessage::Text(
                json!({
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "output": [{
                            "content": [{ "text": "[提问] Could you please introduce yourself?\n[命中:tpl-self-intro]" }]
                        }]
                    }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        });

        let wav = encode_wav_i16_mono(&vec![0.1f32; 1600], 16_000).unwrap();
        let provider = QwenOmniProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "qwen-audio-3.1-realtime-flash".into(),
            false,
            "sk-realtime-test".into(),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: wav,
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 100,
            },
            system_prompt: "test".into(),
            history: vec![],
            pre_transcribed: None,
            quick_qa_inline_enabled: true,
            cancel: CancellationToken::new(),
            event_tx: tx,
        };

        provider.stream_reply(req).await.unwrap();

        let mut transcript = None;
        let mut hit_id = None;
        let mut leaked_reply = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = Some(t),
                ReplyStreamEvent::QuickQaHit(id) => hit_id = Some(id),
                ReplyStreamEvent::TokenDelta(d) => leaked_reply.push_str(&d),
                _ => {}
            }
        }
        assert_eq!(
            transcript.as_deref(),
            Some("Could you please introduce yourself?")
        );
        assert_eq!(hit_id.as_deref(), Some("tpl-self-intro"));
        assert!(leaked_reply.is_empty(), "No hit marker should leak to UI: {leaked_reply}");
    }
}
