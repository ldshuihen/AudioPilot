use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};

use crate::ai::provider::{
    AiReplyProvider, AutoReplyRequest, ReplyStreamEvent, TranscriptPrefixSplitter,
    MULTIMODAL_PLAIN_USER_PROMPT, MULTIMODAL_QUESTION_USER_PROMPT,
};
use crate::config::NativeAudioVendor;
use crate::error::{AppError, AppResult};

/// Route A: Native Multimodal Audio LLM provider (Gemini / GPT-4o Audio).
/// Sends audio directly to the model in a single RTT for lowest end-to-end latency and prosody awareness.
pub struct NativeAudioProvider {
    client: Client,
    vendor: NativeAudioVendor,
    base_url: String,
    model: String,
    api_key: String,
}

impl NativeAudioProvider {
    pub fn new(
        client: Client,
        vendor: NativeAudioVendor,
        base_url: String,
        model: String,
        api_key: String,
    ) -> Self {
        Self {
            client,
            vendor,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            api_key,
        }
    }

    async fn stream_gemini(&self, req: AutoReplyRequest) -> AppResult<()> {
        if self.api_key.trim().is_empty() {
            return Err(AppError::Ai(
                "未配置原生音频大模型 API Key（请在设置中填写 Gemini API Key 或切换为本地离线模式）".into(),
            ));
        }

        let url = format!(
            "{}/models/{}:streamGenerateContent?alt=sse&key={}",
            self.base_url, self.model, self.api_key
        );

        let mut contents = Vec::new();
        for turn in &req.history {
            let role = if turn.role == "assistant" { "model" } else { "user" };
            contents.push(json!({
                "role": role,
                "parts": [{ "text": turn.content }]
            }));
        }

        let has_pre_transcript = req
            .pre_transcribed
            .as_ref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let user_prompt_text = if has_pre_transcript {
            MULTIMODAL_PLAIN_USER_PROMPT
        } else {
            MULTIMODAL_QUESTION_USER_PROMPT
        };

        let audio_b64 = BASE64.encode(&req.audio.bytes);
        contents.push(json!({
            "role": "user",
            "parts": [
                { "text": user_prompt_text },
                {
                    "inlineData": {
                        "mimeType": req.audio.format.mime_type(),
                        "data": audio_b64
                    }
                }
            ]
        }));

        let mut body = json!({ "contents": contents });
        if !req.system_prompt.trim().is_empty() {
            body["systemInstruction"] = json!({
                "parts": [{ "text": req.system_prompt }]
            });
        }

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = self.client.post(&url).json(&body).send() => res?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AppError::Ai(format!(
                "Gemini API error ({status}): {}",
                truncate_err(&text)
            )));
        }

        let mut sse = resp.bytes_stream().eventsource();
        let mut full_text = String::new();
        let mut splitter = if !has_pre_transcript {
            Some(TranscriptPrefixSplitter::new())
        } else if req.quick_qa_inline_enabled {
            Some(TranscriptPrefixSplitter::hit_only())
        } else {
            None
        };
        let mut prompt_tokens = None;
        let mut output_tokens = None;

        'gemini_sse: loop {
            let next_ev = tokio::select! {
                _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
                ev = sse.next() => ev,
            };

            let Some(ev_res) = next_ev else {
                break;
            };

            let ev = ev_res.map_err(|e| AppError::Ai(format!("SSE parse error: {e}")))?;
            if ev.data.trim().is_empty() || ev.data.trim() == "[DONE]" {
                continue;
            }

            let val: Value = serde_json::from_str(&ev.data)
                .map_err(|e| AppError::Ai(format!("Invalid Gemini SSE JSON: {e}")))?;

            if let Some(parts) = val
                .pointer("/candidates/0/content/parts")
                .and_then(|v| v.as_array())
            {
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        if !t.is_empty() {
                            if let Some(sp) = splitter.as_mut() {
                                sp.push_delta(t, &req.event_tx);
                                if sp.hit_emitted() {
                                    break 'gemini_sse;
                                }
                            } else {
                                full_text.push_str(t);
                                let _ = req
                                    .event_tx
                                    .send(ReplyStreamEvent::TokenDelta(t.to_string()));
                            }
                        }
                    }
                }
            }

            if let Some(usage) = val.get("usageMetadata") {
                if let Some(p) = usage.get("promptTokenCount").and_then(|v| v.as_i64()) {
                    prompt_tokens = Some(p);
                }
                if let Some(o) = usage.get("candidatesTokenCount").and_then(|v| v.as_i64()) {
                    output_tokens = Some(o);
                }
            }
        }

        if let Some(sp) = splitter {
            full_text = sp.finish(&req.event_tx);
        }
        if prompt_tokens.is_some() || output_tokens.is_some() {
            let _ = req.event_tx.send(ReplyStreamEvent::Usage {
                prompt_tokens,
                output_tokens,
            });
        }
        let _ = req.event_tx.send(ReplyStreamEvent::Done { full_text });
        Ok(())
    }

    async fn stream_openai_audio(&self, req: AutoReplyRequest) -> AppResult<()> {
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

        let has_pre_transcript = req
            .pre_transcribed
            .as_ref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        let user_prompt_text = if has_pre_transcript {
            MULTIMODAL_PLAIN_USER_PROMPT
        } else {
            MULTIMODAL_QUESTION_USER_PROMPT
        };

        let audio_b64 = BASE64.encode(&req.audio.bytes);
        messages.push(json!({
            "role": "user",
            "content": [
                { "type": "text", "text": user_prompt_text },
                {
                    "type": "input_audio",
                    "input_audio": {
                        "data": audio_b64,
                        "format": req.audio.format.file_extension()
                    }
                }
            ]
        }));

        let body = json!({
            "model": self.model,
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true }
        });

        let mut builder = self.client.post(&url).json(&body);
        if !self.api_key.trim().is_empty() {
            builder = builder.bearer_auth(&self.api_key);
        }

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = builder.send() => res?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AppError::Ai(format!(
                "OpenAI Audio API error ({status}): {}",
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
}

#[async_trait]
impl AiReplyProvider for NativeAudioProvider {
    fn model_label(&self) -> String {
        match self.vendor {
            NativeAudioVendor::Gemini => format!("gemini:{}", self.model),
            NativeAudioVendor::OpenAiAudio => format!("openai-audio:{}", self.model),
        }
    }

    async fn stream_reply(&self, req: AutoReplyRequest) -> AppResult<()> {
        match self.vendor {
            NativeAudioVendor::Gemini => self.stream_gemini(req).await,
            NativeAudioVendor::OpenAiAudio => self.stream_openai_audio(req).await,
        }
    }
}

#[derive(Clone, Copy)]
enum SseSplitMode {
    Off,
    QuestionAndHit,
    HitOnly,
}

/// Reusable SSE parser for OpenAI-compatible chat completion streams (OpenAI, DeepSeek, Ollama, vLLM).
pub async fn stream_openai_sse(
    resp: reqwest::Response,
    cancel: tokio_util::sync::CancellationToken,
    event_tx: tokio::sync::mpsc::UnboundedSender<ReplyStreamEvent>,
) -> AppResult<()> {
    stream_openai_sse_inner(resp, cancel, event_tx, SseSplitMode::Off).await
}

/// Variant for direct multimodal-audio OpenAI-compatible endpoints (Qwen Omni / GPT-4o Audio)
/// that extracts an optional leading `[提问] ...` line into `ReplyStreamEvent::TranscriptReady`
/// and detects `[命中:<id>]` (Plan B semantic Quick Q&A) for instant stream abort.
pub async fn stream_openai_sse_with_transcript_split(
    resp: reqwest::Response,
    cancel: tokio_util::sync::CancellationToken,
    event_tx: tokio::sync::mpsc::UnboundedSender<ReplyStreamEvent>,
) -> AppResult<()> {
    stream_openai_sse_inner(resp, cancel, event_tx, SseSplitMode::QuestionAndHit).await
}

/// Variant for text-LLM endpoints when Plan B semantic Quick Q&A is enabled:
/// intercepts `[命中:<id>]` at stream start and aborts immediately without altering normal text replies.
pub async fn stream_openai_sse_hit_only(
    resp: reqwest::Response,
    cancel: tokio_util::sync::CancellationToken,
    event_tx: tokio::sync::mpsc::UnboundedSender<ReplyStreamEvent>,
) -> AppResult<()> {
    stream_openai_sse_inner(resp, cancel, event_tx, SseSplitMode::HitOnly).await
}

async fn stream_openai_sse_inner(
    resp: reqwest::Response,
    cancel: tokio_util::sync::CancellationToken,
    event_tx: tokio::sync::mpsc::UnboundedSender<ReplyStreamEvent>,
    split_mode: SseSplitMode,
) -> AppResult<()> {
    let mut sse = resp.bytes_stream().eventsource();
    let mut full_text = String::new();
    let mut splitter = match split_mode {
        SseSplitMode::Off => None,
        SseSplitMode::QuestionAndHit => Some(TranscriptPrefixSplitter::new()),
        SseSplitMode::HitOnly => Some(TranscriptPrefixSplitter::hit_only()),
    };
    let mut prompt_tokens = None;
    let mut output_tokens = None;

    loop {
        let next_ev = tokio::select! {
            _ = cancel.cancelled() => return Err(AppError::Cancelled),
            ev = sse.next() => ev,
        };

        let Some(ev_res) = next_ev else {
            break;
        };

        let ev = ev_res.map_err(|e| AppError::Ai(format!("SSE parse error: {e}")))?;
        let data = ev.data.trim();
        if data.is_empty() {
            continue;
        }
        if data == "[DONE]" {
            break;
        }

        let val: Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };

        if let Some(delta) = val
            .pointer("/choices/0/delta/content")
            .and_then(|v| v.as_str())
        {
            if !delta.is_empty() {
                if let Some(sp) = splitter.as_mut() {
                    sp.push_delta(delta, &event_tx);
                    if sp.hit_emitted() {
                        break;
                    }
                } else {
                    full_text.push_str(delta);
                    let _ = event_tx.send(ReplyStreamEvent::TokenDelta(delta.to_string()));
                }
            }
        }

        if let Some(usage) = val.get("usage") {
            if let Some(p) = usage.get("prompt_tokens").and_then(|v| v.as_i64()) {
                prompt_tokens = Some(p);
            }
            if let Some(o) = usage.get("completion_tokens").and_then(|v| v.as_i64()) {
                output_tokens = Some(o);
            }
        }
    }

    if let Some(sp) = splitter {
        full_text = sp.finish(&event_tx);
    }

    if prompt_tokens.is_some() || output_tokens.is_some() {
        let _ = event_tx.send(ReplyStreamEvent::Usage {
            prompt_tokens,
            output_tokens,
        });
    }
    let _ = event_tx.send(ReplyStreamEvent::Done { full_text });
    Ok(())
}

pub fn truncate_err(s: &str) -> String {
    if s.len() > 320 {
        format!("{}...", &s[..320])
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::encoder::{EncodedAudio, EncodedAudioFormat};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn test_gemini_native_audio_sse_streaming() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = sock.read(&mut buf).await;

            let sse_body = concat!(
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"你好，\"}]}}]}\n\n",
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"这是自动回复。\"}]}}],\"usageMetadata\":{\"promptTokenCount\":42,\"candidatesTokenCount\":12}}\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider = NativeAudioProvider::new(
            Client::new(),
            NativeAudioVendor::Gemini,
            format!("http://{addr}"),
            "gemini-2.5-flash".into(),
            "test-key".into(),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: vec![1, 2, 3, 4],
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 500,
            },
            system_prompt: "test".into(),
            history: vec![],
            pre_transcribed: None,
            quick_qa_inline_enabled: false,
            cancel: CancellationToken::new(),
            event_tx: tx,
        };

        provider.stream_reply(req).await.unwrap();

        let mut tokens = String::new();
        let mut done_text = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                ReplyStreamEvent::TokenDelta(t) => tokens.push_str(&t),
                ReplyStreamEvent::Done { full_text } => done_text = full_text,
                _ => {}
            }
        }
        assert_eq!(tokens, "你好，这是自动回复。");
        assert_eq!(done_text, "你好，这是自动回复。");
    }
}
