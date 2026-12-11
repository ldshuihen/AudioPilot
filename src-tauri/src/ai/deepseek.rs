use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use reqwest::Client;
use serde_json::{json, Value};

use crate::ai::native_audio::{stream_openai_sse, stream_openai_sse_hit_only, truncate_err};
use crate::ai::provider::{AiReplyProvider, AutoReplyRequest, ReplyStreamEvent};
use crate::audio::encoder::EncodedAudio;
use crate::error::{AppError, AppResult};
use tokio_util::sync::CancellationToken;

/// Maps human-readable DeepSeek snapshot names (e.g. `DeepSeek-V4.1-Flash-1017`)
/// to the official DeepSeek API model identifier (`deepseek-flash`).
pub fn resolve_deepseek_api_model(configured: &str) -> String {
    let trimmed = configured.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("deepseek-v4.1-flash") || lower == "deepseek-flash" {
        "deepseek-flash".to_string()
    } else if lower.starts_with("deepseek-v4-pro") || lower == "deepseek-v4-pro" {
        "deepseek-v4-pro".to_string()
    } else if trimmed.is_empty() {
        "deepseek-flash".to_string()
    } else {
        trimmed.to_string()
    }
}

/// First-class DeepSeek End-to-End Voice Auto-Reply Provider:
/// 1. Speech-to-Text via `POST {base_url}/tools/asr` (16-bit PCM WAV or Ogg Opus, auto-language)
/// 2. Streaming Chat Reply via `POST {base_url}/chat/completions` (`deepseek-flash` / DeepSeek-V4.1-Flash-1017)
pub struct DeepSeekProvider {
    client: Client,
    base_url: String,
    configured_model: String,
    reasoning_effort: String,
    api_key: String,
}

/// Reusable DeepSeek `/tools/asr` speech-to-text helper (also used by Quick Q&A pre-check interception).
pub async fn transcribe_deepseek_asr(
    client: &Client,
    base_url: &str,
    api_key: &str,
    audio: &EncodedAudio,
    cancel: &CancellationToken,
) -> AppResult<String> {
    if api_key.trim().is_empty() {
        return Err(AppError::Ai(
            "未配置 DeepSeek API Key（请在「设置 -> OS 安全凭据库」填写 DeepSeek API Key）"
                .into(),
        ));
    }

    let url = format!("{}/tools/asr", base_url.trim_end_matches('/'));
    let filename = format!("recording.{}", audio.format.file_extension());
    let file_part = Part::bytes(audio.bytes.clone())
        .file_name(filename)
        .mime_str(audio.format.mime_type())
        .map_err(|e| AppError::Ai(format!("Invalid MIME type: {e}")))?;

    // DeepSeek /v1/tools/asr only requires multipart `file` and auto-detects 20+ languages
    let form = Form::new().part("file", file_part);

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::Cancelled),
        res = client
            .post(&url)
            .bearer_auth(api_key)
            .multipart(form)
            .send() => res?,
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(AppError::Ai(format!(
            "DeepSeek ASR error ({status}): {}",
            truncate_err(&text)
        )));
    }

    let body_text = resp.text().await?;
    let val: Value = serde_json::from_str(&body_text)
        .map_err(|e| AppError::Ai(format!("Invalid DeepSeek ASR JSON: {e}")))?;

    Ok(val
        .get("text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string())
}

impl DeepSeekProvider {
    pub fn new(
        client: Client,
        base_url: String,
        configured_model: String,
        reasoning_effort: String,
        api_key: String,
    ) -> Self {
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            configured_model,
            reasoning_effort,
            api_key,
        }
    }

    async fn transcribe(&self, req: &AutoReplyRequest) -> AppResult<String> {
        transcribe_deepseek_asr(
            &self.client,
            &self.base_url,
            &self.api_key,
            &req.audio,
            &req.cancel,
        )
        .await
    }
}

#[async_trait]
impl AiReplyProvider for DeepSeekProvider {
    fn model_label(&self) -> String {
        let api_model = resolve_deepseek_api_model(&self.configured_model);
        if self.configured_model.eq_ignore_ascii_case(&api_model) {
            format!("deepseek:{api_model}")
        } else {
            format!("{} ({api_model})", self.configured_model)
        }
    }

    async fn stream_reply(&self, req: AutoReplyRequest) -> AppResult<()> {
        // 1. Reuse pre-transcribed text from Quick Q&A pre-check if present, otherwise call DeepSeek ASR
        let transcript = if let Some(pre) = req
            .pre_transcribed
            .as_ref()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            pre.to_string()
        } else {
            let t = self.transcribe(&req).await?;
            if t.is_empty() {
                return Err(AppError::Ai(
                    "DeepSeek ASR 未识别到有效语音内容（可能为静音），已跳过回复".into(),
                ));
            }
            let _ = req
                .event_tx
                .send(ReplyStreamEvent::TranscriptReady(t.clone()));
            t
        };

        // 2. Stream reply from DeepSeek-V4.1-Flash-1017 (`deepseek-flash`)
        let api_model = resolve_deepseek_api_model(&self.configured_model);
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
        messages.push(json!({
            "role": "user",
            "content": transcript
        }));

        let mut body = json!({
            "model": api_model,
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true }
        });

        let effort = self.reasoning_effort.trim().to_ascii_lowercase();
        if matches!(effort.as_str(), "low" | "high" | "max") {
            body["reasoning_effort"] = json!(effort);
        }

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
                "DeepSeek Chat error ({status}): {}",
                truncate_err(&text)
            )));
        }

        if req.quick_qa_inline_enabled {
            stream_openai_sse_hit_only(resp, req.cancel, req.event_tx).await
        } else {
            stream_openai_sse(resp, req.cancel, req.event_tx).await
        }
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

    #[test]
    fn test_resolve_deepseek_model_aliases() {
        assert_eq!(
            resolve_deepseek_api_model("DeepSeek-V4.1-Flash-1017"),
            "deepseek-flash"
        );
        assert_eq!(resolve_deepseek_api_model("deepseek-flash"), "deepseek-flash");
        assert_eq!(
            resolve_deepseek_api_model("DeepSeek-V4-Pro"),
            "deepseek-v4-pro"
        );
        assert_eq!(resolve_deepseek_api_model("deepseek-chat"), "deepseek-chat");
    }

    #[tokio::test]
    async fn test_deepseek_asr_and_flash_sse_streaming() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            // Request 1: POST /tools/asr
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n1 = s1.read(&mut buf).await.unwrap();
            let req1 = String::from_utf8_lossy(&buf[..n1]);
            assert!(req1.starts_with("POST /tools/asr "));

            let asr_json = r#"{"request_id":"req-1","text":"请介绍Audacity录音架构","duration_ms":1200}"#;
            let r1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                asr_json.len(),
                asr_json
            );
            s1.write_all(r1.as_bytes()).await.unwrap();

            // Request 2: POST /chat/completions with reasoning_content + content chunks
            let (mut s2, _) = listener.accept().await.unwrap();
            let n2 = s2.read(&mut buf).await.unwrap();
            let req2 = String::from_utf8_lossy(&buf[..n2]);
            assert!(req2.contains("\"model\":\"deepseek-flash\""));
            assert!(req2.contains("\"reasoning_effort\":\"low\""));

            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":null,\"reasoning_content\":\"思考中...\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Audacity 使用 \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"PortAudio + 无锁环形缓冲。\"}}],\"usage\":{\"prompt_tokens\":25,\"completion_tokens\":14}}\n\n",
                "data: [DONE]\n\n"
            );
            let r2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            s2.write_all(r2.as_bytes()).await.unwrap();
        });

        let provider = DeepSeekProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "DeepSeek-V4.1-Flash-1017".into(),
            "low".into(),
            "sk-test".into(),
        );
        assert_eq!(
            provider.model_label(),
            "DeepSeek-V4.1-Flash-1017 (deepseek-flash)"
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: vec![1, 2, 3, 4],
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 1200,
            },
            system_prompt: "简洁回复".into(),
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
        assert_eq!(transcript, "请介绍Audacity录音架构");
        assert_eq!(reply, "Audacity 使用 PortAudio + 无锁环形缓冲。");
    }
}
