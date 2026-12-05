use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use reqwest::Client;
use serde_json::json;

use crate::ai::native_audio::{stream_openai_sse, truncate_err};
use crate::ai::provider::{AiReplyProvider, AutoReplyRequest};
use crate::error::{AppError, AppResult};

/// Ensures Qwen multimodal chat uses an audio-understanding Omni model.
/// If a pure TTS model (e.g. `qwen-audio-3.1-tts-flash`) is entered in the chat box,
/// it transparently routes speech understanding to `qwen3.8-omni-flash` while `qwen-audio-3.1-tts-flash`
/// handles voice synthesis in the TTS engine.
pub fn resolve_qwen_chat_model(configured: &str) -> String {
    let trimmed = configured.trim();
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty() || lower.contains("-tts-") || lower.ends_with("-tts") {
        "qwen3.8-omni-flash".to_string()
    } else {
        trimmed.to_string()
    }
}

/// First-class Alibaba Cloud DashScope Qwen Omni Multimodal Audio Provider.
/// Sends recorded WAV directly via DashScope OpenAI-compatible `input_audio` in a single RTT.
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

        // DashScope compatible-mode expects `data:;base64,<b64>` for input_audio.data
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
                    "text": "请严格按照系统提示词与已激活技能的要求处理这段语音。"
                }
            ]
        }));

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

        stream_openai_sse(resp, req.cancel, req.event_tx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::provider::ReplyStreamEvent;
    use crate::audio::encoder::{EncodedAudio, EncodedAudioFormat};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn test_resolve_qwen_chat_model_fallback_from_tts() {
        assert_eq!(
            resolve_qwen_chat_model("qwen-audio-3.1-tts-flash"),
            "qwen3.8-omni-flash"
        );
        assert_eq!(
            resolve_qwen_chat_model("qwen3.8-omni-flash"),
            "qwen3.8-omni-flash"
        );
        assert_eq!(
            resolve_qwen_chat_model("qwen3.5-omni-plus"),
            "qwen3.5-omni-plus"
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
}
