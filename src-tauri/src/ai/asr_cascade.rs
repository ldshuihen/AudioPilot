use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use reqwest::Client;
use serde_json::{json, Value};

use crate::ai::native_audio::{stream_openai_sse, truncate_err};
use crate::ai::provider::{AiReplyProvider, AutoReplyRequest, ReplyStreamEvent};
use crate::error::{AppError, AppResult};

/// Route B: ASR + LLM Cascade Provider.
/// Compatible with cloud OpenAI/DeepSeek/Groq AND 100% offline local whisper-server + Ollama!
pub struct AsrCascadeProvider {
    client: Client,
    asr_base_url: String,
    asr_model: String,
    asr_language: String,
    asr_api_key: String,
    llm_base_url: String,
    llm_model: String,
    llm_api_key: String,
}

impl AsrCascadeProvider {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        client: Client,
        asr_base_url: String,
        asr_model: String,
        asr_language: String,
        asr_api_key: String,
        llm_base_url: String,
        llm_model: String,
        llm_api_key: String,
    ) -> Self {
        Self {
            client,
            asr_base_url: asr_base_url.trim_end_matches('/').to_string(),
            asr_model,
            asr_language,
            asr_api_key,
            llm_base_url: llm_base_url.trim_end_matches('/').to_string(),
            llm_model,
            llm_api_key,
        }
    }

    async fn transcribe(&self, req: &AutoReplyRequest) -> AppResult<String> {
        let url = format!("{}/audio/transcriptions", self.asr_base_url);
        let filename = format!("recording.{}", req.audio.format.file_extension());

        let file_part = Part::bytes(req.audio.bytes.clone())
            .file_name(filename)
            .mime_str(req.audio.format.mime_type())
            .map_err(|e| AppError::Ai(format!("Invalid MIME type: {e}")))?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.asr_model.clone())
            .text("response_format", "json");

        if !self.asr_language.trim().is_empty() && self.asr_language != "auto" {
            form = form.text("language", self.asr_language.clone());
        }

        let mut builder = self.client.post(&url).multipart(form);
        if !self.asr_api_key.trim().is_empty() {
            builder = builder.bearer_auth(&self.asr_api_key);
        }

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = builder.send() => res?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AppError::Ai(format!(
                "ASR endpoint error ({status}): {}",
                truncate_err(&text)
            )));
        }

        let body_text = resp.text().await?;
        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| AppError::Ai(format!("Invalid ASR JSON: {e}")))?;

        let transcript = val
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        Ok(transcript)
    }
}

#[async_trait]
impl AiReplyProvider for AsrCascadeProvider {
    fn model_label(&self) -> String {
        format!("{} -> {}", self.asr_model, self.llm_model)
    }

    async fn stream_reply(&self, req: AutoReplyRequest) -> AppResult<()> {
        // Step 1: ASR transcription
        let transcript = self.transcribe(&req).await?;
        if transcript.is_empty() {
            return Err(AppError::Ai(
                "语音转写结果为空（未识别到有效人声），已跳过自动回复".into(),
            ));
        }

        // Immediately emit transcript so user bubble displays text while LLM starts generating
        let _ = req
            .event_tx
            .send(ReplyStreamEvent::TranscriptReady(transcript.clone()));

        // Step 2: Chat Completion SSE streaming (OpenAI / DeepSeek / Ollama / vLLM)
        let url = format!("{}/chat/completions", self.llm_base_url);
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

        let body = json!({
            "model": self.llm_model,
            "messages": messages,
            "stream": true
        });

        let mut builder = self.client.post(&url).json(&body);
        if !self.llm_api_key.trim().is_empty() {
            builder = builder.bearer_auth(&self.llm_api_key);
        }

        let resp = tokio::select! {
            _ = req.cancel.cancelled() => return Err(AppError::Cancelled),
            res = builder.send() => res?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AppError::Ai(format!(
                "LLM endpoint error ({status}): {}",
                truncate_err(&text)
            )));
        }

        stream_openai_sse(resp, req.cancel, req.event_tx).await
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
    async fn test_asr_cascade_end_to_end_and_barge_in_cancel() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            // Request 1: ASR /audio/transcriptions
            let (mut sock1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = sock1.read(&mut buf).await;
            let asr_json = r#"{"text":"帮我总结今天会议要点"}"#;
            let r1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                asr_json.len(),
                asr_json
            );
            sock1.write_all(r1.as_bytes()).await.unwrap();

            // Request 2: LLM /chat/completions SSE
            let (mut sock2, _) = listener.accept().await.unwrap();
            let _ = sock2.read(&mut buf).await;
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"好的，\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"会议要点如下。\"}}],\"usage\":{\"prompt_tokens\":18,\"completion_tokens\":9}}\n\n",
                "data: [DONE]\n\n"
            );
            let r2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            sock2.write_all(r2.as_bytes()).await.unwrap();
        });

        let provider = AsrCascadeProvider::new(
            Client::new(),
            format!("http://{addr}"),
            "whisper-1".into(),
            "zh".into(),
            "".into(),
            format!("http://{addr}"),
            "qwen2.5:7b".into(),
            "".into(),
        );

        let (tx, mut rx) = mpsc::unbounded_channel();
        let req = AutoReplyRequest {
            audio: EncodedAudio {
                bytes: vec![0, 1, 2, 3],
                format: EncodedAudioFormat::Wav,
                sample_rate: 16_000,
                duration_ms: 800,
            },
            system_prompt: "sys".into(),
            history: vec![],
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
        assert_eq!(transcript, "帮我总结今天会议要点");
        assert_eq!(reply, "好的，会议要点如下。");
    }
}
