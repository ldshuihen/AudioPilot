use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::audio::encoder::EncodedAudio;
use crate::error::AppResult;

#[derive(Debug, Clone)]
pub struct HistoryTurn {
    pub role: String,
    pub content: String,
}

#[derive(Debug)]
pub struct AutoReplyRequest {
    pub audio: EncodedAudio,
    pub system_prompt: String,
    pub history: Vec<HistoryTurn>,
    pub cancel: CancellationToken,
    pub event_tx: mpsc::UnboundedSender<ReplyStreamEvent>,
}

#[derive(Debug, Clone)]
pub enum ReplyStreamEvent {
    TranscriptReady(String),
    TokenDelta(String),
    Usage {
        prompt_tokens: Option<i64>,
        output_tokens: Option<i64>,
    },
    Done {
        full_text: String,
    },
}

#[async_trait]
pub trait AiReplyProvider: Send + Sync {
    fn model_label(&self) -> String;
    async fn stream_reply(&self, req: AutoReplyRequest) -> AppResult<()>;
}
