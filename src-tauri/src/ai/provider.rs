use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::audio::encoder::EncodedAudio;
use crate::error::AppResult;

pub const MULTIMODAL_PLAIN_USER_PROMPT: &str =
    "请严格按照系统提示词与已激活技能的要求处理这段语音。";

/// User-turn instruction appended for direct multimodal-audio models (Qwen Omni, Gemini, GPT-4o Audio)
/// that do not run a separate ASR pass. Line 1 is intercepted by `TranscriptPrefixSplitter` and routed
/// into `ReplyStreamEvent::TranscriptReady`, leaving line 2+ as the clean assistant reply body.
pub const MULTIMODAL_QUESTION_USER_PROMPT: &str =
    "请严格按照系统提示词与已激活技能的要求处理这段语音。\n\
     【客户端展示协议（优先于“不复述问题”约束）】请务必在输出的第 1 行单独输出：`[提问] 听到的提问者问题原话` 并换行（该行会被客户端自动提取到顶部提问栏，不会算作回答正文）；从第 2 行起严格按系统提示词直接输出简洁回答正文（若命中系统提示词中的固定问答语义协议，则第 2 行只输出 `[命中:对应id]` 并立即停止）。";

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
    pub pre_transcribed: Option<String>,
    /// When true, providers also parse an inline `[命中:<rule_id>]` directive (Plan B semantic routing)
    /// into `ReplyStreamEvent::QuickQaHit`.
    pub quick_qa_inline_enabled: bool,
    pub cancel: CancellationToken,
    pub event_tx: mpsc::UnboundedSender<ReplyStreamEvent>,
}

#[derive(Debug, Clone)]
pub enum ReplyStreamEvent {
    TranscriptReady(String),
    /// Emitted when the model detects a Plan B fixed Q&A semantic match (`[命中:<rule_id>]`).
    /// The pipeline immediately cancels the model stream and swaps in the local preset answer.
    QuickQaHit(String),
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

const QUESTION_PREFIXES: &[&str] = &[
    "[提问]",
    "【提问】",
    "[问题]",
    "【问题】",
    "提问：",
    "提问:",
    "问题：",
    "问题:",
];

const HIT_PREFIXES: &[&str] = &[
    "[命中:",
    "[命中：",
    "【命中:",
    "【命中：",
    "[HIT:",
    "[hit:",
    "[Hit:",
];

const ANSWER_PREFIXES: &[&str] = &[
    "[回答]",
    "【回答】",
    "[答]",
    "【答】",
    "回答：",
    "回答:",
    "答：",
    "答:",
];

const MAX_TRANSCRIPT_LINE_CHARS: usize = 260;
const MAX_HIT_TAG_CHARS: usize = 120;

#[derive(Debug)]
enum SplitterState {
    Detecting(String),
    ReadingTranscript(String),
    TrimmingBodyStart(String),
    ReadingHit(String),
    HitEmitted,
    Passthrough,
}

/// Streaming prefix splitter that:
/// 1. Extracts an optional first-line `[提问] ...` question transcript into `ReplyStreamEvent::TranscriptReady`.
/// 2. Detects an optional `[命中:<rule_id>]` (Plan B semantic fixed-Q&A trigger) on line 1 or line 2 and emits
///    `ReplyStreamEvent::QuickQaHit(rule_id)` while suppressing any trailing model output.
/// 3. Fails open immediately into `Passthrough` if the model starts directly with normal answer text.
#[derive(Debug)]
pub struct TranscriptPrefixSplitter {
    state: SplitterState,
    emitted_reply: String,
    detect_question: bool,
    emit_question_event: bool,
    detect_hit: bool,
}

impl Default for TranscriptPrefixSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscriptPrefixSplitter {
    /// Detects both `[提问] ...` and `[命中:<id>]` (for direct multimodal audio providers).
    pub fn new() -> Self {
        Self {
            state: SplitterState::Detecting(String::new()),
            emitted_reply: String::new(),
            detect_question: true,
            emit_question_event: true,
            detect_hit: true,
        }
    }

    /// Detects `[命中:<id>]` at line 1 or line 2 (for text-LLM routes that already have ASR).
    /// Also silently strips an optional leading `[提问] ...\n` line without overwriting the ASR transcript.
    pub fn hit_only() -> Self {
        Self {
            state: SplitterState::Detecting(String::new()),
            emitted_reply: String::new(),
            detect_question: true,
            emit_question_event: false,
            detect_hit: true,
        }
    }

    /// Returns true once a `[命中:<id>]` signal has been parsed and emitted.
    pub fn hit_emitted(&self) -> bool {
        matches!(self.state, SplitterState::HitEmitted)
    }

    pub fn push_delta(
        &mut self,
        delta: &str,
        event_tx: &mpsc::UnboundedSender<ReplyStreamEvent>,
    ) {
        if delta.is_empty() {
            return;
        }
        let mut pending = delta.to_string();
        loop {
            match &mut self.state {
                SplitterState::HitEmitted => return,
                SplitterState::Passthrough => {
                    self.emit_reply(&pending, event_tx);
                    return;
                }
                SplitterState::Detecting(buf) => {
                    buf.push_str(&pending);
                    pending.clear();
                    let trimmed = buf.trim_start();
                    if trimmed.is_empty() {
                        return;
                    }

                    if self.detect_hit {
                        if let Some(hit_prefix) =
                            HIT_PREFIXES.iter().find(|&&p| trimmed.starts_with(p))
                        {
                            let rest = trimmed[hit_prefix.len()..].to_string();
                            self.state = SplitterState::ReadingHit(String::new());
                            pending = rest;
                            continue;
                        }
                    }

                    if self.detect_question {
                        if let Some(matched_prefix) = QUESTION_PREFIXES
                            .iter()
                            .find(|&&p| trimmed.starts_with(p))
                        {
                            let rest = trimmed[matched_prefix.len()..].to_string();
                            self.state = SplitterState::ReadingTranscript(String::new());
                            pending = rest;
                            continue;
                        }
                    }

                    // Keep buffering only while `trimmed` is still a valid prefix of an enabled marker
                    let could_match_q = self.detect_question
                        && QUESTION_PREFIXES.iter().any(|&p| p.starts_with(trimmed));
                    let could_match_hit =
                        self.detect_hit && HIT_PREFIXES.iter().any(|&p| p.starts_with(trimmed));
                    if could_match_q || could_match_hit {
                        return;
                    }

                    // Model started directly with answer text -> fail open immediately
                    let flush = std::mem::take(buf);
                    self.state = SplitterState::Passthrough;
                    self.emit_reply(&flush, event_tx);
                    return;
                }
                SplitterState::ReadingTranscript(buf) => {
                    buf.push_str(&pending);
                    pending.clear();

                    if let Some(nl_idx) = buf.find('\n') {
                        let raw_q = buf[..nl_idx]
                            .trim()
                            .trim_start_matches([':', '：', ' ', '\t'])
                            .trim();
                        let is_placeholder = raw_q.is_empty()
                            || matches!(raw_q, "未识别" | "无法识别" | "无" | "空");
                        if self.emit_question_event && !is_placeholder {
                            let _ = event_tx
                                .send(ReplyStreamEvent::TranscriptReady(raw_q.to_string()));
                        }

                        let rest = buf[nl_idx + 1..].to_string();
                        self.state = SplitterState::TrimmingBodyStart(String::new());
                        pending = rest;
                        continue;
                    }

                    if buf.chars().count() > MAX_TRANSCRIPT_LINE_CHARS {
                        // Safety cap: model omitted newline -> release buffered text as reply
                        let flush = std::mem::take(buf);
                        self.state = SplitterState::Passthrough;
                        self.emit_reply(&flush, event_tx);
                    }
                    return;
                }
                SplitterState::TrimmingBodyStart(buf) => {
                    buf.push_str(&pending);
                    pending.clear();

                    let trimmed = buf.trim_start_matches(['\r', '\n', ' ', '\t']);
                    if trimmed.is_empty() {
                        buf.clear();
                        return;
                    }

                    // Plan B: check if line 2 starts with `[命中:<rule_id>]`!
                    if self.detect_hit {
                        if let Some(hit_prefix) =
                            HIT_PREFIXES.iter().find(|&&p| trimmed.starts_with(p))
                        {
                            let rest = trimmed[hit_prefix.len()..].to_string();
                            self.state = SplitterState::ReadingHit(String::new());
                            pending = rest;
                            continue;
                        }
                    }

                    if let Some(ans_prefix) = ANSWER_PREFIXES
                        .iter()
                        .find(|&&p| trimmed.starts_with(p))
                    {
                        let body_start = trimmed[ans_prefix.len()..]
                            .trim_start_matches([':', '：', ' ', '\t'])
                            .to_string();
                        self.state = SplitterState::Passthrough;
                        if !body_start.is_empty() {
                            self.emit_reply(&body_start, event_tx);
                        }
                        return;
                    }

                    let could_match_ans = ANSWER_PREFIXES.iter().any(|&p| p.starts_with(trimmed));
                    let could_match_hit =
                        self.detect_hit && HIT_PREFIXES.iter().any(|&p| p.starts_with(trimmed));
                    if could_match_ans || could_match_hit {
                        let owned = trimmed.to_string();
                        *buf = owned;
                        return;
                    }

                    let body_start = trimmed.to_string();
                    self.state = SplitterState::Passthrough;
                    self.emit_reply(&body_start, event_tx);
                    return;
                }
                SplitterState::ReadingHit(buf) => {
                    buf.push_str(&pending);
                    pending.clear();

                    if let Some(end_idx) = buf.find([']', '】', '\n']) {
                        let rule_token = buf[..end_idx]
                            .trim()
                            .trim_matches(['"', '\'', '`', ' ']);
                        if !rule_token.is_empty() {
                            let _ = event_tx
                                .send(ReplyStreamEvent::QuickQaHit(rule_token.to_string()));
                            self.state = SplitterState::HitEmitted;
                            return;
                        }
                        // Empty hit tag -> fail open with remaining text
                        let rest = buf[end_idx + 1..].trim_start().to_string();
                        self.state = SplitterState::Passthrough;
                        if !rest.is_empty() {
                            self.emit_reply(&rest, event_tx);
                        }
                        return;
                    }

                    if buf.chars().count() > MAX_HIT_TAG_CHARS {
                        let flush = std::mem::take(buf);
                        self.state = SplitterState::Passthrough;
                        self.emit_reply(&flush, event_tx);
                    }
                    return;
                }
            }
        }
    }

    pub fn finish(mut self, event_tx: &mpsc::UnboundedSender<ReplyStreamEvent>) -> String {
        match std::mem::replace(&mut self.state, SplitterState::Passthrough) {
            SplitterState::HitEmitted => {}
            SplitterState::ReadingHit(buf) => {
                let rule_token = buf
                    .trim()
                    .trim_end_matches([']', '】'])
                    .trim()
                    .trim_matches(['"', '\'', '`', ' ']);
                if !rule_token.is_empty() {
                    let _ = event_tx.send(ReplyStreamEvent::QuickQaHit(rule_token.to_string()));
                }
            }
            SplitterState::Detecting(buf) => {
                if !buf.is_empty() {
                    self.emit_reply(&buf, event_tx);
                }
            }
            SplitterState::ReadingTranscript(buf) => {
                let clean = buf.trim().trim_start_matches([':', '：', ' ', '\t']).trim();
                if !clean.is_empty() {
                    self.emit_reply(clean, event_tx);
                }
            }
            SplitterState::TrimmingBodyStart(buf) => {
                let clean = buf.trim_start_matches(['\r', '\n', ' ', '\t']);
                if !clean.is_empty() {
                    self.emit_reply(clean, event_tx);
                }
            }
            SplitterState::Passthrough => {}
        }
        self.emitted_reply
    }

    fn emit_reply(&mut self, text: &str, event_tx: &mpsc::UnboundedSender<ReplyStreamEvent>) {
        if text.is_empty() {
            return;
        }
        self.emitted_reply.push_str(text);
        if self.detect_hit && self.emitted_reply.chars().count() <= 400 {
            if let Some(hit_id) = extract_inline_hit_tag(&self.emitted_reply) {
                let _ = event_tx.send(ReplyStreamEvent::QuickQaHit(hit_id));
                self.state = SplitterState::HitEmitted;
                return;
            }
        }
        let _ = event_tx.send(ReplyStreamEvent::TokenDelta(text.to_string()));
    }
}

fn extract_inline_hit_tag(text: &str) -> Option<String> {
    for &prefix in HIT_PREFIXES {
        if let Some(start) = text.find(prefix) {
            let after = &text[start + prefix.len()..];
            if let Some(end) = after.find([']', '】', '\n']) {
                let token = after[..end]
                    .trim()
                    .trim_matches(['"', '\'', '`', ' ']);
                if !token.is_empty() {
                    return Some(token.to_string());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transcript_prefix_splitter_extracts_question_across_chunk_boundaries() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut splitter = TranscriptPrefixSplitter::new();

        for chunk in [
            "[",
            "提",
            "问] ",
            "HashMap 为什么",
            "线程不安全？\n",
            "\n",
            "回答：",
            "核心原因是",
            "多线程并发扩容",
            "会导致数据覆盖或死循环。",
        ] {
            splitter.push_delta(chunk, &tx);
        }
        let final_reply = splitter.finish(&tx);
        drop(tx);

        let mut transcript = None;
        let mut reply = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = Some(t),
                ReplyStreamEvent::TokenDelta(d) => reply.push_str(&d),
                _ => {}
            }
        }

        assert_eq!(transcript.as_deref(), Some("HashMap 为什么线程不安全？"));
        assert_eq!(
            reply,
            "核心原因是多线程并发扩容会导致数据覆盖或死循环。"
        );
        assert_eq!(final_reply, reply);
    }

    #[test]
    fn test_transcript_prefix_splitter_extracts_question_and_plan_b_hit_tag() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut splitter = TranscriptPrefixSplitter::new();

        for chunk in [
            "[提问] 你本科是在哪儿读的呀？\n",
            "[命",
            "中:tpl-identity-school]",
            "多余内容应被忽略",
        ] {
            splitter.push_delta(chunk, &tx);
        }
        assert!(splitter.hit_emitted());
        let final_reply = splitter.finish(&tx);
        drop(tx);

        let mut transcript = None;
        let mut hit_id = None;
        let mut reply = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = Some(t),
                ReplyStreamEvent::QuickQaHit(id) => hit_id = Some(id),
                ReplyStreamEvent::TokenDelta(d) => reply.push_str(&d),
                _ => {}
            }
        }

        assert_eq!(transcript.as_deref(), Some("你本科是在哪儿读的呀？"));
        assert_eq!(hit_id.as_deref(), Some("tpl-identity-school"));
        assert!(reply.is_empty());
        assert!(final_reply.is_empty());
    }

    #[test]
    fn test_transcript_prefix_splitter_hit_only_mode() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut splitter = TranscriptPrefixSplitter::hit_only();

        splitter.push_delta("【命中：", &tx);
        splitter.push_delta("self-intro】", &tx);
        assert!(splitter.hit_emitted());
        let _ = splitter.finish(&tx);
        drop(tx);

        let mut hit_id = None;
        while let Ok(ev) = rx.try_recv() {
            if let ReplyStreamEvent::QuickQaHit(id) = ev {
                hit_id = Some(id);
            }
        }
        assert_eq!(hit_id.as_deref(), Some("self-intro"));

        // Also strips an optional `[提问] ...` line before `[命中:...]` without re-emitting TranscriptReady
        let (tx2, mut rx2) = mpsc::unbounded_channel();
        let mut splitter2 = TranscriptPrefixSplitter::hit_only();
        splitter2.push_delta("[提问] What is the most important thing in teamwork?\n", &tx2);
        splitter2.push_delta("[命中:qa-teamwork]", &tx2);
        assert!(splitter2.hit_emitted());
        let rem = splitter2.finish(&tx2);
        drop(tx2);
        assert!(rem.is_empty());

        let mut hit2 = None;
        let mut tr2 = None;
        let mut tok2 = String::new();
        while let Ok(ev) = rx2.try_recv() {
            match ev {
                ReplyStreamEvent::QuickQaHit(id) => hit2 = Some(id),
                ReplyStreamEvent::TranscriptReady(t) => tr2 = Some(t),
                ReplyStreamEvent::TokenDelta(d) => tok2.push_str(&d),
                _ => {}
            }
        }
        assert_eq!(hit2.as_deref(), Some("qa-teamwork"));
        assert_eq!(tr2, None);
        assert!(tok2.is_empty());
    }

    #[test]
    fn test_transcript_prefix_splitter_fails_open_when_no_prefix() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut splitter = TranscriptPrefixSplitter::new();

        splitter.push_delta("先说结论：", &tx);
        splitter.push_delta("Redis 持久化有 RDB 和 AOF。", &tx);
        let final_reply = splitter.finish(&tx);
        drop(tx);

        let mut transcript = None;
        let mut reply = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                ReplyStreamEvent::TranscriptReady(t) => transcript = Some(t),
                ReplyStreamEvent::TokenDelta(d) => reply.push_str(&d),
                _ => {}
            }
        }

        assert_eq!(transcript, None);
        assert_eq!(reply, "先说结论：Redis 持久化有 RDB 和 AOF。");
        assert_eq!(final_reply, reply);
    }
}
