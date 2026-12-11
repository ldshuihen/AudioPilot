use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::error::{AppError, AppResult};

/// Minimum classifier confidence required for `semantic_router` mode to intercept and return a local preset answer.
/// Calibrated at 0.65: rejects unrelated technical questions (`null` / <0.65) while reliably catching
/// paraphrased spoken questions and noisy ASR transcripts after semantic intent reconstruction.
pub const SEMANTIC_ROUTER_MIN_CONFIDENCE: f32 = 0.65;

#[derive(Debug, Clone)]
pub struct SemanticRouterMatch {
    pub rule: QuickQaRule,
    pub confidence: f32,
    pub reason: String,
}

/// A single local fixed Q&A rule stored in `<data_dir>/quick_qa.json` (never committed or bundled).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct QuickQaRule {
    pub id: String,
    pub title: String,
    /// Natural-language description of when this fixed answer should trigger (used by Plan B semantic routing).
    /// Note: ONLY `id`, `title`, `trigger_description` and optional keyword hints are sent for intent detection;
    /// `answer` is NEVER sent to the LLM.
    pub trigger_description: String,
    /// Match expressions (OR across entries; `+` inside an entry means AND, leading `=` means exact match).
    /// Example: `["毕业院校", "哪个学校", "毕业+学校", "学历"]`.
    pub keywords: Vec<String>,
    pub answer: String,
    /// Whether this rule participates in automatic voice transcript matching.
    pub enabled: bool,
    /// Whether to display a 1-click quick trigger chip on the floating Overlay HUD & main window.
    pub show_quick_button: bool,
    /// Optional global shortcut (e.g. `Alt+1`, `Alt+2`) to push this answer instantly in 0ms.
    pub hotkey: String,
    /// Anti-false-positive guard (used in keyword mode): skip auto-matching when normalized question exceeds this char count (0 = unlimited).
    pub max_question_chars: usize,
    /// Higher priority rules are evaluated first.
    pub priority: i32,
}

impl Default for QuickQaRule {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            title: String::new(),
            trigger_description: String::new(),
            keywords: Vec::new(),
            answer: String::new(),
            enabled: true,
            show_quick_button: true,
            hotkey: String::new(),
            max_question_chars: 36,
            priority: 10,
        }
    }
}

/// Lightweight summary pushed to the floating Overlay HUD for 1-click quick buttons.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QuickQaButtonItem {
    pub id: String,
    pub title: String,
    pub hotkey: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QuickQaConfig {
    /// Master switch for automatic voice interception.
    pub auto_match_enabled: bool,
    /// Trigger strategy:
    /// - `"semantic_router"` (recommended default): ASR transcribes the exact question first, then an isolated `temperature=0` text classifier judges match vs `null` (with `confidence >= 0.80`) before calling the main LLM.
    /// - `"semantic_inline"` (Plan B): main model directly judges intent inline and emits `[命中:<id>]`.
    /// - `"keyword_asr"`: pre-check lightweight ASR + local keyword matching before calling main model.
    pub match_mode: String,
    /// Pre-check lightweight ASR source (used in `semantic_router` & `keyword_asr`):
    /// `"auto"` | `"qwen_asr"` | `"deepseek"` | `"custom_asr"` | `"off"`.
    pub asr_precheck_mode: String,
    pub rules: Vec<QuickQaRule>,
}

impl Default for QuickQaConfig {
    fn default() -> Self {
        Self {
            auto_match_enabled: true,
            match_mode: "semantic_router".to_string(),
            asr_precheck_mode: "auto".to_string(),
            rules: default_template_rules(),
        }
    }
}

/// Privacy-safe starter examples (disabled by default so they never trigger until the user edits and enables them).
fn default_template_rules() -> Vec<QuickQaRule> {
    vec![
        QuickQaRule {
            id: "tpl-identity-school".to_string(),
            title: "姓名与学校（示例）".to_string(),
            trigger_description: "当对方询问我的真实姓名、怎么称呼、本科/硕士毕业学校、学历或专业背景时触发（注意：如果对方只是在问在校期间做过的某个技术项目细节，不要触发）".to_string(),
            keywords: vec![
                "叫什么名字".to_string(),
                "怎么称呼".to_string(),
                "哪个学校".to_string(),
                "毕业院校".to_string(),
                "哪所大学".to_string(),
                "毕业+学校".to_string(),
            ],
            answer: "（示例模板：请点击编辑替换为你的真实姓名、毕业学校与专业后开启）".to_string(),
            enabled: false,
            show_quick_button: false,
            hotkey: "Alt+1".to_string(),
            max_question_chars: 30,
            priority: 20,
        },
        QuickQaRule {
            id: "tpl-self-intro".to_string(),
            title: "自我介绍（示例）".to_string(),
            trigger_description: "当对方让我做一个自我介绍、简单介绍一下自己或个人工作与学习经历时触发".to_string(),
            keywords: vec![
                "自我介绍".to_string(),
                "介绍一下你自己".to_string(),
                "介绍一下自己".to_string(),
                "简单介绍+自己".to_string(),
            ],
            answer: "（示例模板：请点击编辑填入你的 1 分钟标准自我介绍稿后开启）".to_string(),
            enabled: false,
            show_quick_button: false,
            hotkey: "Alt+2".to_string(),
            max_question_chars: 32,
            priority: 15,
        },
    ]
}

#[derive(Debug, Clone, Serialize)]
pub struct QuickQaMatchResult {
    pub rule: QuickQaRule,
    pub matched_expression: String,
    pub normalized_question: String,
}

/// Normalizes Chinese/English text by lowercasing ASCII and removing spaces and punctuation.
pub fn normalize_for_match(input: &str) -> String {
    input
        .chars()
        .filter(|c| !c.is_whitespace() && !is_match_punctuation(*c))
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn is_match_punctuation(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | '?'
            | '!'
            | ';'
            | ':'
            | '"'
            | '\''
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '-'
            | '_'
            | '/'
            | '\\'
            | '~'
            | '`'
            | '，'
            | '。'
            | '？'
            | '！'
            | '、'
            | '；'
            | '：'
            | '“'
            | '”'
            | '‘'
            | '’'
            | '（'
            | '）'
            | '【'
            | '】'
            | '《'
            | '》'
            | '—'
            | '…'
            | '·'
    )
}

/// Evaluates whether a single rule matches the normalized question text.
/// Returns the matched keyword expression if matched.
pub fn match_rule_expression(rule: &QuickQaRule, normalized_q: &str) -> Option<String> {
    if !rule.enabled || rule.answer.trim().is_empty() || normalized_q.is_empty() {
        return None;
    }
    if rule.max_question_chars > 0 && normalized_q.chars().count() > rule.max_question_chars {
        return None;
    }

    for raw_expr in &rule.keywords {
        let expr = raw_expr.trim();
        if expr.is_empty() {
            continue;
        }
        // Exact normalized match with leading '='
        if let Some(exact_raw) = expr.strip_prefix('=') {
            let exact_norm = normalize_for_match(exact_raw);
            if !exact_norm.is_empty() && normalized_q == exact_norm {
                return Some(expr.to_string());
            }
            continue;
        }

        // AND-group match when '+' is present (e.g. "毕业+学校")
        if expr.contains('+') {
            let parts: Vec<String> = expr
                .split('+')
                .map(normalize_for_match)
                .filter(|s| !s.is_empty())
                .collect();
            if !parts.is_empty() && parts.iter().all(|p| normalized_q.contains(p.as_str())) {
                return Some(expr.to_string());
            }
            continue;
        }

        let norm_kw = normalize_for_match(expr);
        if !norm_kw.is_empty() && normalized_q.contains(norm_kw.as_str()) {
            return Some(expr.to_string());
        }
    }
    None
}

/// Matches a transcript against all enabled rules sorted by `priority DESC`.
pub fn match_quick_qa_rules(
    rules: &[QuickQaRule],
    transcript: &str,
) -> Option<QuickQaMatchResult> {
    let normalized_q = normalize_for_match(transcript);
    if normalized_q.is_empty() {
        return None;
    }

    let mut ordered: Vec<&QuickQaRule> = rules.iter().filter(|r| r.enabled).collect();
    ordered.sort_by(|a, b| b.priority.cmp(&a.priority));

    for rule in ordered {
        if let Some(expr) = match_rule_expression(rule, &normalized_q) {
            return Some(QuickQaMatchResult {
                rule: rule.clone(),
                matched_expression: expr,
                normalized_question: normalized_q,
            });
        }
    }
    None
}

/// Persistent local store for fixed Q&A rules (`<data_dir>/quick_qa.json`).
#[derive(Clone)]
pub struct QuickQaStore {
    path: PathBuf,
    data: Arc<RwLock<QuickQaConfig>>,
}

impl QuickQaStore {
    pub fn load_or_default(path: PathBuf) -> AppResult<Self> {
        let cfg = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            serde_json::from_str::<QuickQaConfig>(&raw).unwrap_or_default()
        } else {
            let default_cfg = QuickQaConfig::default();
            save_json(&path, &default_cfg)?;
            default_cfg
        };
        Ok(Self {
            path,
            data: Arc::new(RwLock::new(cfg)),
        })
    }

    pub fn snapshot(&self) -> QuickQaConfig {
        self.data.read().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn save(&self, mut next: QuickQaConfig) -> AppResult<QuickQaConfig> {
        // Normalize IDs (assign UUID for new or duplicate IDs), trim fields, and drop empty keywords
        let mut seen_ids = std::collections::HashSet::new();
        for rule in &mut next.rules {
            let trimmed_id = rule.id.trim().to_string();
            if trimmed_id.is_empty() || !seen_ids.insert(trimmed_id.clone()) {
                let fresh = Uuid::new_v4().to_string();
                seen_ids.insert(fresh.clone());
                rule.id = fresh;
            } else {
                rule.id = trimmed_id;
            }
            rule.title = rule.title.trim().to_string();
            rule.trigger_description = rule.trigger_description.trim().to_string();
            rule.hotkey = rule.hotkey.trim().to_string();
            rule.keywords = rule
                .keywords
                .iter()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
                .collect();
        }
        let m = next.match_mode.trim().to_ascii_lowercase();
        if m != "semantic_router" && m != "semantic_inline" && m != "keyword_asr" {
            next.match_mode = "semantic_router".to_string();
        } else {
            next.match_mode = m;
        }
        if next.asr_precheck_mode.trim().is_empty() {
            next.asr_precheck_mode = "auto".to_string();
        }
        save_json(&self.path, &next)?;
        if let Ok(mut guard) = self.data.write() {
            *guard = next.clone();
        }
        Ok(next)
    }

    pub fn get_rule(&self, rule_id: &str) -> Option<QuickQaRule> {
        self.data
            .read()
            .ok()
            .and_then(|g| g.rules.iter().find(|r| r.id == rule_id).cloned())
    }

    /// Resolves a model-emitted `[命中:<token>]` identifier back to an enabled rule.
    /// Matches by exact `id` first, then falls back to normalized `title` for extra resilience.
    pub fn resolve_hit_rule(&self, raw_token: &str) -> Option<QuickQaRule> {
        let clean = raw_token
            .trim()
            .trim_matches(['"', '\'', '`', ' ', '「', '」', '《', '》']);
        if clean.is_empty() {
            return None;
        }
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled {
            return None;
        }
        let active: Vec<&QuickQaRule> = cfg
            .rules
            .iter()
            .filter(|r| r.enabled && !r.answer.trim().is_empty())
            .collect();

        if let Some(exact) = active
            .iter()
            .find(|r| r.id.eq_ignore_ascii_case(clean))
        {
            return Some((*exact).clone());
        }

        let norm_tok = normalize_for_match(clean);
        if norm_tok.is_empty() {
            return None;
        }
        active
            .into_iter()
            .find(|r| normalize_for_match(&r.title) == norm_tok)
            .cloned()
    }

    /// Builds the compact, privacy-safe Plan B semantic routing block injected into System Prompt.
    /// Contains ONLY `id`, `title`, `trigger_description`, and optional keyword hints — NEVER `answer`!
    pub fn build_semantic_routing_prompt(&self) -> Option<String> {
        self.build_semantic_routing_prompt_with_options(false)
    }

    pub fn build_semantic_routing_prompt_with_options(
        &self,
        include_question_line: bool,
    ) -> Option<String> {
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled || cfg.match_mode == "keyword_asr" {
            return None;
        }
        let mut active: Vec<&QuickQaRule> = cfg
            .rules
            .iter()
            .filter(|r| {
                r.enabled
                    && !r.answer.trim().is_empty()
                    && (!r.trigger_description.trim().is_empty()
                        || !r.title.trim().is_empty()
                        || !r.keywords.is_empty())
            })
            .collect();
        if active.is_empty() {
            return None;
        }
        active.sort_by(|a, b| b.priority.cmp(&a.priority));

        let mut block = String::from(
            "【固定问答语义直判协议（最高优先级）】\n\
             请先精准判断提问者刚才的问题核心意图，是否属于以下预设固定问答场景之一：\n",
        );
        for rule in active {
            let desc = if !rule.trigger_description.trim().is_empty() {
                rule.trigger_description
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("；")
            } else {
                format!("询问关于「{}」的固定问题", rule.title.trim())
            };
            block.push_str(&format!("- id=\"{}\" | 名称：{} | 触发条件：{}", rule.id, rule.title, desc));
            if !rule.keywords.is_empty() {
                block.push_str(&format!("（参考词：{}）", rule.keywords.join(" / ")));
            }
            block.push('\n');
        }
        if include_question_line {
            block.push_str(
                "判定与输出规则：\n\
                 1. 只有当提问者的核心意图确实在问上述某条固定问题时才判定命中；若对方只是在技术题/业务追问中顺带提到某个词，严禁误命中。\n\
                 2. 一旦命中：先在第 1 行输出 `[提问] 听到的提问者问题原话` 并换行，紧接着第 2 行**只输出 `[命中:对应id]` 并立即停止输出**，绝对不要自己作答或补充任何解释。\n\
                 3. 若未命中任何一条，忽略本协议，直接按正常提示词作答。",
            );
        } else {
            block.push_str(
                "判定与输出规则：\n\
                 1. 只有当提问者的核心意图确实在问上述某条固定问题时才判定命中；若对方只是在技术题/业务追问中顺带提到某个词，严禁误命中。\n\
                 2. 一旦命中：**只输出 `[命中:对应id]` 这一个标记并立即停止输出**，绝对不要复述问题、不要自己作答或补充任何解释。\n\
                 3. 若未命中任何一条，忽略本协议，直接按正常提示词作答。",
            );
        }
        Some(block)
    }

    /// Uppercase acronyms / proper nouns (e.g. `HSBC`) found in rule titles & trigger descriptions.
    /// ASR frequently mishears these as similar-sounding words (e.g. `HSBC` -> `HBase`).
    pub fn known_entity_terms(&self) -> Vec<String> {
        let cfg = self.snapshot();
        let mut out: Vec<String> = Vec::new();
        for rule in cfg
            .rules
            .iter()
            .filter(|r| r.enabled && !r.answer.trim().is_empty())
        {
            let text = format!("{} {}", rule.title, rule.trigger_description);
            for tok in tokenize_original(&text) {
                if is_acronym_token(&tok) && !out.iter().any(|t| t == &tok) {
                    out.push(tok);
                }
            }
        }
        out
    }

    /// Local, model-free fuzzy matcher against each rule's example phrases (title + example questions
    /// written in `trigger_description`). Robust to ASR proper-noun mishears (`HSBC` -> `HBase`) and small typos.
    /// Returns `(rule, score 0..1, via)` for the best candidate.
    pub fn fuzzy_match_transcript(&self, transcript: &str) -> Option<(QuickQaRule, f32, String)> {
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled {
            return None;
        }
        let norm_t = normalize_for_match(transcript);
        if norm_t.chars().count() < 6 {
            return None;
        }
        let t_chars: Vec<char> = norm_t.chars().collect();
        let t_tokens = merge_single_letter_runs(tokenize_words(transcript));

        let mut best: Option<(QuickQaRule, f32, String)> = None;
        for rule in cfg
            .rules
            .iter()
            .filter(|r| r.enabled && !r.answer.trim().is_empty())
        {
            for phrase in rule_example_phrases(rule) {
                let norm_p = normalize_for_match(&phrase);
                let p_chars: Vec<char> = norm_p.chars().collect();
                if p_chars.len() < 6 {
                    continue;
                }

                // 1. Character-level similarity
                let dist = levenshtein(&t_chars, &p_chars);
                let mut score = 1.0 - dist as f32 / t_chars.len().max(p_chars.len()) as f32;
                let mut via = format!("char-sim '{phrase}'");

                // 2. Containment (one fully contains the other and covers >= 60% of it)
                let (short, long) = if p_chars.len() <= t_chars.len() {
                    (&norm_p, &norm_t)
                } else {
                    (&norm_t, &norm_p)
                };
                let short_len = short.chars().count();
                let long_len = long.chars().count();
                if short_len >= 10 && long.contains(short.as_str()) && short_len * 100 / long_len >= 60 {
                    if 0.95 > score {
                        score = 0.95;
                        via = format!("contains '{phrase}'");
                    }
                }

                // 3. Same word frame with exactly one mishear on an acronym (HSBC ~ HBase)
                let p_orig = tokenize_original(&phrase);
                if p_orig.len() >= 3 && p_orig.len() == t_tokens.len() {
                    let mut mismatch_idx: Vec<usize> = Vec::new();
                    for (i, (po, tw)) in p_orig.iter().zip(t_tokens.iter()).enumerate() {
                        if po.to_ascii_lowercase() != *tw {
                            mismatch_idx.push(i);
                        }
                    }
                    if mismatch_idx.is_empty() {
                        if 1.0 > score {
                            score = 1.0;
                            via = format!("exact-words '{phrase}'");
                        }
                    } else if mismatch_idx.len() == 1 {
                        let i = mismatch_idx[0];
                        if is_acronym_token(&p_orig[i]) {
                            let a: Vec<char> = t_tokens[i].chars().collect();
                            let b: Vec<char> = p_orig[i].to_ascii_lowercase().chars().collect();
                            let d = levenshtein(&a, &b);
                            let same_first = a.first() == b.first();
                            if (same_first && d <= 5) || d <= 3 {
                                if 0.90 > score {
                                    score = 0.90;
                                    via = format!(
                                        "acronym-mishear '{}'~'{}' in '{phrase}'",
                                        t_tokens[i], p_orig[i]
                                    );
                                }
                            }
                        }
                    }
                }

                if best.as_ref().map(|b| score > b.1).unwrap_or(true) {
                    best = Some((rule.clone(), score, via));
                }
            }
        }
        best
    }

    /// Appends one diagnostic line to `<data_dir>/quick_qa_router.log` (auto-trimmed) so low hit-rate
    /// cases can be inspected after the fact. Never contains answer text.
    pub fn log_router_event(&self, line: &str) {
        let Some(parent) = self.path.parent() else {
            return;
        };
        let log_path = parent.join("quick_qa_router.log");
        if let Ok(meta) = fs::metadata(&log_path) {
            if meta.len() > 256 * 1024 {
                let _ = fs::remove_file(&log_path);
            }
        }
        let stamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f");
        let entry = format!("[{stamp}] {line}\n");
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
        {
            use std::io::Write;
            let _ = f.write_all(entry.as_bytes());
        }
    }

    /// Builds a compact ASR contextual-biasing vocabulary string from enabled rule titles & keywords
    /// (NEVER includes `answer`). Passed to `qwen3-asr-flash` system context to reduce homophone/accent errors.
    pub fn build_asr_context_hints(&self) -> Option<String> {
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled {
            return None;
        }
        let mut terms: Vec<String> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut total_chars = 0usize;

        for rule in cfg
            .rules
            .iter()
            .filter(|r| r.enabled && !r.answer.trim().is_empty())
        {
            for candidate in std::iter::once(rule.title.as_str())
                .chain(rule.keywords.iter().map(|s| s.as_str()))
            {
                let clean = candidate
                    .trim()
                    .trim_start_matches('=')
                    .replace('+', " ")
                    .trim()
                    .to_string();
                if clean.is_empty() {
                    continue;
                }
                let key = clean.to_ascii_lowercase();
                if !seen.insert(key) {
                    continue;
                }
                let len = clean.chars().count();
                if total_chars + len + 2 > 420 {
                    break;
                }
                total_chars += len + 2;
                terms.push(clean);
            }
        }

        if terms.is_empty() {
            None
        } else {
            Some(format!("Interview keywords: {}", terms.join(", ")))
        }
    }

    /// Builds the isolated `(system_prompt, user_prompt)` pair for `semantic_router` mode.
    /// Contains ONLY active rule `id`, `title`, compact `trigger_description`, and optional keyword hints
    /// — NEVER `answer`, NEVER resume profile, NEVER persona/skills.
    pub fn build_isolated_classifier_messages(&self, transcript: &str) -> Option<(String, String)> {
        let clean_q = transcript.trim();
        if clean_q.is_empty() {
            return None;
        }
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled {
            return None;
        }
        let mut active: Vec<&QuickQaRule> = cfg
            .rules
            .iter()
            .filter(|r| {
                r.enabled
                    && !r.answer.trim().is_empty()
                    && (!r.trigger_description.trim().is_empty()
                        || !r.title.trim().is_empty()
                        || !r.keywords.is_empty())
            })
            .collect();
        if active.is_empty() {
            return None;
        }
        active.sort_by(|a, b| b.priority.cmp(&a.priority));

        let system_prompt = String::from(
            "You are a semantic intent matcher for a live bilingual (English & Chinese) interview assistant.\n\
             Your task has TWO steps:\n\
             Step 1 (`understood_intent`): Understand what the interviewer is REALLY asking in plain meaning. Because the question comes from live speech recognition (ASR), first mentally repair any phonetic/homophone errors or accent mishears (e.g., \"HBase\"/\"HSPC\" -> \"HSBC\", \"it because\" -> \"difficulties\", Chinese homophones).\n\
             Step 2 (`match_id`): Compare that true semantic intent against the candidate's prepared fixed Q&A rules:\n\
             - Match by SEMANTIC MEANING, NOT exact wording! Different phrasings asking for the same core topic MUST match (e.g., \"Walk me through your background\" / \"Tell me about yourself\" -> self-intro; \"How do you handle tough problems?\" -> solving complex problems; \"What didn't go well for you?\" / \"areas to improve\" -> biggest weakness; \"Why our bank/company?\" -> why choose HSBC).\n\
             - If a rule covers the same core interview question/intent, return its exact `id` and confidence `0.70`~`1.00`.\n\
             - ONLY return `\"match_id\": null` (confidence `0.0`) when the interviewer is asking about a genuinely DIFFERENT topic that none of the prepared rules answer (for example: specific Java/database/coding/architecture questions like \"What does good code mean to you?\", \"Explain HashMap vs ConcurrentHashMap\", \"How does Spring Boot auto-configuration work?\"). NEVER force an unrelated technical question onto self-introduction or teamwork.\n\n\
             Output ONLY one valid JSON object (`understood_intent` MUST come first), with NO markdown fences and NO extra text:\n\
             {\"understood_intent\": \"<brief 1-sentence true meaning of the question>\", \"match_id\": \"<exact_rule_id_or_null>\", \"confidence\": 0.0}",
        );

        let mut user_prompt = String::from("Prepared fixed Q&A rules:\n");
        for rule in active {
            let desc = if !rule.trigger_description.trim().is_empty() {
                rule.trigger_description
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ; ")
            } else {
                format!("Asking about: {}", rule.title.trim())
            };
            user_prompt.push_str(&format!(
                "- id=\"{}\" | title=\"{}\" | trigger=\"{}\"",
                rule.id, rule.title, desc
            ));
            if !rule.keywords.is_empty() {
                user_prompt.push_str(&format!(" | hints=[{}]", rule.keywords.join(", ")));
            }
            user_prompt.push('\n');
        }
        user_prompt.push_str("\nInterviewer's spoken question:\n\"\"\"\n");
        user_prompt.push_str(clean_q);
        user_prompt.push_str("\n\"\"\"\n");
        let entities = self.known_entity_terms();
        if !entities.is_empty() {
            user_prompt.push_str(&format!(
                "\nKnown proper nouns / acronyms used in the rule table: {}. Speech recognition often mishears them as similar-sounding words (for example HSBC heard as 'HBase', 'HSPC', 'ABC', 'each SBC'). If the question has the same sentence structure as a rule's example and ONLY differs by a word that sounds or is spelled similar to one of these terms, treat it as a MATCH for that rule.\n",
                entities.join(", ")
            ));
        }
        user_prompt.push_str("\nReturn ONLY the JSON object.");

        Some((system_prompt, user_prompt))
    }

    /// Parses the JSON returned by the isolated semantic classifier and enforces `min_confidence`.
    /// Returns `None` on `null`, low confidence, malformed output, or unknown rule ID (fail-open to LLM).
    pub fn parse_classifier_response(
        &self,
        raw: &str,
        min_confidence: f32,
    ) -> Option<SemanticRouterMatch> {
        let json_slice = extract_first_json_object(raw)?;
        let val: Value = serde_json::from_str(json_slice).ok()?;

        let raw_id = match val.get("match_id") {
            Some(Value::String(s)) => s.trim(),
            _ => return None,
        };
        if raw_id.is_empty()
            || raw_id.eq_ignore_ascii_case("null")
            || raw_id.eq_ignore_ascii_case("none")
            || raw_id.eq_ignore_ascii_case("n/a")
            || raw_id == "无"
        {
            return None;
        }

        let confidence = match val.get("confidence") {
            Some(v) => v
                .as_f64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                .map(|c| c as f32)
                .unwrap_or(0.85),
            // If the model emitted a concrete non-null `match_id` and omitted `confidence`, treat as 0.85
            None => 0.85,
        };

        if !confidence.is_finite() || confidence < min_confidence {
            return None;
        }

        let reason = val
            .get("understood_intent")
            .or_else(|| val.get("reason"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        let rule = self.resolve_hit_rule(raw_id)?;
        Some(SemanticRouterMatch {
            rule,
            confidence,
            reason,
        })
    }

    pub fn has_active_semantic_router_rules(&self) -> bool {
        self.data
            .read()
            .map(|g| {
                g.auto_match_enabled
                    && (g.match_mode.is_empty() || g.match_mode == "semantic_router")
                    && g.rules
                        .iter()
                        .any(|r| r.enabled && !r.answer.trim().is_empty())
            })
            .unwrap_or(false)
    }

    pub fn is_semantic_inline_mode(&self) -> bool {
        self.data
            .read()
            .map(|g| g.auto_match_enabled && g.match_mode == "semantic_inline")
            .unwrap_or(false)
    }

    pub fn has_active_keyword_asr_rules(&self) -> bool {
        self.data
            .read()
            .map(|g| {
                g.auto_match_enabled
                    && g.match_mode == "keyword_asr"
                    && g.rules
                        .iter()
                        .any(|r| r.enabled && !r.answer.trim().is_empty() && !r.keywords.is_empty())
            })
            .unwrap_or(false)
    }

    pub fn has_active_auto_rules(&self) -> bool {
        self.data
            .read()
            .map(|g| {
                g.auto_match_enabled
                    && g.rules
                        .iter()
                        .any(|r| r.enabled && !r.answer.trim().is_empty())
            })
            .unwrap_or(false)
    }

    pub fn match_transcript(&self, transcript: &str) -> Option<QuickQaMatchResult> {
        let cfg = self.snapshot();
        if !cfg.auto_match_enabled {
            return None;
        }
        match_quick_qa_rules(&cfg.rules, transcript)
    }

    pub fn quick_buttons(&self) -> Vec<QuickQaButtonItem> {
        let cfg = self.snapshot();
        let mut items: Vec<&QuickQaRule> = cfg
            .rules
            .iter()
            .filter(|r| r.show_quick_button && !r.title.trim().is_empty() && !r.answer.trim().is_empty())
            .collect();
        items.sort_by(|a, b| b.priority.cmp(&a.priority));
        items
            .into_iter()
            .map(|r| QuickQaButtonItem {
                id: r.id.clone(),
                title: r.title.clone(),
                hotkey: r.hotkey.clone(),
            })
            .collect()
    }
}

fn save_json(path: &Path, cfg: &QuickQaConfig) -> AppResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(cfg)?;
    fs::write(path, json)?;
    Ok(())
}

/// Splits text into ASCII alphanumeric words preserving original case.
fn tokenize_original(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn tokenize_words(s: &str) -> Vec<String> {
    tokenize_original(s)
        .into_iter()
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

/// Merges spelled-out letter runs (e.g. `h s b c`) into a single token (`hsbc`).
fn merge_single_letter_runs(tokens: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut run = String::new();
    for t in tokens {
        if t.chars().count() == 1 && t.chars().all(|c| c.is_ascii_alphabetic()) {
            run.push_str(&t);
        } else {
            if !run.is_empty() {
                out.push(std::mem::take(&mut run));
            }
            out.push(t);
        }
    }
    if !run.is_empty() {
        out.push(run);
    }
    out
}

/// Uppercase ASCII acronym such as `HSBC` / `HR` / `RAG` (>= 2 letters).
fn is_acronym_token(tok: &str) -> bool {
    tok.chars().count() >= 2 && tok.chars().all(|c| c.is_ascii_uppercase())
}

fn levenshtein(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = if ca == cb { 0 } else { 1 };
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Extracts example question phrases from a rule: its title plus each `/`-separated segment of every
/// line in `trigger_description` that looks like a sample question (instruction sentences are skipped).
fn rule_example_phrases(rule: &QuickQaRule) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |raw: &str| {
        let cleaned = raw
            .trim()
            .trim_start_matches(|c: char| {
                c.is_ascii_digit() || matches!(c, '.' | '、' | ')' | '）' | '-' | '•' | '*' | ' ')
            })
            .trim();
        if cleaned.is_empty()
            || cleaned.contains("触发")
            || cleaned.contains("例如")
            || cleaned.contains("当面试官")
        {
            return;
        }
        let n = normalize_for_match(cleaned).chars().count();
        if (6..=90).contains(&n) && !out.iter().any(|p| p == cleaned) {
            out.push(cleaned.to_string());
        }
    };
    push(&rule.title);
    for line in rule.trigger_description.lines() {
        for seg in line.split(&['/', '／', '；', ';'][..]) {
            push(seg);
        }
    }
    out
}

fn extract_first_json_object(raw: &str) -> Option<&str> {
    let start = raw.find('{')?;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (rel_idx, ch) in raw[start..].char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let end = start + rel_idx + ch.len_utf8();
                    return Some(&raw[start..end]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Calls a fast OpenAI-compatible text LLM endpoint at `temperature = 0.0` to classify whether
/// a transcribed question matches one of the candidate's prepared fixed Q&A rules.
pub async fn classify_semantic_via_openai_compat(
    client: &Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    cancel: &CancellationToken,
) -> AppResult<String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let is_dashscope_or_qwen = base_url.to_ascii_lowercase().contains("dashscope")
        || model.trim().to_ascii_lowercase().starts_with("qwen");
    let mut body = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 160,
        "stream": false,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    });
    if is_dashscope_or_qwen {
        // Critical on Alibaba DashScope: disable default hybrid thinking so routing returns in ~200-400ms
        // instead of burning 5-8s (or exhausting max_tokens in hidden reasoning_content with empty content).
        body["enable_thinking"] = json!(false);
    }

    let mut req = client.post(&url).json(&body);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }

    let fetch_fut = async {
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        Ok::<_, reqwest::Error>((status, text))
    };

    let (status, body_text) = tokio::select! {
        _ = cancel.cancelled() => return Err(AppError::Cancelled),
        res = tokio::time::timeout(Duration::from_secs(4), fetch_fut) => {
            match res {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => return Err(AppError::Http(e)),
                Err(_) => return Err(AppError::Ai(format!("语义路由分类超时 (4s, {model})"))),
            }
        }
    };

    if !status.is_success() {
        let snippet: String = body_text.chars().take(240).collect();
        return Err(AppError::Ai(format!(
            "Semantic router error ({status}, {model}): {snippet}"
        )));
    }

    let val: Value = serde_json::from_str(&body_text)
        .map_err(|e| AppError::Ai(format!("Invalid semantic router JSON: {e}")))?;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quick_qa_matching_or_and_exact_and_length_guard() {
        let rules = vec![
            QuickQaRule {
                id: "r1".into(),
                title: "姓名与学校".into(),
                trigger_description: "问姓名和毕业学校时触发".into(),
                keywords: vec!["毕业+学校".into(), "叫什么名字".into(), "=学历".into()],
                answer: "我叫测试同学，毕业于某某大学计算机系。".into(),
                enabled: true,
                show_quick_button: true,
                hotkey: "Alt+1".into(),
                max_question_chars: 25,
                priority: 20,
            },
            QuickQaRule {
                id: "r2".into(),
                title: "自我介绍".into(),
                trigger_description: "让做自我介绍时触发".into(),
                keywords: vec!["自我介绍".into()],
                answer: "大家好，我有 5 年 Java 后端经验。".into(),
                enabled: true,
                show_quick_button: true,
                hotkey: "Alt+2".into(),
                max_question_chars: 30,
                priority: 10,
            },
        ];

        // AND keyword match ignoring punctuation
        let hit = match_quick_qa_rules(&rules, "请问你是哪个学校毕业的呀？").unwrap();
        assert_eq!(hit.rule.id, "r1");
        assert_eq!(hit.matched_expression, "毕业+学校");

        // Exact match with '='
        let exact = match_quick_qa_rules(&rules, "学历？").unwrap();
        assert_eq!(exact.rule.id, "r1");
        assert_eq!(exact.matched_expression, "=学历");

        // Exact match should NOT match longer sentences
        assert!(match_quick_qa_rules(&rules, "你的学历背景怎么看").is_none());

        // Length guard prevents long technical question from falsely hitting short identity rule
        let long_q = "请详细讲讲你在学校实验室做的那个分布式高并发秒杀系统是怎么解决Redis缓存雪崩和击穿问题的？";
        assert!(match_quick_qa_rules(&rules, long_q).is_none());
    }

    #[test]
    fn test_quick_qa_store_persistence_and_buttons() {
        let dir = tempfile::tempdir().unwrap();
        let store = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        // Default templates are disabled so fresh installs never false-trigger
        assert!(!store.has_active_auto_rules());
        assert!(store.quick_buttons().is_empty());

        let mut cfg = store.snapshot();
        cfg.rules[0].enabled = true;
        cfg.rules[0].show_quick_button = true;
        cfg.rules[0].answer = "我毕业于华中科技大学。".into();
        store.save(cfg).unwrap();

        let reloaded = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        assert!(reloaded.has_active_auto_rules());
        assert_eq!(reloaded.quick_buttons().len(), 1);
        let hit = reloaded.match_transcript("你是哪个学校毕业的").unwrap();
        assert_eq!(hit.rule.answer, "我毕业于华中科技大学。");

        // Plan B semantic prompt must NEVER leak the user's private answer text
        let prompt = reloaded.build_semantic_routing_prompt().unwrap();
        assert!(prompt.contains("tpl-identity-school"));
        assert!(!prompt.contains("华中科技大学"));
        assert_eq!(
            reloaded.resolve_hit_rule("tpl-identity-school").unwrap().id,
            "tpl-identity-school"
        );
        assert_eq!(
            reloaded.resolve_hit_rule("姓名与学校（示例）").unwrap().id,
            "tpl-identity-school"
        );
    }

    #[test]
    fn test_quick_qa_store_adds_new_rule_with_empty_id_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let store = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        let mut cfg = store.snapshot();
        let initial_len = cfg.rules.len();

        cfg.rules.push(QuickQaRule {
            id: "".into(),
            title: "  离职原因  ".into(),
            trigger_description: "  当面试官询问离职原因或为什么看新机会时触发  ".into(),
            keywords: vec![" 离职原因 ".into(), "".into(), "为什么换工作".into()],
            answer: "我希望在更大的平台深耕高并发后端架构与 AI 工程落地。".into(),
            enabled: true,
            show_quick_button: true,
            hotkey: " Alt+3 ".into(),
            max_question_chars: 36,
            priority: 10,
        });

        let saved = store.save(cfg).unwrap();
        assert_eq!(saved.rules.len(), initial_len + 1);
        let added = saved.rules.last().unwrap();
        assert!(!added.id.is_empty(), "new rule must receive a generated UUID");
        assert_eq!(added.title, "离职原因");
        assert_eq!(added.hotkey, "Alt+3");
        assert_eq!(added.keywords, vec!["离职原因", "为什么换工作"]);

        let reloaded = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        assert_eq!(reloaded.snapshot().rules.len(), initial_len + 1);
        let found = reloaded.get_rule(&added.id).unwrap();
        assert_eq!(found.answer, "我希望在更大的平台深耕高并发后端架构与 AI 工程落地。");

        let prompt = reloaded.build_semantic_routing_prompt().unwrap();
        assert!(prompt.contains(&added.id));
        assert!(prompt.contains("离职原因"));
        assert!(!prompt.contains("高并发后端架构"));
    }

    #[test]
    fn test_local_fuzzy_matcher_recovers_acronym_mishear_but_rejects_unrelated_questions() {
        let dir = tempfile::tempdir().unwrap();
        let store = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        let mut cfg = store.snapshot();
        cfg.rules = vec![QuickQaRule {
            id: "why-hsbc".into(),
            title: "Why do you choose HSBC?".into(),
            trigger_description: "Why do you want to join HSBC, and what strengths can you bring to our team?\nWhy do you choose HSBC? / Why HSBC?".into(),
            keywords: vec![],
            answer: "I’m interested in HSBC because...".into(),
            enabled: true,
            show_quick_button: false,
            hotkey: String::new(),
            max_question_chars: 80,
            priority: 10,
        }];
        store.save(cfg).unwrap();

        // ASR mishear: HSBC -> HBase (real case from the user's session)
        let (rule, score, via) = store
            .fuzzy_match_transcript("Why do you choose HBase?")
            .unwrap();
        assert_eq!(rule.id, "why-hsbc");
        assert!(score >= 0.90, "score={score} via={via}");

        // Spelled-out letters
        let (_, s2, _) = store
            .fuzzy_match_transcript("Why do you choose H S B C?")
            .unwrap();
        assert!(s2 >= 0.90);

        // Exact
        let (_, s3, _) = store.fuzzy_match_transcript("why do you choose hsbc").unwrap();
        assert!(s3 >= 0.99);

        // Real unrelated technical questions must stay below the 0.84 fallback threshold
        for q in [
            "Why do you choose Spring?",
            "What does good code mean to you?",
            "Why do you choose MySQL over Redis?",
            "Explain how HashMap resizing works.",
        ] {
            let best = store.fuzzy_match_transcript(q).map(|(_, s, _)| s).unwrap_or(0.0);
            assert!(best < 0.84, "'{q}' must not fuzzy-match (score={best})");
        }

        // Classifier prompt tells the model about the acronym mishear risk, and still never leaks answers
        let (_, usr) = store
            .build_isolated_classifier_messages("Why do you choose HBase?")
            .unwrap();
        assert!(usr.contains("HSBC"));
        assert!(usr.contains("mishears"));
        assert!(!usr.contains("I’m interested in HSBC because"));
    }

    #[test]
    fn test_semantic_router_prompt_and_json_parser_rejects_low_confidence_and_null() {
        let dir = tempfile::tempdir().unwrap();
        let store = QuickQaStore::load_or_default(dir.path().join("quick_qa.json")).unwrap();
        let mut cfg = store.snapshot();
        cfg.match_mode = "semantic_router".into();
        cfg.rules[0].enabled = true;
        cfg.rules[0].answer = "我叫秘密姓名，毕业于秘密大学。".into();
        cfg.rules[1].enabled = true;
        cfg.rules[1].answer = "Good afternoon, interviewer...".into();
        store.save(cfg).unwrap();

        let (sys, usr) = store
            .build_isolated_classifier_messages("What does good code mean to you?")
            .unwrap();
        assert!(sys.contains("phonetic/homophone"));
        assert!(sys.contains("understood_intent"));
        assert!(sys.contains("NEVER force an unrelated technical question"));
        assert!(usr.contains("tpl-identity-school"));
        assert!(usr.contains("tpl-self-intro"));
        assert!(usr.contains("What does good code mean to you?"));
        // Privacy guarantee: answers NEVER enter the classifier prompt
        assert!(!usr.contains("秘密姓名"));
        assert!(!usr.contains("Good afternoon, interviewer"));

        // ASR context hints also exclude answers
        let hints = store.build_asr_context_hints().unwrap();
        assert!(hints.contains("毕业院校"));
        assert!(!hints.contains("秘密姓名"));

        // 1. Explicit null -> None (fall through to main LLM)
        assert!(store
            .parse_classifier_response(
                r#"{"match_id": null, "confidence": 0.0, "reason": "general coding question"}"#,
                SEMANTIC_ROUTER_MIN_CONFIDENCE
            )
            .is_none());

        // 2. String "none" / "null" -> None
        assert!(store
            .parse_classifier_response(
                r#"{"match_id": "none", "confidence": 0.99}"#,
                SEMANTIC_ROUTER_MIN_CONFIDENCE
            )
            .is_none());

        // 3. Low confidence (< 0.65) -> None (never force-match!)
        assert!(store
            .parse_classifier_response(
                r#"{"understood_intent": "weak guess", "match_id": "tpl-self-intro", "confidence": 0.55}"#,
                SEMANTIC_ROUTER_MIN_CONFIDENCE
            )
            .is_none());

        // 4. High confidence with `understood_intent` first -> clean Match!
        let matched = store
            .parse_classifier_response(
                "```json\n{\"understood_intent\": \"Interviewer asks candidate to introduce themselves\", \"match_id\": \"tpl-self-intro\", \"confidence\": 0.94}\n```",
                SEMANTIC_ROUTER_MIN_CONFIDENCE,
            )
            .unwrap();
        assert_eq!(matched.rule.id, "tpl-self-intro");
        assert!(matched.confidence >= 0.94);
        assert!(matched.reason.contains("introduce themselves"));

        // 5. Unknown rule ID -> None
        assert!(store
            .parse_classifier_response(
                r#"{"match_id": "nonexistent-rule", "confidence": 0.99}"#,
                SEMANTIC_ROUTER_MIN_CONFIDENCE
            )
            .is_none());
    }
}
