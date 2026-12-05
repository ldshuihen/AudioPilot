use chrono::Utc;
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tracing::info;

use crate::ai::deepseek::resolve_deepseek_api_model;
use crate::ai::native_audio::truncate_err;
use crate::ai::qwen::resolve_qwen_text_llm_model;
use crate::ai::secrets::{SecretSlot, SecretStore};
use crate::config::AppConfig;
use crate::error::{AppError, AppResult};

const MAX_RESUME_CHARS: usize = 36_000;

/// Persistent candidate resume data: extracted text, System-Prompt-ready personal profile,
/// and DeepSeek/LLM-enhanced full resume.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ResumeProfile {
    pub enabled_in_prompt: bool,
    pub source_file_name: Option<String>,
    pub target_role: String,
    pub target_jd: String,
    pub raw_text: String,
    pub profile_markdown: String,
    pub enhanced_markdown: String,
    pub last_model_used: Option<String>,
    pub updated_at: i64,
}

#[derive(Clone)]
pub struct ResumeStore {
    path: PathBuf,
    inner: Arc<RwLock<ResumeProfile>>,
}

impl ResumeStore {
    pub fn load_or_default(path: PathBuf) -> AppResult<Self> {
        let profile = if path.exists() {
            let text = fs::read_to_string(&path)?;
            serde_json::from_str(&text).unwrap_or_default()
        } else {
            ResumeProfile::default()
        };
        Ok(Self {
            path,
            inner: Arc::new(RwLock::new(profile)),
        })
    }

    pub fn get(&self) -> ResumeProfile {
        self.inner.read().map(|p| p.clone()).unwrap_or_default()
    }

    pub fn save(&self, mut next: ResumeProfile) -> AppResult<ResumeProfile> {
        next.updated_at = Utc::now().timestamp_millis();
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&next)?;
        fs::write(&self.path, json)?;
        if let Ok(mut guard) = self.inner.write() {
            *guard = next.clone();
        }
        Ok(next)
    }

    /// Returns the candidate's personalized profile markdown when injection is enabled and non-empty.
    pub fn active_profile_for_prompt(&self) -> Option<String> {
        let cur = self.get();
        if cur.enabled_in_prompt && !cur.profile_markdown.trim().is_empty() {
            Some(cur.profile_markdown)
        } else {
            None
        }
    }
}

/// Extracts plain text from a resume file (`.pdf`, `.docx`, `.doc`, `.txt`, `.md`).
pub fn extract_resume_text_from_path(path: &Path) -> AppResult<String> {
    if !path.is_file() {
        return Err(AppError::Config(format!(
            "简历文件不存在: {}",
            path.display()
        )));
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw = match ext.as_str() {
        "pdf" => extract_pdf_text(path)?,
        "docx" => {
            let bytes = fs::read(path)?;
            extract_docx_text_from_bytes(&bytes)?
        }
        "doc" => extract_legacy_doc_text(path)?,
        "txt" | "md" | "markdown" => {
            let bytes = fs::read(path)?;
            decode_text_bytes(&bytes)
        }
        other => {
            return Err(AppError::Config(format!(
                "暂不支持 .{other} 格式，请上传 PDF (.pdf)、Word (.docx/.doc) 或纯文本 (.txt/.md) 简历"
            )));
        }
    };

    let cleaned = normalize_extracted_text(&raw);
    if cleaned.is_empty() {
        return Err(AppError::Config(
            "未能从该文件中提取到有效文字（若为图片扫描版 PDF，请转为 Word .docx 或直接粘贴简历文本）"
                .into(),
        ));
    }

    Ok(truncate_chars(&cleaned, MAX_RESUME_CHARS))
}

fn extract_pdf_text(path: &Path) -> AppResult<String> {
    let bytes = fs::read(path)?;
    let result = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem(&bytes));
    match result {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(e)) => Err(AppError::Config(format!(
            "PDF 文本解析失败（{e}）。若为加密或扫描版 PDF，建议导出为 Word (.docx) 后再上传"
        ))),
        Err(_) => Err(AppError::Config(
            "该 PDF 内部结构较特殊，解析器未能读取，请另存为 Word (.docx) 或复制文本粘贴".into(),
        )),
    }
}

/// Extracts text from a `.docx` WordprocessingML ZIP archive (document body + headers/footers).
pub fn extract_docx_text_from_bytes(bytes: &[u8]) -> AppResult<String> {
    let cursor = Cursor::new(bytes);
    let mut archive = zip::ZipArchive::new(cursor)
        .map_err(|e| AppError::Config(format!("无效的 Word (.docx) 文件: {e}")))?;

    let mut xml_entries: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(file) = archive.by_index(i) {
            let name = file.name().to_string();
            if name == "word/document.xml"
                || (name.starts_with("word/header") && name.ends_with(".xml"))
                || (name.starts_with("word/footer") && name.ends_with(".xml"))
            {
                xml_entries.push(name);
            }
        }
    }

    // Read headers first, then main document.xml, then footers
    xml_entries.sort_by_key(|n| {
        if n.starts_with("word/header") {
            (0, n.clone())
        } else if n == "word/document.xml" {
            (1, n.clone())
        } else {
            (2, n.clone())
        }
    });

    if xml_entries.is_empty() {
        return Err(AppError::Config(
            "Word (.docx) 文件中未找到 word/document.xml 正文内容".into(),
        ));
    }

    let mut combined = String::new();
    for entry_name in xml_entries {
        if let Ok(mut f) = archive.by_name(&entry_name) {
            let mut xml = String::new();
            if f.read_to_string(&mut xml).is_ok() {
                let text = extract_text_from_word_xml(&xml);
                if !text.trim().is_empty() {
                    if !combined.is_empty() {
                        combined.push('\n');
                    }
                    combined.push_str(&text);
                }
            }
        }
    }

    Ok(combined)
}

fn extract_text_from_word_xml(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len() / 4);
    let bytes = xml.as_bytes();
    let mut i = 0;
    let mut in_text_node = false;
    let mut in_table_cell = false;
    let mut cell_has_content = false;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(rel_end) = xml[i..].find('>') else {
                break;
            };
            let tag = &xml[i + 1..i + rel_end];
            let trimmed = tag.trim();
            let is_closing = trimmed.starts_with('/');
            let is_self_closing = trimmed.ends_with('/');
            let name = trimmed
                .trim_start_matches('/')
                .trim_end_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or("");

            match name {
                "w:t" => {
                    if is_closing {
                        in_text_node = false;
                    } else if !is_self_closing {
                        in_text_node = true;
                    }
                }
                "w:tab" => {
                    out.push_str("  ");
                    if in_table_cell {
                        cell_has_content = true;
                    }
                }
                "w:br" | "w:cr" => {
                    out.push('\n');
                }
                "w:tc" => {
                    if is_closing {
                        if cell_has_content {
                            while out.ends_with(' ') {
                                out.pop();
                            }
                            out.push_str(" | ");
                        }
                        in_table_cell = false;
                        cell_has_content = false;
                    } else if !is_self_closing {
                        in_table_cell = true;
                        cell_has_content = false;
                    }
                }
                "w:tr" => {
                    if is_closing {
                        loop {
                            if out.ends_with(" | ") {
                                out.truncate(out.len() - 3);
                            } else if out.ends_with(' ') {
                                out.pop();
                            } else {
                                break;
                            }
                        }
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                }
                "w:p" => {
                    if is_closing && !in_table_cell && !out.ends_with('\n') {
                        out.push('\n');
                    } else if is_closing && in_table_cell && cell_has_content && !out.ends_with(' ')
                    {
                        out.push(' ');
                    }
                }
                _ => {}
            }

            i += rel_end + 1;
        } else {
            let next_lt = xml[i..].find('<').map(|o| i + o).unwrap_or(xml.len());
            if in_text_node {
                let raw = &xml[i..next_lt];
                let decoded = decode_xml_entities(raw);
                if !decoded.is_empty() {
                    out.push_str(&decoded);
                    if in_table_cell {
                        cell_has_content = true;
                    }
                }
            }
            i = next_lt;
        }
    }

    out
}

fn decode_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch == '&' {
            if let Some(rel_semi) = s[idx..].find(';') {
                let entity = &s[idx + 1..idx + rel_semi];
                let replacement = match entity {
                    "amp" => Some("&".to_string()),
                    "lt" => Some("<".to_string()),
                    "gt" => Some(">".to_string()),
                    "quot" => Some("\"".to_string()),
                    "apos" => Some("'".to_string()),
                    e if e.starts_with("#x") || e.starts_with("#X") => {
                        u32::from_str_radix(&e[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                            .map(|c| c.to_string())
                    }
                    e if e.starts_with('#') => e[1..]
                        .parse::<u32>()
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| c.to_string()),
                    _ => None,
                };
                if let Some(rep) = replacement {
                    out.push_str(&rep);
                    let target = idx + rel_semi;
                    while let Some(&(next_i, _)) = chars.peek() {
                        chars.next();
                        if next_i == target {
                            break;
                        }
                    }
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

fn extract_legacy_doc_text(path: &Path) -> AppResult<String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};

        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let path_str = path.to_string_lossy().replace('\'', "''");
        let script = format!(
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; \
             $word = New-Object -ComObject Word.Application; \
             $word.Visible = $false; \
             try {{ \
               $doc = $word.Documents.Open('{path_str}', $false, $true); \
               $txt = $doc.Content.Text; \
               $doc.Close($false); \
               Write-Output $txt \
             }} finally {{ \
               $word.Quit() \
             }}"
        );

        let output = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NO_WINDOW)
            .output();

        if let Ok(out) = output {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout).to_string();
                if !text.trim().is_empty() {
                    return Ok(text);
                }
            }
        }
    }

    Err(AppError::Config(
        "老版 Word (.doc) 格式需要本机安装 Microsoft Word 才可直接解析；建议在 WPS/Word 中另存为 .docx 或 .pdf 后再上传"
            .into(),
    ))
}

fn decode_text_bytes(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(&bytes[3..]).into_owned()
    } else {
        String::from_utf8_lossy(bytes).into_owned()
    }
}

fn normalize_extracted_text(raw: &str) -> String {
    let mut lines = Vec::new();
    let mut blank_streak = 0usize;
    for line in raw.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            blank_streak += 1;
            if blank_streak <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_streak = 0;
            lines.push(trimmed.to_string());
        }
    }
    while lines.last().map(|s| s.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    lines.join("\n")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

/// Resolves which configured OpenAI-compatible text LLM endpoint to call for resume analysis/enhancement.
/// `provider_choice`: `"auto"` (prefers DeepSeek if configured) | `"deepseek"` | `"qwen"` | `"llm"`.
fn resolve_text_llm_endpoint(
    config: &AppConfig,
    provider_choice: &str,
    deep_reasoning: bool,
) -> AppResult<(String, String, String, String, Option<Value>)> {
    let deepseek_key = SecretStore::get(SecretSlot::DeepSeekApiKey).unwrap_or_default();
    let qwen_key = SecretStore::get(SecretSlot::QwenApiKey).unwrap_or_default();
    let llm_key = SecretStore::get(SecretSlot::LlmApiKey).unwrap_or_default();

    let choice = provider_choice.trim().to_ascii_lowercase();
    let selected = if choice == "auto" || choice.is_empty() {
        if !deepseek_key.trim().is_empty() {
            "deepseek"
        } else if !qwen_key.trim().is_empty() {
            "qwen"
        } else {
            "llm"
        }
    } else {
        choice.as_str()
    };

    match selected {
        "deepseek" => {
            if deepseek_key.trim().is_empty() {
                return Err(AppError::Ai(
                    "未配置 DeepSeek API Key，请先在「设置 -> OS 安全凭据库」填写 DeepSeek API Key，或切换为 Qwen / 其他模型"
                        .into(),
                ));
            }
            let api_model = resolve_deepseek_api_model(&config.deepseek_model);
            let url = format!(
                "{}/chat/completions",
                config.deepseek_base_url.trim_end_matches('/')
            );
            let effort = if deep_reasoning {
                "high"
            } else {
                let cfg_e = config.deepseek_reasoning_effort.trim();
                if cfg_e.is_empty() { "low" } else { cfg_e }
            };
            let extra = Some(json!({ "reasoning_effort": effort }));
            let label = format!("DeepSeek ({api_model})");
            Ok((url, api_model, deepseek_key, label, extra))
        }
        "qwen" => {
            if qwen_key.trim().is_empty() {
                return Err(AppError::Ai(
                    "未配置 Qwen API Key，请先在「设置 -> OS 安全凭据库」填写 Qwen API Key".into(),
                ));
            }
            let api_model = resolve_qwen_text_llm_model(&config.qwen_model);
            let url = format!(
                "{}/chat/completions",
                config.qwen_base_url.trim_end_matches('/')
            );
            let extra = Some(json!({ "enable_thinking": false }));
            let label = format!("Qwen ({api_model})");
            Ok((url, api_model, qwen_key, label, extra))
        }
        "llm" | "custom" | "ollama" => {
            let api_model = if config.llm_model.trim().is_empty() {
                "gpt-4o-mini".to_string()
            } else {
                config.llm_model.trim().to_string()
            };
            let url = format!(
                "{}/chat/completions",
                config.llm_base_url.trim_end_matches('/')
            );
            let label = format!("LLM ({api_model})");
            Ok((url, api_model, llm_key, label, None))
        }
        other => Err(AppError::Config(format!("不支持的简历分析模型选择: {other}"))),
    }
}

/// Calls any OpenAI-compatible Chat Completions endpoint in SSE streaming mode
/// (compatible with DeepSeek, Qwen Omni which requires stream=true, OpenAI, and Ollama)
/// and collects the full generated Markdown response.
pub async fn call_text_llm_sse(
    client: &Client,
    url: &str,
    api_model: &str,
    api_key: &str,
    system_prompt: &str,
    user_prompt: &str,
    extra_fields: Option<Value>,
) -> AppResult<String> {
    let mut body = json!({
        "model": api_model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ],
        "stream": true
    });

    if let (Some(obj), Some(Value::Object(extra))) = (body.as_object_mut(), extra_fields) {
        for (k, v) in extra {
            obj.insert(k, v);
        }
    }

    let mut req_builder = client.post(url).json(&body);
    if !api_key.trim().is_empty() {
        req_builder = req_builder.bearer_auth(api_key);
    }

    let resp = req_builder.send().await?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(AppError::Ai(format!(
            "大模型请求失败 ({status}): {}",
            truncate_err(&text)
        )));
    }

    let mut stream = resp.bytes_stream().eventsource();
    let mut full_text = String::new();

    while let Some(item) = stream.next().await {
        let ev = item.map_err(|e| AppError::Ai(format!("SSE 流读取中断: {e}")))?;
        let data = ev.data.trim();
        if data.is_empty() || data == "[DONE]" {
            if data == "[DONE]" {
                break;
            }
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(data) {
            if let Some(delta) = val.pointer("/choices/0/delta/content").and_then(|v| v.as_str()) {
                full_text.push_str(delta);
            } else if let Some(msg) = val
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
            {
                full_text.push_str(msg);
            }
        }
    }

    let trimmed = full_text.trim().to_string();
    if trimmed.is_empty() {
        return Err(AppError::Ai("大模型未返回有效文本内容".into()));
    }
    Ok(trimmed)
}

/// Analyzes uploaded resume text with DeepSeek / Qwen / LLM and generates a structured,
/// compact "专属简历画像" optimized for real-time System Prompt injection.
pub async fn analyze_resume_to_profile(
    client: &Client,
    config: &AppConfig,
    provider_choice: &str,
    raw_text: &str,
    target_role: &str,
    target_jd: &str,
) -> AppResult<(String, String)> {
    if raw_text.trim().is_empty() {
        return Err(AppError::Config("请先上传简历文件或粘贴简历原文".into()));
    }

    let (url, api_model, api_key, label, extra) =
        resolve_text_llm_endpoint(config, provider_choice, false)?;

    let sys = "你是资深技术面试官与职业背景提炼专家。你的任务是将候选人的原始简历提炼为一份\
               高密度、结构化、可直接注入实时语音面试副驾驶 System Prompt 的「专属个人简历画像」。\n\
               严格要求：\n\
               1. **严禁编造**任何简历中未出现的公司、学历、项目或量化数字；原文未写数据处不要杜撰。\n\
               2. 提炼紧凑清晰（控制在 700~1200 字以内），方便大模型在实时语音问答中快速检索。\n\
               3. 重点保留技术名词、中间件、架构方案、个人核心职责与真实量化业绩，方便语音识别纠偏与第一人称口述回答。";

    let mut user = String::new();
    if !target_role.trim().is_empty() {
        user.push_str(&format!("【目标应聘岗位】：{}\n", target_role.trim()));
    }
    if !target_jd.trim().is_empty() {
        user.push_str(&format!("【目标岗位 JD / 侧重点】：\n{}\n\n", target_jd.trim()));
    }
    user.push_str("请按以下固定 Markdown 结构输出「专属简历画像」：\n");
    user.push_str("## 1. 候选人核心定位\n- 称呼/身份、工作年限、学历背景、目标岗位、核心竞争力一句话\n");
    user.push_str("## 2. 核心技术栈与领域关键词\n- 按精通/熟悉分组列出关键技术词（用于纠正语音识别同音错字）\n");
    user.push_str("## 3. 重点项目速查卡（STAR）\n- 逐个列出 2~4 个最核心项目：项目背景 / 个人职责 / 关键技术方案与难点 / 真实量化成果\n");
    user.push_str("## 4. 60秒自我介绍口述骨架（第一人称）\n- 便于直接开口复述的 3~4 句精华话术\n");
    user.push_str("## 5. 面试官高频深挖点预判\n- 列出 3~5 个基于该简历最可能被追问的技术/项目细节\n\n");
    user.push_str("【原始简历内容】：\n");
    user.push_str(raw_text.trim());

    info!("Analyzing resume into personalized profile via {}", label);
    let profile_md = call_text_llm_sse(client, &url, &api_model, &api_key, sys, &user, extra).await?;
    Ok((profile_md, label))
}

/// Uses DeepSeek / Qwen / LLM to deeply critique and polish the resume into a stronger,
/// STAR-structured, ready-to-submit version + high-frequency interview questions.
pub async fn enhance_resume_with_llm(
    client: &Client,
    config: &AppConfig,
    provider_choice: &str,
    raw_text: &str,
    target_role: &str,
    target_jd: &str,
    extra_instructions: &str,
) -> AppResult<(String, String)> {
    if raw_text.trim().is_empty() {
        return Err(AppError::Config("请先上传简历文件或粘贴简历原文".into()));
    }

    let (url, api_model, api_key, label, extra) =
        resolve_text_llm_endpoint(config, provider_choice, true)?;

    let sys = "你是世界一流的互联网技术招聘专家、简历精修顾问与资深架构师面试官。\n\
               请严格基于候选人的真实简历内容进行深度诊断与专业重构优化：\n\
               - 强化工程深度、问题背景（Situation/Task）、核心技术方案（Action）与业务/性能结果（Result）。\n\
               - **诚实原则**：严禁凭空编造未出现过的公司或经历；对于原简历缺失量化指标之处，使用 `[待补充真实数据，如：QPS 提升 X% / P99 耗时降低 X ms]` 明确标注引导候选人补齐。\n\
               - 用清晰美观的中文 Markdown 输出，便于直接复制使用或导出保存。";

    let mut user = String::new();
    if !target_role.trim().is_empty() {
        user.push_str(&format!("【目标岗位】：{}\n", target_role.trim()));
    }
    if !target_jd.trim().is_empty() {
        user.push_str(&format!("【目标岗位 JD / 要求】：\n{}\n\n", target_jd.trim()));
    }
    if !extra_instructions.trim().is_empty() {
        user.push_str(&format!("【用户补充优化方向】：{}\n\n", extra_instructions.trim()));
    }
    user.push_str("请输出以下三大部分：\n");
    user.push_str("# 一、原简历核心诊断\n- 指出 3~5 个最影响简历通过率的短板及改进策略\n\n");
    user.push_str("# 二、STAR 法则深度完善版简历（可直接修改投递）\n- 按「个人优势总结 / 专业技能 / 工作经历 / 核心项目经历（STAR 精修版）/ 教育背景」完整重写\n\n");
    user.push_str("# 三、基于完善版简历的高频面试追问 Top 6 与高分答题要点\n- 针对完善后的项目亮点，预测 6 个最容易被面试官深挖的问题并给出精炼回答框架\n\n");
    user.push_str("【原始简历内容】：\n");
    user.push_str(raw_text.trim());

    info!("Enhancing resume deeply via {}", label);
    let enhanced_md =
        call_text_llm_sse(client, &url, &api_model, &api_key, sys, &user, extra).await?;
    Ok((enhanced_md, label))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn test_docx_chinese_xml_extraction_with_tables_and_entities() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>张三 - 高级 Java 开发工程师</w:t></w:r></w:p>
            <w:p><w:r><w:t>技能：Java &amp; Spring Cloud &lt;高并发&gt;</w:t></w:r></w:p>
            <w:tbl>
              <w:tr>
                <w:tc><w:p><w:r><w:t>2022-2025</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>核心交易网关重构（QPS 提升 300%）</w:t></w:r></w:p></w:tc>
              </w:tr>
            </w:tbl>
          </w:body>
        </w:document>"#;

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut buf);
            zw.start_file("word/document.xml", zip::write::SimpleFileOptions::default())
                .unwrap();
            zw.write_all(xml.as_bytes()).unwrap();
            zw.finish().unwrap();
        }

        let extracted = extract_docx_text_from_bytes(&buf.into_inner()).unwrap();
        let norm = normalize_extracted_text(&extracted);
        assert!(norm.contains("张三 - 高级 Java 开发工程师"));
        assert!(norm.contains("Java & Spring Cloud <高并发>"));
        assert!(norm.contains("2022-2025 | 核心交易网关重构（QPS 提升 300%）"));
    }

    #[test]
    fn test_resume_store_persistence_and_prompt_toggle() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("resume_profile.json");
        let store = ResumeStore::load_or_default(path.clone()).unwrap();
        assert!(store.active_profile_for_prompt().is_none());

        store
            .save(ResumeProfile {
                enabled_in_prompt: true,
                source_file_name: Some("java_resume.pdf".into()),
                target_role: "Java 高级工程师".into(),
                profile_markdown: "## 1. 候选人定位\n5年 Java 后端".into(),
                ..Default::default()
            })
            .unwrap();

        let reloaded = ResumeStore::load_or_default(path).unwrap();
        let active = reloaded.active_profile_for_prompt().unwrap();
        assert!(active.contains("5年 Java 后端"));
    }

    #[tokio::test]
    async fn test_call_text_llm_sse_collects_deepseek_chunks() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("\"deepseek-flash\""));
            assert!(req.contains("\"reasoning_effort\":\"high\""));

            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"## 1. 候选人定位\\n\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Java 后端专家\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                sse.len(),
                sse
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let client = Client::new();
        let url = format!("http://{addr}/v1/chat/completions");
        let out = call_text_llm_sse(
            &client,
            &url,
            "deepseek-flash",
            "sk-test",
            "sys",
            "user",
            Some(json!({ "reasoning_effort": "high" })),
        )
        .await
        .unwrap();

        server.await.unwrap();
        assert_eq!(out, "## 1. 候选人定位\nJava 后端专家");
    }
}
