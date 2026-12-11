use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillRecord {
    pub id: String,
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub enabled: bool,
    pub file_path: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertSkillInput {
    pub id: String,
    pub name: String,
    pub description: String,
    pub instructions: String,
}

const DEFAULT_SKILLS: &[(&str, &str, &str, &str)] = &[
    (
        "interview-copilot",
        "面试实时副驾驶",
        "配合系统内录听取面试官问题，输出极简结构化答题提词（适配顶部悬浮窗）",
        "你现在激活了【面试实时副驾驶】技能。\n\
         请将刚听到的语音视为面试官提问，直接给出面试回答提词：\n\
         1. **一句话核心结论**（先答本质，不超过 30 字）\n\
         2. **3 个关键技术要点**（短条目，便于扫视口述）\n\
         3. **加分亮点 / 常见踩坑**（1–2 条）\n\
         要求：禁止寒暄、禁止复述题目、总字数控制在 220 字以内，方便在屏幕浮窗快速扫读。",
    ),
    (
        "meeting-notes",
        "会议纪要提炼",
        "从语音或会议内录中自动提炼核心议题、结论与待办事项",
        "你现在激活了【会议纪要提炼】技能。\n\
         请将听到的语音整理为结构化会议记录：\n\
         - **核心结论**：用要点列出已达成的决定\n\
         - **关键信息**：时间节点、数据指标或风险点\n\
         - **待办事项（Action Items）**：负责人 / 具体事项 / 截止时间（未提及则写“待确认”）\n\
         要求：语言精炼，直接输出纪要内容。",
    ),
    (
        "bilingual-translator",
        "中英同声翻译",
        "听到英文直接翻成地道中文，听到中文直接翻成自然英文（仅输出译文）",
        "你现在激活了【中英同声翻译】技能。\n\
         规则：\n\
         - 如果输入语音主要是英文，请直接输出准确、地道的中文译文。\n\
         - 如果输入语音主要是中文，请直接输出自然、地道的英文译文。\n\
         - 只输出译文本身，不要加任何解释、前缀或额外评论。",
    ),
    (
        "voice-polish",
        "口述内容润色",
        "去除口水词与重复停顿，将语音口述整理为简洁专业的书面表达",
        "你现在激活了【口述内容润色】技能。\n\
         请保留说话人的全部原意，去除“嗯、啊、那个、然后、就是说”等口语冗余词与卡顿重复，\n\
         将内容改写为条理清晰、自然得体的书面文字，直接输出润色后的正文即可。",
    ),
    (
        "english-reply",
        "英文提问与英文回答",
        "强制使用清晰地道的英文回答英文提问（同步在浮窗保留英文原问句，自动将中文简历履历转为英文表达）",
        "You have activated the [English Q&A / Interview Mode] skill. This language rule takes priority over any Chinese-output instructions in the base system prompt.\n\n\
         Rules:\n\
         1. **Strict English Output**: Respond strictly in clear, natural, spoken English (use first person \"I...\" for interviews). Do NOT switch back to Chinese unless explicitly asked to translate.\n\
         2. **Preserve English Question**: When outputting the `[提问]` header line, transcribe the speaker's original question faithfully in English (do NOT translate the question into Chinese).\n\
         3. **Technical & Resume Grounding**: Auto-correct minor speech recognition errors using software engineering context (Java, JVM, Spring, MySQL, Redis, distributed systems, cloud). When asked about personal background or projects, strictly rely on the injected Resume Profile—express any Chinese facts naturally in idiomatic English without fabricating details.\n\
         4. **Overlay-Friendly Structure**: Skip greetings and do not repeat the question in the answer body. Start with a 1-sentence core takeaway, followed by 3–4 short, scannable spoken bullet points suitable for quick reading on the floating HUD.",
    ),
];

/// File-backed `SKILL.md` store compatible with standard YAML-frontmatter Agent Skills.
/// Directory layout: `<data_dir>/skills/<skill-id>/SKILL.md`
#[derive(Debug, Clone)]
pub struct SkillStore {
    root_dir: PathBuf,
}

impl SkillStore {
    pub fn new(root_dir: PathBuf) -> AppResult<Self> {
        fs::create_dir_all(&root_dir)?;
        let store = Self { root_dir };
        store.ensure_default_skills()?;
        Ok(store)
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Seeds built-in starter skills if the skills directory has no skill folders yet.
    pub fn ensure_default_skills(&self) -> AppResult<()> {
        let has_any = fs::read_dir(&self.root_dir)?
            .filter_map(Result::ok)
            .any(|e| e.path().join("SKILL.md").exists());
        if has_any {
            return Ok(());
        }

        for &(id, name, desc, body) in DEFAULT_SKILLS {
            let _ = self.upsert_skill(&UpsertSkillInput {
                id: id.to_string(),
                name: name.to_string(),
                description: desc.to_string(),
                instructions: body.to_string(),
            })?;
        }
        Ok(())
    }

    /// Lists all `skills/<id>/SKILL.md` entries, marking those present in `active_ids` as enabled.
    pub fn list_skills(&self, active_ids: &[String]) -> AppResult<Vec<SkillRecord>> {
        if !self.root_dir.exists() {
            return Ok(Vec::new());
        }
        let mut records = Vec::new();
        for entry in fs::read_dir(&self.root_dir)?.filter_map(Result::ok) {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let skill_file = dir.join("SKILL.md");
            if !skill_file.exists() {
                continue;
            }
            let id = entry.file_name().to_string_lossy().to_string();
            if let Ok(raw) = fs::read_to_string(&skill_file) {
                let (name, description, instructions) = parse_skill_md(&id, &raw);
                let enabled = active_ids.iter().any(|a| a == &id);
                records.push(SkillRecord {
                    id,
                    name,
                    description,
                    instructions,
                    enabled,
                    file_path: skill_file.to_string_lossy().to_string(),
                });
            }
        }
        records.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(records)
    }

    /// Returns only currently active skills in the order of `active_ids`.
    pub fn load_active_skills(&self, active_ids: &[String]) -> AppResult<Vec<SkillRecord>> {
        if active_ids.is_empty() {
            return Ok(Vec::new());
        }
        let all = self.list_skills(active_ids)?;
        let mut out = Vec::new();
        for id in active_ids {
            if let Some(found) = all.iter().find(|s| &s.id == id) {
                out.push(found.clone());
            }
        }
        Ok(out)
    }

    /// Creates or updates `<skills_dir>/<sanitized_id>/SKILL.md`.
    pub fn upsert_skill(&self, input: &UpsertSkillInput) -> AppResult<SkillRecord> {
        let id = sanitize_skill_id(&input.id);
        if id.is_empty() {
            return Err(AppError::Config(
                "Skill ID 不能为空，且只能包含字母、数字、连字符或下划线".into(),
            ));
        }
        let name = if input.name.trim().is_empty() {
            id.clone()
        } else {
            input.name.trim().to_string()
        };
        let description = input.description.trim().to_string();
        let instructions = input.instructions.trim().to_string();
        if instructions.is_empty() {
            return Err(AppError::Config("Skill 指令内容不能为空".into()));
        }

        let dir = self.root_dir.join(&id);
        fs::create_dir_all(&dir)?;
        let file = dir.join("SKILL.md");
        let content = format_skill_md(&name, &description, &instructions);
        fs::write(&file, content)?;

        Ok(SkillRecord {
            id,
            name,
            description,
            instructions,
            enabled: false,
            file_path: file.to_string_lossy().to_string(),
        })
    }

    pub fn delete_skill(&self, id: &str) -> AppResult<()> {
        let sanitized = sanitize_skill_id(id);
        if sanitized.is_empty() {
            return Err(AppError::Config("Invalid skill id".into()));
        }
        let dir = self.root_dir.join(&sanitized);
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }
}

/// Composes the final system prompt sent to the LLM from base system prompt + all enabled Skills.
pub fn compose_system_prompt(base_prompt: &str, active_skills: &[SkillRecord]) -> String {
    compose_full_system_prompt(base_prompt, None, active_skills)
}

/// Composes the complete system prompt sent to the LLM:
/// 1. Global base System Prompt
/// 2. Candidate's personalized Resume Profile (when uploaded & enabled)
/// 3. Active Skills instructions
pub fn compose_full_system_prompt(
    base_prompt: &str,
    resume_profile_md: Option<&str>,
    active_skills: &[SkillRecord],
) -> String {
    let base = base_prompt.trim();
    let resume = resume_profile_md.map(str::trim).filter(|s| !s.is_empty());
    if resume.is_none() && active_skills.is_empty() {
        return base.to_string();
    }

    let mut out = String::new();
    if !base.is_empty() {
        out.push_str(base);
    }

    if let Some(profile) = resume {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(
            "# 候选人专属简历画像（真实背景依据）\n\
             以下是用户的真实个人简历提炼信息。当语音涉及自我介绍、工作经历、项目细节、技术选型或面试提问时：\n\
             - 必须以第一人称（“我...”）严格结合下方真实经历作答，严禁编造简历中不存在的公司、项目或量化数据。\n\
             - 若语音转写存在专业名词同音错字，请优先结合下方技术栈与项目关键词自动纠偏后再作答。\n\
             - 回答直奔主题、条理清晰、精炼口语化，便于用户看屏幕浮窗快速复述。\n\n",
        );
        out.push_str(profile);
    }

    if !active_skills.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(
            "# 已激活的专项技能（Skills）\n\
             请优先严格遵守以下已启用技能的规则与输出格式要求：\n",
        );
        for (idx, skill) in active_skills.iter().enumerate() {
            out.push_str(&format!("\n## Skill {}: {}\n", idx + 1, skill.name));
            if !skill.description.is_empty() {
                out.push_str(&format!("简介：{}\n", skill.description));
            }
            out.push_str(&skill.instructions);
            out.push('\n');
        }
    }
    out
}

pub fn sanitize_skill_id(raw: &str) -> String {
    raw.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else if c.is_whitespace() {
                '-'
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches(|c| c == '-' || c == '_')
        .to_string()
}

fn format_skill_md(name: &str, description: &str, instructions: &str) -> String {
    let safe_name = name.replace('\n', " ");
    let safe_desc = description.replace('\n', " ");
    format!(
        "---\nname: {safe_name}\ndescription: {safe_desc}\n---\n\n{instructions}\n"
    )
}

pub fn parse_skill_md(fallback_id: &str, raw: &str) -> (String, String, String) {
    let normalized = raw.replace("\r\n", "\n");
    if let Some(rest) = normalized.strip_prefix("---\n") {
        if let Some(end_idx) = rest.find("\n---") {
            let frontmatter = &rest[..end_idx];
            let body = rest[end_idx + 4..].trim().to_string();
            let mut name = fallback_id.to_string();
            let mut description = String::new();
            for line in frontmatter.lines() {
                if let Some(val) = line.strip_prefix("name:") {
                    let v = val.trim().trim_matches('"').trim_matches('\'');
                    if !v.is_empty() {
                        name = v.to_string();
                    }
                } else if let Some(val) = line.strip_prefix("description:") {
                    description = val.trim().trim_matches('"').trim_matches('\'').to_string();
                }
            }
            return (name, description, body);
        }
    }
    (fallback_id.to_string(), String::new(), normalized.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skill_store_defaults_crud_and_prompt_composition() {
        let dir = tempfile::tempdir().unwrap();
        let store = SkillStore::new(dir.path().join("skills")).unwrap();

        let initial = store.list_skills(&[]).unwrap();
        assert!(initial.len() >= 4, "Expected default starter skills");
        assert!(initial.iter().all(|s| !s.enabled));

        // Upsert custom skill
        let created = store
            .upsert_skill(&UpsertSkillInput {
                id: "Code Reviewer".into(),
                name: "代码审查专家".into(),
                description: "指出潜在 bug 与性能问题".into(),
                instructions: "请只输出漏洞列表与修复代码。".into(),
            })
            .unwrap();
        assert_eq!(created.id, "code-reviewer");

        // Enable 1 custom skill and compose prompt
        let active_ids = vec!["code-reviewer".to_string()];
        let active = store.load_active_skills(&active_ids).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].name, "代码审查专家");

        let composed = compose_system_prompt("基础助手提示词", &active);
        assert!(composed.contains("基础助手提示词"));
        assert!(composed.contains("代码审查专家"));
        assert!(composed.contains("请只输出漏洞列表与修复代码。"));

        let composed_with_resume = compose_full_system_prompt(
            "基础助手提示词",
            Some("## 1. 候选人核心定位\n5年 Java 高级开发工程师"),
            &active,
        );
        assert!(composed_with_resume.contains("候选人专属简历画像"));
        assert!(composed_with_resume.contains("5年 Java 高级开发工程师"));
        assert!(composed_with_resume.contains("代码审查专家"));

        // Delete custom skill
        store.delete_skill("code-reviewer").unwrap();
        assert!(store.load_active_skills(&active_ids).unwrap().is_empty());
    }
}
