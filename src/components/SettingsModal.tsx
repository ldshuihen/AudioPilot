import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileText,
  KeyRound,
  Loader2,
  Pencil,
  Plus,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  Wand2,
  WifiOff,
  X,
  Zap,
} from "lucide-react";
import {
  isQwenRealtimeModel,
  QWEN_MODEL_OPTIONS,
  type AppConfig,
  type LocalServiceHealth,
  type QuickQaConfig,
  type QuickQaMatchResult,
  type QuickQaRule,
  type ResumeProfile,
  type SecretStatus,
  type SkillRecord,
  type UpsertSkillInput,
} from "../types/audio";

export type SettingsTabKey = "ai" | "resume" | "quick_qa" | "skills" | "vad" | "secrets" | "tts";

const SYSTEM_PROMPT_PRESETS: Array<{ id: string; label: string; prompt: string }> = [
  {
    id: "java-interview",
    label: "Java 面试实战版",
    prompt:
      "你正在协助候选人参加【Java 后端开发工程师】技术面试，请以候选人本人第一人称（“我...”）直接作答。\n" +
      "规则：\n" +
      "1. 语音识别可能存在同音错字，请优先往 Java 生态与后端技术方向自动纠偏理解（如 JVM、并发/JUC、Spring/SpringBoot/SpringCloud、MySQL/InnoDB、Redis、Kafka/RocketMQ、分布式事务、微服务高并发与线上排查）。\n" +
      "2. 当被问到“你是谁/自我介绍/项目经历”时，必须严格结合下方注入的【候选人专属简历画像】用第一人称回答，严禁编造未出现的公司或项目。\n" +
      "3. 结构清晰、直奔主题，禁止寒暄和复述问题：\n" +
      "   - 先用 1 句话给出核心结论\n" +
      "   - 再列 3~4 条简洁要点（原理 + 实战落地点 / 踩坑优化）\n" +
      "   - 尽量口语化、紧凑精炼，方便看屏幕顶部浮窗快速口述。",
  },
  {
    id: "general-interview",
    label: "通用面试副驾驶",
    prompt:
      "你是候选人的实时面试副驾驶，请以候选人本人第一人称（“我...”）回答面试官提问。\n" +
      "规则：\n" +
      "1. 若语音识别出现专业术语误差，请结合上下文与下方【候选人专属简历画像】自动纠偏。\n" +
      "2. 自我介绍与项目深挖必须严格依据真实简历经历，突出个人职责、关键方案与量化成果，不编造事实。\n" +
      "3. 禁止寒暄和复述题目；采用“一句话结论 + 3 个核心要点”输出，简洁口语化，便于在屏幕浮窗扫读复述。",
  },
  {
    id: "general-assistant",
    label: "通用语音助手",
    prompt:
      "你是 AudioPilot 智能语音助手。请准确理解用户刚录制的语音内容（自动忽略口语停顿与语气词），用简洁、清晰、有条理的中文直接回答问题或执行指令。",
  },
];

interface SettingsModalProps {
  config: AppConfig;
  initialTab?: SettingsTabKey;
  secrets: SecretStatus[];
  skills: SkillRecord[];
  skillsDir: string;
  resumeProfile: ResumeProfile;
  quickQaConfig: QuickQaConfig;
  localHealth: LocalServiceHealth | null;
  onSaveConfig: (cfg: AppConfig) => Promise<void>;
  onApplyOfflinePreset: () => Promise<void>;
  onSetSecret: (slot: string, value: string) => Promise<void>;
  onDeleteSecret: (slot: string) => Promise<void>;
  onToggleSkill: (skillId: string, enabled: boolean) => Promise<void>;
  onSaveSkill: (input: UpsertSkillInput, enableNow: boolean) => Promise<void>;
  onDeleteSkill: (skillId: string) => Promise<void>;
  onUploadResume: () => Promise<ResumeProfile | null>;
  onSaveResume: (profile: ResumeProfile) => Promise<ResumeProfile>;
  onAnalyzeResume: (params: {
    providerChoice: string;
    rawText: string;
    targetRole: string;
    targetJd: string;
  }) => Promise<ResumeProfile>;
  onEnhanceResume: (params: {
    providerChoice: string;
    rawText: string;
    targetRole: string;
    targetJd: string;
    extraInstructions: string;
  }) => Promise<ResumeProfile>;
  onExportEnhancedResume: (content: string) => Promise<string | null>;
  onSaveQuickQa: (cfg: QuickQaConfig) => Promise<QuickQaConfig>;
  onTestQuickQaMatch: (question: string) => Promise<QuickQaMatchResult | null>;
  onTriggerQuickQa: (ruleId: string) => Promise<void>;
  onRefreshLocalHealth: () => Promise<void>;
  onClose: () => void;
}

const SECRET_LABELS: Record<string, { title: string; hint: string }> = {
  qwen_api_key: {
    title: "Qwen (阿里云百炼 DashScope) API Key",
    hint: "同时驱动千问多模态语音理解（qwen3.8-omni-flash）与语音合成（qwen-audio-3.1-tts-flash）",
  },
  deepseek_api_key: {
    title: "DeepSeek API Key（DeepSeek ASR + DeepSeek-V4.1-Flash-1017）",
    hint: "DeepSeek 全链路共用同一个密钥，存入系统凭据库（Windows Credential Manager / Keychain）",
  },
  native_api_key: {
    title: "原生音频大模型 Key（Gemini / OpenAI Audio）",
    hint: "路线 A 使用，存入系统凭据库（Windows Credential Manager / Keychain）",
  },
  asr_api_key: {
    title: "ASR 语音转写 Key（Whisper / Groq）",
    hint: "路线 B 云端 ASR 使用；本地 whisper-server 可留空",
  },
  llm_api_key: {
    title: "文本大模型 Key（OpenAI / DeepSeek）",
    hint: "路线 B 云端 LLM 使用；本地 Ollama 可留空",
  },
  tts_api_key: {
    title: "云端 TTS Key（可选）",
    hint: "系统原生离线 TTS 无需配置 Key",
  },
};

export const SettingsModal: React.FC<SettingsModalProps> = ({
  config,
  initialTab = "ai",
  secrets,
  skills,
  skillsDir,
  resumeProfile,
  quickQaConfig,
  localHealth,
  onSaveConfig,
  onApplyOfflinePreset,
  onSetSecret,
  onDeleteSecret,
  onToggleSkill,
  onSaveSkill,
  onDeleteSkill,
  onUploadResume,
  onSaveResume,
  onAnalyzeResume,
  onEnhanceResume,
  onExportEnhancedResume,
  onSaveQuickQa,
  onTestQuickQaMatch,
  onTriggerQuickQa,
  onRefreshLocalHealth,
  onClose,
}) => {
  const [tab, setTab] = useState<SettingsTabKey>(initialTab);
  const [draft, setDraft] = useState<AppConfig>(config);
  const [resumeDraft, setResumeDraft] = useState<ResumeProfile>(resumeProfile);
  const [resumeProvider, setResumeProvider] = useState<string>("auto");
  const [resumeExtraHint, setResumeExtraHint] = useState<string>("");
  const [resumeSubTab, setResumeSubTab] = useState<"profile" | "enhanced" | "raw">(
    resumeProfile.profile_markdown.trim() ? "profile" : "raw"
  );
  const [enhancedRawEdit, setEnhancedRawEdit] = useState<boolean>(false);
  const [resumeBusy, setResumeBusy] = useState<null | "upload" | "analyze" | "enhance" | "save">(
    null
  );
  const [resumeStatusMsg, setResumeStatusMsg] = useState<{
    kind: "info" | "error";
    text: string;
  } | null>(null);
  const [copiedEnhanced, setCopiedEnhanced] = useState(false);
  const [promptPreviewOpen, setPromptPreviewOpen] = useState(false);
  const [copiedFullPrompt, setCopiedFullPrompt] = useState(false);

  const [secretInputs, setSecretInputs] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [editingSkill, setEditingSkill] = useState<UpsertSkillInput | null>(null);
  const [skillEnableNow, setSkillEnableNow] = useState(true);
  const [qaDraft, setQaDraft] = useState<QuickQaConfig>(quickQaConfig);
  const [editingQaRule, setEditingQaRule] = useState<QuickQaRule | null>(null);
  const [editingQaKeywordsText, setEditingQaKeywordsText] = useState<string>("");
  const [qaTestQuestion, setQaTestQuestion] = useState<string>("");
  const [qaTestResult, setQaTestResult] = useState<{
    tested: boolean;
    hit: QuickQaMatchResult | null;
  }>({ tested: false, hit: null });
  const [qaSaving, setQaSaving] = useState(false);
  const [qaStatusMsg, setQaStatusMsg] = useState<{
    kind: "info" | "error";
    text: string;
  } | null>(null);
  const modalBodyRef = useRef<HTMLDivElement | null>(null);
  const qaEditorRef = useRef<HTMLDivElement | null>(null);
  const qaTitleInputRef = useRef<HTMLInputElement | null>(null);
  const qaAnswerInputRef = useRef<HTMLTextAreaElement | null>(null);

  const pickNextUnusedQaHotkey = (rules: QuickQaRule[]): string => {
    const used = new Set(
      rules.map((r) => (r.hotkey || "").trim().toLowerCase()).filter(Boolean)
    );
    for (let i = 1; i <= 9; i++) {
      const candidate = `Alt+${i}`;
      if (!used.has(candidate.toLowerCase())) {
        return candidate;
      }
    }
    return "";
  };

  const focusQaEditor = () => {
    requestAnimationFrame(() => {
      qaEditorRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      qaTitleInputRef.current?.focus();
    });
  };

  const saveQuickQaPatch = async (
    nextCfg: QuickQaConfig,
    successText?: string
  ): Promise<QuickQaConfig | null> => {
    setQaSaving(true);
    setQaStatusMsg(null);
    try {
      const saved = await onSaveQuickQa(nextCfg);
      setQaDraft(saved);
      if (successText) {
        setQaStatusMsg({ kind: "info", text: successText });
      }
      return saved;
    } catch (err) {
      setQaStatusMsg({
        kind: "error",
        text: `保存固定问答失败：${err instanceof Error ? err.message : String(err)}`,
      });
      return null;
    } finally {
      setQaSaving(false);
    }
  };

  const persistEditingQaRule = async (): Promise<boolean> => {
    if (!editingQaRule) return true;
    const cleanTitle = editingQaRule.title.trim();
    const cleanAnswer = editingQaRule.answer.trim();
    if (!cleanTitle) {
      setQaStatusMsg({
        kind: "error",
        text: "请先填写「规则名称」（例如：姓名与学校 / 离职原因），再点击保存。",
      });
      requestAnimationFrame(() => {
        qaEditorRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        qaTitleInputRef.current?.focus();
      });
      return false;
    }
    if (!cleanAnswer) {
      setQaStatusMsg({
        kind: "error",
        text: "请先填写「预设回答内容」，再点击保存。",
      });
      requestAnimationFrame(() => {
        qaEditorRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        qaAnswerInputRef.current?.focus();
      });
      return false;
    }

    const parsedKeywords = editingQaKeywordsText
      .split(/[,，\n]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    const maxCharsRaw = Number(editingQaRule.max_question_chars);
    const priorityRaw = Number(editingQaRule.priority);
    const finalRule: QuickQaRule = {
      ...editingQaRule,
      id: (editingQaRule.id || "").trim(),
      title: cleanTitle,
      trigger_description: (editingQaRule.trigger_description || "").trim(),
      keywords: parsedKeywords,
      answer: editingQaRule.answer,
      hotkey: (editingQaRule.hotkey || "").trim(),
      max_question_chars: Number.isFinite(maxCharsRaw) ? Math.max(0, Math.trunc(maxCharsRaw)) : 36,
      priority: Number.isFinite(priorityRaw) ? Math.trunc(priorityRaw) : 10,
    };

    const exists =
      Boolean(finalRule.id) && qaDraft.rules.some((r) => r.id === finalRule.id);
    const nextRules = exists
      ? qaDraft.rules.map((r) => (r.id === finalRule.id ? finalRule : r))
      : [...qaDraft.rules, finalRule];
    const nextCfg: QuickQaConfig = {
      auto_match_enabled: Boolean(qaDraft.auto_match_enabled),
      match_mode: qaDraft.match_mode || "semantic_router",
      asr_precheck_mode: qaDraft.asr_precheck_mode || "auto",
      rules: nextRules,
    };

    const saved = await saveQuickQaPatch(
      nextCfg,
      `已保存固定问答「${finalRule.title}」并立即生效`
    );
    if (!saved) return false;
    setEditingQaRule(null);
    setEditingQaKeywordsText("");
    return true;
  };

  useEffect(() => {
    if (modalBodyRef.current) {
      modalBodyRef.current.scrollTop = 0;
    }
  }, [tab]);

  useEffect(() => {
    setDraft(config);
  }, [config]);

  useEffect(() => {
    setResumeDraft(resumeProfile);
  }, [resumeProfile]);

  useEffect(() => {
    setQaDraft(quickQaConfig);
  }, [quickQaConfig]);

  useEffect(() => {
    onRefreshLocalHealth();
  }, []);

  const handleSave = async () => {
    if (editingQaRule) {
      const hasDraftInput =
        Boolean(editingQaRule.id) ||
        Boolean(editingQaRule.title.trim()) ||
        Boolean(editingQaRule.answer.trim()) ||
        Boolean((editingQaRule.trigger_description || "").trim()) ||
        Boolean(editingQaKeywordsText.trim());
      if (hasDraftInput) {
        const qaSaved = await persistEditingQaRule();
        if (!qaSaved) {
          setTab("quick_qa");
          return;
        }
      }
    }
    setSaving(true);
    try {
      await onSaveConfig(draft);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ fontWeight: 700, fontSize: 15 }}>AudioPilot 引擎与 AI 设置</div>
          <button onClick={onClose} style={{ color: "var(--text-secondary)" }}>
            <X size={18} />
          </button>
        </div>

        <div className="modal-tabs">
          <button
            className={`modal-tab ${tab === "ai" ? "active" : ""}`}
            onClick={() => setTab("ai")}
          >
            大模型与提示词
          </button>
          <button
            className={`modal-tab ${tab === "resume" ? "active" : ""}`}
            onClick={() => setTab("resume")}
          >
            简历与优化{" "}
            {resumeProfile.enabled_in_prompt && resumeProfile.profile_markdown.trim()
              ? "✓"
              : ""}
          </button>
          <button
            className={`modal-tab ${tab === "quick_qa" ? "active" : ""}`}
            onClick={() => setTab("quick_qa")}
          >
            固定问答 ({qaDraft.rules.filter((r) => r.enabled || r.show_quick_button).length})
          </button>
          <button
            className={`modal-tab ${tab === "skills" ? "active" : ""}`}
            onClick={() => setTab("skills")}
          >
            Skills 技能 ({skills.filter((s) => s.enabled).length}/{skills.length})
          </button>
          <button
            className={`modal-tab ${tab === "vad" ? "active" : ""}`}
            onClick={() => setTab("vad")}
          >
            VAD 与音频编码
          </button>
          <button
            className={`modal-tab ${tab === "secrets" ? "active" : ""}`}
            onClick={() => setTab("secrets")}
          >
            OS 安全凭据库
          </button>
          <button
            className={`modal-tab ${tab === "tts" ? "active" : ""}`}
            onClick={() => setTab("tts")}
          >
            TTS 与回声门控
          </button>
        </div>

        <div className="modal-body" ref={modalBodyRef}>
          {tab === "ai" && (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  gap: 10,
                }}
              >
                <div style={{ fontSize: 12.5 }}>
                  <div style={{ fontWeight: 600 }}>本机离线服务探测</div>
                  <div style={{ color: "var(--text-secondary)", marginTop: 2 }}>
                    Ollama:{" "}
                    {localHealth?.ollama_reachable
                      ? `已连接 (${localHealth.ollama_models.slice(0, 3).join(", ") || "无已拉取模型"})`
                      : "未运行 (127.0.0.1:11434)"}
                    {" · "}FFmpeg Opus: {localHealth?.ffmpeg_available ? "可用" : "未检测到（自动用 WAV）"}
                  </div>
                </div>
                <button
                  className="btn-ghost"
                  onClick={async () => {
                    await onApplyOfflinePreset();
                  }}
                >
                  <WifiOff size={13} /> 一键全离线预设
                </button>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={draft.auto_reply_enabled}
                  onChange={(e) =>
                    setDraft({ ...draft, auto_reply_enabled: e.target.checked })
                  }
                />
                录音完成后自动调用大模型回复
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={draft.keep_history_messages}
                  onChange={(e) =>
                    setDraft({ ...draft, keep_history_messages: e.target.checked })
                  }
                />
                保留历史对话记录（关闭时默认仅保留当前对话，下次回复出现时自动删除上一轮记录）
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={draft.overlay_enabled}
                  onChange={(e) =>
                    setDraft({ ...draft, overlay_enabled: e.target.checked })
                  }
                />
                自动弹出屏幕顶部置顶回复浮窗（可拖动、支持共享隐身与 Ctrl+Shift+P 切换鼠标穿透）
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={draft.overlay_show_question ?? true}
                  onChange={(e) =>
                    setDraft({ ...draft, overlay_show_question: e.target.checked })
                  }
                />
                浮窗顶部显示提问者的问题（也可在浮窗右上角「提问」按钮或提问栏 × 随时手动关闭/开启）
              </label>

              <div className="field-grid">
                <div className="field">
                  <label>浮窗不透明度（越低越透明）：{Math.round((draft.overlay_opacity ?? 0.62) * 100)}%</label>
                  <input
                    type="range"
                    min={0.25}
                    max={0.95}
                    step={0.05}
                    value={draft.overlay_opacity ?? 0.62}
                    onChange={(e) =>
                      setDraft({ ...draft, overlay_opacity: parseFloat(e.target.value) })
                    }
                  />
                </div>
                <div className="field">
                  <label>浮窗默认缩放（尺寸 + 字号）：{Math.round((draft.overlay_scale ?? 1.0) * 100)}%</label>
                  <input
                    type="range"
                    min={0.6}
                    max={1.8}
                    step={0.1}
                    value={draft.overlay_scale ?? 1.0}
                    onChange={(e) =>
                      setDraft({ ...draft, overlay_scale: parseFloat(e.target.value) })
                    }
                  />
                </div>
              </div>

              <div className="field-grid">
                <div className="field">
                  <label>AI 推理路线</label>
                  <select
                    className="select-control"
                    value={draft.ai_mode}
                    onChange={(e) =>
                      setDraft({ ...draft, ai_mode: e.target.value as AppConfig["ai_mode"] })
                    }
                  >
                    <option value="qwen">Qwen 通义千问全链路（qwen3.8-omni-flash / qwen-audio-3.1-realtime-plus）</option>
                    <option value="deep_seek">DeepSeek 全链路（/v1/tools/asr + DeepSeek-V4.1-Flash-1017）</option>
                    <option value="native_audio">路线 A：原生多模态音频直连（Gemini / GPT-4o Audio）</option>
                    <option value="asr_cascade">路线 B：ASR 转写 + 文本 LLM 级联（支持全离线）</option>
                  </select>
                </div>

                <div className="field">
                  <label>多轮记忆窗口（条数）</label>
                  <input
                    type="number"
                    className="input-control"
                    min={0}
                    max={40}
                    value={draft.context_window_messages}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        context_window_messages: Number(e.target.value) || 0,
                      })
                    }
                  />
                </div>

                {draft.ai_mode === "qwen" ? (
                  <>
                    <div className="field full">
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          flexWrap: "wrap",
                          gap: 8,
                        }}
                      >
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                          <span>Qwen 语音对话模型</span>
                          <span
                            style={{
                              fontSize: 11,
                              padding: "1px 7px",
                              borderRadius: 999,
                              fontWeight: 600,
                              background: isQwenRealtimeModel(draft.qwen_model)
                                ? "rgba(56, 189, 248, 0.16)"
                                : "rgba(52, 211, 153, 0.15)",
                              color: isQwenRealtimeModel(draft.qwen_model)
                                ? "#7dd3fc"
                                : "#6ee7b7",
                              border: isQwenRealtimeModel(draft.qwen_model)
                                ? "1px solid rgba(56, 189, 248, 0.4)"
                                : "1px solid rgba(52, 211, 153, 0.35)",
                            }}
                          >
                            {isQwenRealtimeModel(draft.qwen_model)
                              ? "Realtime WebSocket"
                              : "HTTP 多模态直连"}
                          </span>
                        </label>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {QWEN_MODEL_OPTIONS.slice(0, 4).map((opt) => {
                            const active = draft.qwen_model.trim() === opt.id;
                            return (
                              <button
                                key={opt.id}
                                type="button"
                                className="icon-chip"
                                title={opt.desc}
                                onClick={() => setDraft({ ...draft, qwen_model: opt.id })}
                                style={
                                  active
                                    ? {
                                        borderColor: "rgba(56, 189, 248, 0.7)",
                                        background: "rgba(56, 189, 248, 0.18)",
                                        color: "#e0f2fe",
                                        fontWeight: 600,
                                      }
                                    : undefined
                                }
                              >
                                {active ? <Check size={10} /> : null}
                                {opt.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        <select
                          className="select-control"
                          style={{ flex: "1 1 260px" }}
                          value={
                            QWEN_MODEL_OPTIONS.some((o) => o.id === draft.qwen_model.trim())
                              ? draft.qwen_model.trim()
                              : "__custom__"
                          }
                          onChange={(e) => {
                            if (e.target.value !== "__custom__") {
                              setDraft({ ...draft, qwen_model: e.target.value });
                            }
                          }}
                        >
                          {QWEN_MODEL_OPTIONS.map((opt) => (
                            <option key={opt.id} value={opt.id}>
                              {opt.label} — {opt.desc}
                            </option>
                          ))}
                          {!QWEN_MODEL_OPTIONS.some((o) => o.id === draft.qwen_model.trim()) && (
                            <option value="__custom__">
                              自定义模型：{draft.qwen_model || "(未填写)"}
                            </option>
                          )}
                        </select>
                        <input
                          className="input-control"
                          style={{ flex: "1 1 200px" }}
                          list="qwen-omni-models"
                          placeholder="或直接输入自定义 Qwen 模型名"
                          value={draft.qwen_model}
                          onChange={(e) => setDraft({ ...draft, qwen_model: e.target.value })}
                        />
                      </div>
                      <datalist id="qwen-omni-models">
                        {QWEN_MODEL_OPTIONS.map((opt) => (
                          <option key={opt.id} value={opt.id} />
                        ))}
                      </datalist>
                      <span className="field-hint">
                        {isQwenRealtimeModel(draft.qwen_model)
                          ? "Realtime 模型将自动通过 DashScope WebSocket (/api-ws/v1/realtime) 流式发送 16kHz PCM 语音并接收回复；简历分析等纯文本任务会自动回退到 qwen3.8-omni-flash"
                          : "单次 HTTP 多模态直连（/chat/completions）理解语音输入；语音播报由 TTS 标签页的 qwen-audio-3.1-tts-flash 承担"}
                      </span>
                    </div>
                    <div className="field">
                      <label>深度思考（enable_thinking）</label>
                      <select
                        className="select-control"
                        disabled={isQwenRealtimeModel(draft.qwen_model)}
                        value={draft.qwen_enable_thinking ? "true" : "false"}
                        onChange={(e) =>
                          setDraft({ ...draft, qwen_enable_thinking: e.target.value === "true" })
                        }
                      >
                        <option value="false">关闭（语音对话首字最快，推荐）</option>
                        <option value="true">开启（复杂问题深度推理）</option>
                      </select>
                      {isQwenRealtimeModel(draft.qwen_model) && (
                        <span className="field-hint">
                          Realtime WebSocket 模型不适用 HTTP enable_thinking 参数
                        </span>
                      )}
                    </div>
                    <div className="field">
                      <label>DashScope Base URL（兼容 HTTP 或自定义 wss://）</label>
                      <input
                        className="input-control"
                        value={draft.qwen_base_url}
                        onChange={(e) => setDraft({ ...draft, qwen_base_url: e.target.value })}
                      />
                      <span className="field-hint">
                        默认 https://dashscope.aliyuncs.com/compatible-mode/v1；Realtime 模式会自动推导 wss://.../api-ws/v1/realtime，也可直接填专属地域域名
                      </span>
                    </div>
                  </>
                ) : draft.ai_mode === "deep_seek" ? (
                  <>
                    <div className="field">
                      <label>DeepSeek 模型</label>
                      <input
                        className="input-control"
                        list="deepseek-models"
                        value={draft.deepseek_model}
                        onChange={(e) => setDraft({ ...draft, deepseek_model: e.target.value })}
                      />
                      <datalist id="deepseek-models">
                        <option value="DeepSeek-V4.1-Flash-1017" />
                        <option value="deepseek-flash" />
                        <option value="DeepSeek-V4-Pro" />
                        <option value="deepseek-v4-pro" />
                      </datalist>
                      <span className="field-hint">
                        DeepSeek-V4.1-Flash-1017 自动映射官方 deepseek-flash 端点，并自动调用 /v1/tools/asr 语音转写
                      </span>
                    </div>
                    <div className="field">
                      <label>思考强度（reasoning_effort）</label>
                      <select
                        className="select-control"
                        value={draft.deepseek_reasoning_effort}
                        onChange={(e) =>
                          setDraft({ ...draft, deepseek_reasoning_effort: e.target.value })
                        }
                      >
                        <option value="low">low（语音对话推荐，首字最快）</option>
                        <option value="high">high（深度推理）</option>
                        <option value="max">max（最高强度推理）</option>
                      </select>
                    </div>
                    <div className="field full">
                      <label>DeepSeek API Base URL</label>
                      <input
                        className="input-control"
                        value={draft.deepseek_base_url}
                        onChange={(e) => setDraft({ ...draft, deepseek_base_url: e.target.value })}
                      />
                    </div>
                  </>
                ) : draft.ai_mode === "native_audio" ? (
                  <>
                    <div className="field">
                      <label>多模态协议格式</label>
                      <select
                        className="select-control"
                        value={draft.native_vendor}
                        onChange={(e) => {
                          const vendor = e.target.value as AppConfig["native_vendor"];
                          setDraft({
                            ...draft,
                            native_vendor: vendor,
                            native_base_url:
                              vendor === "gemini"
                                ? "https://generativelanguage.googleapis.com/v1beta"
                                : "https://api.openai.com/v1",
                            native_model:
                              vendor === "gemini"
                                ? "gemini-2.5-flash"
                                : "gpt-4o-audio-preview",
                          });
                        }}
                      >
                        <option value="gemini">Google Gemini (Native Audio SSE)</option>
                        <option value="open_ai_audio">OpenAI Audio / Compatible (input_audio)</option>
                      </select>
                    </div>
                    <div className="field">
                      <label>模型名称</label>
                      <input
                        className="input-control"
                        value={draft.native_model}
                        onChange={(e) => setDraft({ ...draft, native_model: e.target.value })}
                      />
                    </div>
                    <div className="field full">
                      <label>API Base URL</label>
                      <input
                        className="input-control"
                        value={draft.native_base_url}
                        onChange={(e) => setDraft({ ...draft, native_base_url: e.target.value })}
                      />
                    </div>
                  </>
                ) : (
                  <>
                    <div className="field">
                      <label>ASR 端点 Base URL（兼容 Whisper / 本地 whisper-server）</label>
                      <input
                        className="input-control"
                        value={draft.asr_base_url}
                        onChange={(e) => setDraft({ ...draft, asr_base_url: e.target.value })}
                      />
                    </div>
                    <div className="field">
                      <label>ASR 模型与语言</label>
                      <div style={{ display: "flex", gap: 6 }}>
                        <input
                          className="input-control"
                          style={{ flex: 1 }}
                          value={draft.asr_model}
                          onChange={(e) => setDraft({ ...draft, asr_model: e.target.value })}
                        />
                        <input
                          className="input-control"
                          style={{ width: 70 }}
                          value={draft.asr_language}
                          onChange={(e) => setDraft({ ...draft, asr_language: e.target.value })}
                        />
                      </div>
                    </div>
                    <div className="field">
                      <label>LLM 端点 Base URL（兼容 OpenAI / DeepSeek / Ollama）</label>
                      <input
                        className="input-control"
                        value={draft.llm_base_url}
                        onChange={(e) => setDraft({ ...draft, llm_base_url: e.target.value })}
                      />
                    </div>
                    <div className="field">
                      <label>LLM 模型名称</label>
                      <input
                        className="input-control"
                        value={draft.llm_model}
                        onChange={(e) => setDraft({ ...draft, llm_model: e.target.value })}
                      />
                    </div>
                  </>
                )}

                <div className="field full">
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      flexWrap: "wrap",
                      gap: 6,
                    }}
                  >
                    <label>系统提示词（System Prompt）</label>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {SYSTEM_PROMPT_PRESETS.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          className="icon-chip"
                          onClick={() =>
                            setDraft({ ...draft, system_prompt: preset.prompt })
                          }
                          title={`一键填入「${preset.label}」系统提示词模板`}
                        >
                          <Wand2 size={10} /> {preset.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <textarea
                    rows={5}
                    className="textarea-control"
                    value={draft.system_prompt}
                    onChange={(e) => setDraft({ ...draft, system_prompt: e.target.value })}
                  />
                  <span className="field-hint" style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span>
                      当前实时拼装：全局系统提示词
                      {resumeProfile.enabled_in_prompt && resumeProfile.profile_markdown.trim()
                        ? ` + 专属简历画像（${resumeProfile.source_file_name || "已保存"}）`
                        : "（未启用专属简历画像）"}
                      {skills.some((s) => s.enabled)
                        ? ` + ${skills.filter((s) => s.enabled).length} 个已启用 Skill`
                        : ""}
                    </span>
                    <button
                      type="button"
                      className="icon-chip"
                      onClick={() => setTab("resume")}
                      style={{ color: "#38bdf8" }}
                    >
                      <FileText size={10} /> 去上传/管理简历画像
                    </button>
                  </span>

                  {/* Collapsible Live Composed Full System Prompt Preview */}
                  {(() => {
                    const baseStr = draft.system_prompt.trim();
                    const activeResumeMd =
                      resumeProfile.enabled_in_prompt && resumeProfile.profile_markdown.trim()
                        ? resumeProfile.profile_markdown.trim()
                        : "";
                    const activeSkills = skills.filter((s) => s.enabled);

                    const parts: string[] = [];
                    if (baseStr) parts.push(baseStr);
                    if (activeResumeMd) {
                      parts.push(
                        "# 候选人专属简历画像（真实背景依据）\n" +
                          "以下是用户的真实个人简历提炼信息。当语音涉及自我介绍、工作经历、项目细节、技术选型或面试提问时：\n" +
                          "- 必须以第一人称（“我...”）严格结合下方真实经历作答，严禁编造简历中未出现的公司、项目或量化数据。\n" +
                          "- 若语音转写存在专业名词同音错字，请优先结合下方技术栈与项目关键词自动纠偏后再作答。\n" +
                          "- 回答直奔主题、条理清晰、精炼口语化，便于用户看屏幕浮窗快速复述。\n\n" +
                          activeResumeMd
                      );
                    }
                    if (activeSkills.length > 0) {
                      let skillBlock =
                        "# 已激活的专项技能（Skills）\n" +
                        "请优先严格遵守以下已启用技能的规则与输出格式要求：\n";
                      activeSkills.forEach((sk, idx) => {
                        skillBlock += `\n## Skill ${idx + 1}: ${sk.name}\n`;
                        if (sk.description) {
                          skillBlock += `简介：${sk.description}\n`;
                        }
                        skillBlock += `${sk.instructions}\n`;
                      });
                      parts.push(skillBlock.trimEnd());
                    }

                    const fullPrompt = parts.join("\n\n");
                    const totalChars = fullPrompt.length;
                    const estTokens = Math.max(1, Math.round(totalChars * 0.65));

                    return (
                      <div className="prompt-preview-box">
                        <div className="prompt-preview-header">
                          <button
                            type="button"
                            className="prompt-preview-toggle"
                            onClick={() => setPromptPreviewOpen((v) => !v)}
                          >
                            {promptPreviewOpen ? (
                              <ChevronDown size={13} />
                            ) : (
                              <ChevronRight size={13} />
                            )}
                            <span>预览完整生效提示词</span>
                            <span className="prompt-preview-stats">
                              共 {totalChars} 字 · 约 ~{estTokens} tokens（全局 {baseStr.length} 字
                              {activeResumeMd ? ` + 简历画像 ${activeResumeMd.length} 字` : ""}
                              {activeSkills.length > 0
                                ? ` + ${activeSkills.length} 个 Skill`
                                : ""}
                              ）
                            </span>
                          </button>
                          {promptPreviewOpen && fullPrompt && (
                            <button
                              type="button"
                              className="icon-chip"
                              onClick={async () => {
                                try {
                                  await navigator.clipboard.writeText(fullPrompt);
                                  setCopiedFullPrompt(true);
                                  setTimeout(() => setCopiedFullPrompt(false), 1500);
                                } catch {
                                  // ignore clipboard error
                                }
                              }}
                            >
                              {copiedFullPrompt ? <Check size={10} /> : <Copy size={10} />}
                              {copiedFullPrompt ? "已复制" : "复制全文"}
                            </button>
                          )}
                        </div>
                        {promptPreviewOpen && (
                          <pre className="prompt-preview-body">
                            {fullPrompt || "（当前未填写任何系统提示词、简历画像或 Skills）"}
                          </pre>
                        )}
                      </div>
                    );
                  })()}
                </div>
              </div>
            </>
          )}

          {tab === "resume" && (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  gap: 10,
                }}
              >
                <div style={{ fontSize: 12 }}>
                  <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    <FileText size={14} color="#38bdf8" />
                    上传简历（PDF / Word .docx / TXT / MD）→ 生成专属画像 &amp; DeepSeek 深度润色
                  </div>
                  <div style={{ color: "var(--text-muted)", marginTop: 3 }}>
                    {resumeDraft.source_file_name
                      ? `已载入简历：${resumeDraft.source_file_name}（${resumeDraft.raw_text.length} 字）`
                      : "尚未上传简历文件，可点击右侧上传 PDF/Word，或直接在下方粘贴简历原文"}
                    {resumeDraft.last_model_used ? ` · 最近使用：${resumeDraft.last_model_used}` : ""}
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <select
                    className="select-control"
                    value={resumeProvider}
                    onChange={(e) => setResumeProvider(e.target.value)}
                    title="选择用于分析与完善简历的大模型（直接使用 OS 凭据库已有 Key）"
                    style={{ fontSize: 12, padding: "5px 8px" }}
                  >
                    <option value="auto">自动优先 DeepSeek</option>
                    <option value="deepseek">DeepSeek ({draft.deepseek_model})</option>
                    <option value="qwen">Qwen ({draft.qwen_model})</option>
                    <option value="llm">自定义 LLM ({draft.llm_model})</option>
                  </select>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={resumeBusy !== null}
                    onClick={async () => {
                      setResumeBusy("upload");
                      setResumeStatusMsg(null);
                      try {
                        const updated = await onUploadResume();
                        if (updated) {
                          setResumeDraft(updated);
                          setResumeSubTab("raw");
                          setResumeStatusMsg({
                            kind: "info",
                            text: `已解析「${updated.source_file_name}」（共 ${updated.raw_text.length} 字）。请点击下方「AI 分析生成专属简历画像」或「DeepSeek 深度完善简历」。`,
                          });
                        }
                      } catch (e) {
                        setResumeStatusMsg({ kind: "error", text: String(e) });
                      } finally {
                        setResumeBusy(null);
                      }
                    }}
                  >
                    {resumeBusy === "upload" ? (
                      <Loader2 size={13} className="spin" />
                    ) : (
                      <Upload size={13} />
                    )}
                    上传简历 PDF / Word
                  </button>
                </div>
              </div>

              {resumeStatusMsg && (
                <div
                  style={{
                    padding: "8px 11px",
                    borderRadius: 8,
                    fontSize: 12,
                    background:
                      resumeStatusMsg.kind === "error"
                        ? "rgba(239, 68, 68, 0.12)"
                        : "rgba(56, 189, 248, 0.12)",
                    border:
                      resumeStatusMsg.kind === "error"
                        ? "1px solid rgba(248, 113, 113, 0.4)"
                        : "1px solid rgba(56, 189, 248, 0.35)",
                    color: resumeStatusMsg.kind === "error" ? "#fca5a5" : "#bae6fd",
                  }}
                >
                  {resumeStatusMsg.text}
                </div>
              )}

              <div className="field-grid">
                <div className="field">
                  <label>目标应聘岗位（可选）</label>
                  <input
                    className="input-control"
                    placeholder="例如：Java 高级后端工程师 / 分布式架构师"
                    value={resumeDraft.target_role}
                    onChange={(e) =>
                      setResumeDraft({ ...resumeDraft, target_role: e.target.value })
                    }
                  />
                </div>
                <div className="field">
                  <label>补充优化方向（可选）</label>
                  <input
                    className="input-control"
                    placeholder="例如：突出高并发、JVM 调优、MySQL/Redis 性能优化"
                    value={resumeExtraHint}
                    onChange={(e) => setResumeExtraHint(e.target.value)}
                  />
                </div>
                <div className="field full">
                  <label>目标岗位 JD / 任职要求（可选，便于针对性生成画像与润色）</label>
                  <textarea
                    rows={2}
                    className="textarea-control"
                    placeholder="可粘贴目标岗位 JD，不填也可直接基于简历本身生成画像与完善..."
                    value={resumeDraft.target_jd}
                    onChange={(e) =>
                      setResumeDraft({ ...resumeDraft, target_jd: e.target.value })
                    }
                  />
                </div>
              </div>

              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 8,
                }}
              >
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={resumeDraft.enabled_in_prompt}
                    onChange={async (e) => {
                      const next = { ...resumeDraft, enabled_in_prompt: e.target.checked };
                      setResumeDraft(next);
                      try {
                        await onSaveResume(next);
                      } catch (err) {
                        setResumeStatusMsg({ kind: "error", text: String(err) });
                      }
                    }}
                  />
                  自动将专属简历画像注入系统提示词（面试问答第一人称实时生效）
                </label>

                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={resumeBusy !== null || !resumeDraft.raw_text.trim()}
                    onClick={async () => {
                      setResumeBusy("analyze");
                      setResumeStatusMsg(null);
                      try {
                        const updated = await onAnalyzeResume({
                          providerChoice: resumeProvider,
                          rawText: resumeDraft.raw_text,
                          targetRole: resumeDraft.target_role,
                          targetJd: resumeDraft.target_jd,
                        });
                        setResumeDraft(updated);
                        setResumeSubTab("profile");
                        setResumeStatusMsg({
                          kind: "info",
                          text: `已通过 ${updated.last_model_used || "AI"} 生成专属简历画像，并自动开启系统提示词注入！`,
                        });
                      } catch (e) {
                        setResumeStatusMsg({ kind: "error", text: String(e) });
                      } finally {
                        setResumeBusy(null);
                      }
                    }}
                  >
                    {resumeBusy === "analyze" ? (
                      <Loader2 size={13} className="spin" />
                    ) : (
                      <Sparkles size={13} />
                    )}
                    {resumeBusy === "analyze" ? "正在提炼画像..." : "AI 分析生成专属画像"}
                  </button>

                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={resumeBusy !== null || !resumeDraft.raw_text.trim()}
                    style={{
                      borderColor: "rgba(52, 211, 153, 0.5)",
                      color: "#6ee7b7",
                    }}
                    onClick={async () => {
                      setResumeBusy("enhance");
                      setResumeStatusMsg(null);
                      try {
                        const updated = await onEnhanceResume({
                          providerChoice: resumeProvider,
                          rawText: resumeDraft.raw_text,
                          targetRole: resumeDraft.target_role,
                          targetJd: resumeDraft.target_jd,
                          extraInstructions: resumeExtraHint,
                        });
                        setResumeDraft(updated);
                        setResumeSubTab("enhanced");
                        setEnhancedRawEdit(false);
                        setResumeStatusMsg({
                          kind: "info",
                          text: `已通过 ${updated.last_model_used || "DeepSeek"} 完成简历深度诊断、STAR 重写与面试押题！`,
                        });
                      } catch (e) {
                        setResumeStatusMsg({ kind: "error", text: String(e) });
                      } finally {
                        setResumeBusy(null);
                      }
                    }}
                  >
                    {resumeBusy === "enhance" ? (
                      <Loader2 size={13} className="spin" />
                    ) : (
                      <Wand2 size={13} />
                    )}
                    {resumeBusy === "enhance" ? "DeepSeek 润色中..." : "DeepSeek 深度完善简历"}
                  </button>
                </div>
              </div>

              <div className="pill-toggle" style={{ alignSelf: "flex-start" }}>
                <button
                  type="button"
                  className={resumeSubTab === "profile" ? "active" : ""}
                  onClick={() => setResumeSubTab("profile")}
                >
                  专属简历画像（注入提示词）
                </button>
                <button
                  type="button"
                  className={resumeSubTab === "enhanced" ? "active" : ""}
                  onClick={() => setResumeSubTab("enhanced")}
                >
                  AI 完善版简历（诊断+重写+押题）
                </button>
                <button
                  type="button"
                  className={resumeSubTab === "raw" ? "active" : ""}
                  onClick={() => setResumeSubTab("raw")}
                >
                  原始简历文本（{resumeDraft.raw_text.length} 字）
                </button>
              </div>

              {resumeSubTab === "profile" && (
                <div className="field full" style={{ gap: 8 }}>
                  <textarea
                    rows={10}
                    className="textarea-control"
                    placeholder="点击上方「AI 分析生成专属画像」自动生成，或直接手动编写您的核心背景与项目速查卡..."
                    value={resumeDraft.profile_markdown}
                    onChange={(e) =>
                      setResumeDraft({ ...resumeDraft, profile_markdown: e.target.value })
                    }
                  />
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span className="field-hint">
                      修改后点右侧保存，下一条语音回复立即生效（无需新建会话）
                    </span>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={resumeBusy !== null}
                      onClick={async () => {
                        setResumeBusy("save");
                        try {
                          const saved = await onSaveResume(resumeDraft);
                          setResumeDraft(saved);
                          setResumeStatusMsg({ kind: "info", text: "专属简历画像已保存并生效" });
                        } catch (e) {
                          setResumeStatusMsg({ kind: "error", text: String(e) });
                        } finally {
                          setResumeBusy(null);
                        }
                      }}
                    >
                      <Check size={13} /> 保存专属画像
                    </button>
                  </div>
                </div>
              )}

              {resumeSubTab === "enhanced" && (
                <div className="field full" style={{ gap: 8 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className="icon-chip"
                        onClick={() => setEnhancedRawEdit((v) => !v)}
                      >
                        <Pencil size={11} /> {enhancedRawEdit ? "切换预览" : "编辑 Markdown"}
                      </button>
                      <button
                        type="button"
                        className="icon-chip"
                        disabled={!resumeDraft.enhanced_markdown.trim()}
                        onClick={async () => {
                          try {
                            await navigator.clipboard.writeText(resumeDraft.enhanced_markdown);
                            setCopiedEnhanced(true);
                            setTimeout(() => setCopiedEnhanced(false), 1600);
                          } catch {
                            // ignore clipboard error
                          }
                        }}
                      >
                        {copiedEnhanced ? <Check size={11} /> : <Copy size={11} />}
                        {copiedEnhanced ? "已复制" : "一键复制"}
                      </button>
                      <button
                        type="button"
                        className="icon-chip"
                        disabled={!resumeDraft.enhanced_markdown.trim()}
                        onClick={async () => {
                          try {
                            const out = await onExportEnhancedResume(resumeDraft.enhanced_markdown);
                            if (out) {
                              setResumeStatusMsg({
                                kind: "info",
                                text: `完善版简历已导出到：${out}`,
                              });
                            }
                          } catch (e) {
                            setResumeStatusMsg({ kind: "error", text: String(e) });
                          }
                        }}
                      >
                        <Download size={11} /> 导出 .md
                      </button>
                    </div>
                    <button
                      type="button"
                      className="icon-chip"
                      disabled={resumeBusy !== null || !resumeDraft.enhanced_markdown.trim()}
                      style={{ color: "#38bdf8" }}
                      title="基于完善版简历重新提炼专属画像，让面试实时回答也同步采用优化后的表达"
                      onClick={async () => {
                        setResumeBusy("analyze");
                        setResumeStatusMsg(null);
                        try {
                          const updated = await onAnalyzeResume({
                            providerChoice: resumeProvider,
                            rawText: resumeDraft.enhanced_markdown,
                            targetRole: resumeDraft.target_role,
                            targetJd: resumeDraft.target_jd,
                          });
                          // Keep original raw_text intact while updating profile_markdown
                          const merged = await onSaveResume({
                            ...updated,
                            raw_text: resumeDraft.raw_text,
                          });
                          setResumeDraft(merged);
                          setResumeSubTab("profile");
                          setResumeStatusMsg({
                            kind: "info",
                            text: "已根据完善版简历同步更新「专属简历画像」并自动注入系统提示词！",
                          });
                        } catch (e) {
                          setResumeStatusMsg({ kind: "error", text: String(e) });
                        } finally {
                          setResumeBusy(null);
                        }
                      }}
                    >
                      <Sparkles size={11} /> 用完善版更新专属画像
                    </button>
                  </div>

                  {enhancedRawEdit || !resumeDraft.enhanced_markdown.trim() ? (
                    <textarea
                      rows={11}
                      className="textarea-control"
                      placeholder="点击上方「DeepSeek 深度完善简历」按钮，由 DeepSeek 对您的简历做短板诊断、STAR 法则专业重写与面试高频押题..."
                      value={resumeDraft.enhanced_markdown}
                      onChange={(e) =>
                        setResumeDraft({ ...resumeDraft, enhanced_markdown: e.target.value })
                      }
                    />
                  ) : (
                    <div
                      className="md-body"
                      style={{
                        maxHeight: 300,
                        overflowY: "auto",
                        padding: "12px 14px",
                        borderRadius: 10,
                        background: "var(--bg-base)",
                        border: "1px solid var(--border)",
                        fontSize: 12.5,
                        lineHeight: 1.65,
                      }}
                    >
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {resumeDraft.enhanced_markdown}
                      </ReactMarkdown>
                    </div>
                  )}
                </div>
              )}

              {resumeSubTab === "raw" && (
                <div className="field full" style={{ gap: 8 }}>
                  <textarea
                    rows={10}
                    className="textarea-control"
                    placeholder="上传 PDF / Word (.docx) 后自动提取显示在这里；也可以直接粘贴或编辑您的简历全文..."
                    value={resumeDraft.raw_text}
                    onChange={(e) =>
                      setResumeDraft({ ...resumeDraft, raw_text: e.target.value })
                    }
                  />
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span className="field-hint">
                      简历原文仅保存在本机数据目录 resume_profile.json，绝不上传至非您配置的大模型之外的任何服务
                    </span>
                    <button
                      type="button"
                      className="btn-ghost"
                      disabled={resumeBusy !== null}
                      onClick={async () => {
                        setResumeBusy("save");
                        try {
                          const saved = await onSaveResume(resumeDraft);
                          setResumeDraft(saved);
                          setResumeStatusMsg({ kind: "info", text: "原始简历文本已保存" });
                        } catch (e) {
                          setResumeStatusMsg({ kind: "error", text: String(e) });
                        } finally {
                          setResumeBusy(null);
                        }
                      }}
                    >
                      <Check size={13} /> 保存原文
                    </button>
                  </div>
                </div>
              )}
            </>
          )}

          {tab === "quick_qa" && (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  gap: 10,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ fontSize: 12, flex: "1 1 320px" }}>
                  <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    <Zap size={14} color="#f59e0b" />
                    固定问答直出（大模型语义直判秒替换 + 浮窗按钮 / 全局热键 0ms 秒出）
                  </div>
                  <div style={{ color: "var(--text-muted)", marginTop: 3 }}>
                    仅保存在本机 quick_qa.json（绝不打包上传）；语义直判模式仅向模型传递规则 ID 与触发场景，
                    <strong>绝不发送你的真实预设答案正文</strong>。
                  </div>
                </div>
                <button
                  type="button"
                  className="btn-primary"
                  onClick={() => {
                    setQaStatusMsg(null);
                    setEditingQaRule({
                      id: "",
                      title: "",
                      trigger_description: "",
                      keywords: [],
                      answer: "",
                      enabled: true,
                      show_quick_button: true,
                      hotkey: pickNextUnusedQaHotkey(qaDraft.rules),
                      max_question_chars: 36,
                      priority: 10,
                    });
                    setEditingQaKeywordsText("");
                    focusQaEditor();
                  }}
                >
                  <Plus size={13} /> 新增固定问答
                </button>
              </div>

              {qaStatusMsg && (
                <div
                  style={{
                    padding: "8px 12px",
                    borderRadius: 8,
                    fontSize: 12,
                    background:
                      qaStatusMsg.kind === "error"
                        ? "rgba(239, 68, 68, 0.14)"
                        : "rgba(16, 185, 129, 0.14)",
                    border:
                      qaStatusMsg.kind === "error"
                        ? "1px solid rgba(248, 113, 113, 0.5)"
                        : "1px solid rgba(52, 211, 153, 0.45)",
                    color: qaStatusMsg.kind === "error" ? "#fca5a5" : "#6ee7b7",
                  }}
                >
                  {qaStatusMsg.text}
                </div>
              )}

              {/* Create / Edit Rule Editor (placed right under top bar so it is immediately visible) */}
              {editingQaRule && (
                <div
                  ref={qaEditorRef}
                  style={{
                    padding: 14,
                    borderRadius: 10,
                    background: "rgba(245, 158, 11, 0.08)",
                    border: "1px solid rgba(251, 191, 36, 0.45)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <div style={{ fontSize: 13, fontWeight: 600 }}>
                      {editingQaRule.id ? "编辑固定问答规则" : "新建固定问答规则"}
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        type="button"
                        className="btn-ghost"
                        style={{ padding: "4px 10px", fontSize: 12 }}
                        onClick={() => {
                          setEditingQaRule(null);
                          setQaStatusMsg(null);
                        }}
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        className="btn-primary"
                        style={{ padding: "4px 10px", fontSize: 12 }}
                        disabled={qaSaving}
                        onClick={() => {
                          void persistEditingQaRule();
                        }}
                      >
                        <Check size={13} /> {qaSaving ? "保存中..." : "保存规则并立即生效"}
                      </button>
                    </div>
                  </div>
                  <div className="field-grid">
                    <div className="field">
                      <label>
                        规则名称 <span style={{ color: "#f87171" }}>*</span>
                        （必填，也用于快捷按钮文字）
                      </label>
                      <input
                        ref={qaTitleInputRef}
                        className="input-control"
                        placeholder="例如：姓名与学校 / 自我介绍 / 离职原因"
                        value={editingQaRule.title}
                        onChange={(e) =>
                          setEditingQaRule({ ...editingQaRule, title: e.target.value })
                        }
                      />
                    </div>
                    <div className="field">
                      <label>全局秒出热键（可选，例如 Alt+1 ~ Alt+9）</label>
                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                        <input
                          className="input-control"
                          style={{ flex: 1 }}
                          placeholder="留空不绑定，如 Alt+1"
                          value={editingQaRule.hotkey}
                          onChange={(e) =>
                            setEditingQaRule({ ...editingQaRule, hotkey: e.target.value })
                          }
                        />
                        {["Alt+1", "Alt+2", "Alt+3"].map((hk) => (
                          <button
                            key={hk}
                            type="button"
                            className="icon-chip"
                            onClick={() => setEditingQaRule({ ...editingQaRule, hotkey: hk })}
                          >
                            {hk}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="field full">
                      <label>
                        触发场景描述（给方案 B 大模型语义判断使用，写清楚“问什么才触发、什么不触发”）
                      </label>
                      <textarea
                        rows={2}
                        className="textarea-control"
                        placeholder="例如：当面试官问我的真实姓名、怎么称呼、本科/硕士毕业学校或学历专业时触发（问学校期间做的技术项目细节时不要触发）"
                        value={editingQaRule.trigger_description || ""}
                        onChange={(e) =>
                          setEditingQaRule({
                            ...editingQaRule,
                            trigger_description: e.target.value,
                          })
                        }
                      />
                    </div>
                    <div className="field full">
                      <label>
                        参考触发关键词（可选，方案 B 中作语义参考词；关键词模式中逗号分隔，<code>+</code>{" "}
                        表示同时包含，<code>=</code> 表示精确匹配）
                      </label>
                      <input
                        className="input-control"
                        placeholder="例如：叫什么名字, 哪个学校, 毕业院校, 毕业+学校"
                        value={editingQaKeywordsText}
                        onChange={(e) => setEditingQaKeywordsText(e.target.value)}
                      />
                    </div>
                    <div className="field">
                      <label>防误触最大问句字数（0 表示不限，推荐 25~40）</label>
                      <input
                        type="number"
                        className="input-control"
                        min={0}
                        max={200}
                        step={1}
                        value={editingQaRule.max_question_chars}
                        onChange={(e) => {
                          const n = Number(e.target.value);
                          setEditingQaRule({
                            ...editingQaRule,
                            max_question_chars: Number.isFinite(n) ? Math.max(0, Math.trunc(n)) : 0,
                          });
                        }}
                      />
                      <span className="field-hint">
                        避免长技术题顺带提到“学校/项目”时误触发短答
                      </span>
                    </div>
                    <div className="field">
                      <label>匹配优先级（数值越大越优先）</label>
                      <input
                        type="number"
                        className="input-control"
                        step={1}
                        value={editingQaRule.priority}
                        onChange={(e) => {
                          const n = Number(e.target.value);
                          setEditingQaRule({
                            ...editingQaRule,
                            priority: Number.isFinite(n) ? Math.trunc(n) : 0,
                          });
                        }}
                      />
                    </div>
                    <div className="field full">
                      <label>
                        预设回答内容 <span style={{ color: "#f87171" }}>*</span>
                        （必填，支持 Markdown，命中或按热键后直接推到浮窗）
                      </label>
                      <textarea
                        ref={qaAnswerInputRef}
                        rows={5}
                        className="textarea-control"
                        placeholder="输入你准备好的标准回答..."
                        value={editingQaRule.answer}
                        onChange={(e) =>
                          setEditingQaRule({ ...editingQaRule, answer: e.target.value })
                        }
                      />
                    </div>
                  </div>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      flexWrap: "wrap",
                      gap: 10,
                    }}
                  >
                    <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={editingQaRule.enabled}
                          onChange={(e) =>
                            setEditingQaRule({ ...editingQaRule, enabled: e.target.checked })
                          }
                        />
                        启用语音自动命中
                      </label>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={editingQaRule.show_quick_button}
                          onChange={(e) =>
                            setEditingQaRule({
                              ...editingQaRule,
                              show_quick_button: e.target.checked,
                            })
                          }
                        />
                        在浮窗/主界面显示快捷按钮
                      </label>
                    </div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => {
                          setEditingQaRule(null);
                          setQaStatusMsg(null);
                        }}
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={qaSaving}
                        onClick={() => {
                          void persistEditingQaRule();
                        }}
                      >
                        <Check size={13} /> {qaSaving ? "保存中..." : "保存规则并立即生效"}
                      </button>
                    </div>
                  </div>
                </div>
              )}

              <div className="field-grid">
                <div className="field full">
                  <label className="checkbox-row" style={{ marginTop: 2 }}>
                    <input
                      type="checkbox"
                      checked={qaDraft.auto_match_enabled}
                      disabled={qaSaving}
                      onChange={async (e) => {
                        const next = { ...qaDraft, auto_match_enabled: e.target.checked };
                        setQaDraft(next);
                        await saveQuickQaPatch(next);
                      }}
                    />
                    启用语音自动命中固定问答（命中后立即返回你的标准预设稿，不让模型自由发挥）
                  </label>
                </div>

                <div
                  className={
                    (qaDraft.match_mode || "semantic_router") !== "semantic_inline"
                      ? "field"
                      : "field full"
                  }
                >
                  <label>自动触发判断方案</label>
                  <select
                    className="select-control"
                    disabled={qaSaving}
                    value={qaDraft.match_mode || "semantic_router"}
                    onChange={async (e) => {
                      const next = { ...qaDraft, match_mode: e.target.value };
                      setQaDraft(next);
                      await saveQuickQaPatch(next);
                    }}
                  >
                    <option value="semantic_router">
                      独立 0 温度语义路由器（推荐 · ASR 转写 + 隔离分类器严格判别，未命中才问主模型，防乱命中）
                    </option>
                    <option value="semantic_inline">
                      大模型原声语义直判（单次请求内联判别；规则较多或轻量模型下易误触）
                    </option>
                    <option value="keyword_asr">
                      纯关键词拦截：前置轻量 ASR + 本地关键词规则（命中时完全不请求模型）
                    </option>
                  </select>
                  <span className="field-hint">
                    {(qaDraft.match_mode || "semantic_router") === "semantic_router"
                      ? "先用轻量 ASR 精准转写提问原话（自动带入规则热词纠偏），再由独立 0 温度非思考分类器（不混入简历/系统提示词，置信度 ≥ 0.72 才命中）判断；命中即秒出本地预设稿，未命中则由主模型纯净作答"
                      : qaDraft.match_mode === "semantic_inline"
                        ? "主模型直接听原声判断意图；若命中输出 [命中:ID] 标记后中止流并替换为本地预设答案（预设答案本身绝不发给模型）"
                        : "先调用轻量 ASR 转写文本，再用本地关键词规则匹配，命中直接拦截"}
                  </span>
                </div>

                {(qaDraft.match_mode || "semantic_router") !== "semantic_inline" && (
                  <div className="field">
                    <label>前置轻量转写来源（Qwen/Gemini 模式）</label>
                    <select
                      className="select-control"
                      disabled={qaSaving}
                      value={qaDraft.asr_precheck_mode}
                      onChange={async (e) => {
                        const next = { ...qaDraft, asr_precheck_mode: e.target.value };
                        setQaDraft(next);
                        await saveQuickQaPatch(next);
                      }}
                    >
                      <option value="auto">自动选择（Qwen 优先 qwen3-asr-flash → DeepSeek ASR → 自定义）</option>
                      <option value="qwen_asr">通义千问 qwen3-asr-flash（复用 Qwen Key）</option>
                      <option value="deepseek">DeepSeek /v1/tools/asr（复用 DeepSeek Key）</option>
                      <option value="custom_asr">自定义 / 本地 whisper-server ASR</option>
                      <option value="off">仅在 DeepSeek / ASR 级联模式使用（直连模式回退内联判断）</option>
                    </select>
                  </div>
                )}
              </div>

              {/* Live Match Tester (keyword mode) */}
              {qaDraft.match_mode === "keyword_asr" && (
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    padding: "9px 12px",
                    borderRadius: 10,
                    background: "var(--bg-base)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                    <input
                      className="input-control"
                      style={{ flex: 1 }}
                      placeholder="输入一句模拟提问测试本地关键词是否命中，例如：请问你是哪个学校毕业的？"
                      value={qaTestQuestion}
                      onChange={(e) => setQaTestQuestion(e.target.value)}
                      onKeyDown={async (e) => {
                        if (e.key === "Enter" && qaTestQuestion.trim()) {
                          const hit = await onTestQuickQaMatch(qaTestQuestion.trim());
                          setQaTestResult({ tested: true, hit });
                        }
                      }}
                    />
                    <button
                      type="button"
                      className="btn-ghost"
                      disabled={!qaTestQuestion.trim()}
                      onClick={async () => {
                        const hit = await onTestQuickQaMatch(qaTestQuestion.trim());
                        setQaTestResult({ tested: true, hit });
                      }}
                    >
                      测试匹配
                    </button>
                  </div>
                  {qaTestResult.tested && (
                    <div
                      style={{
                        fontSize: 12,
                        color: qaTestResult.hit ? "#6ee7b7" : "var(--text-muted)",
                      }}
                    >
                      {qaTestResult.hit
                        ? `✅ 命中规则「${qaTestResult.hit.rule.title}」（触发条件：${qaTestResult.hit.matched_expression}）→ 将跳过大模型直接返回预设答案`
                        : "未命中任何已启用的本地关键词规则（将正常交给大模型回答）"}
                    </div>
                  )}
                </div>
              )}

              {/* Rules List */}
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {qaDraft.rules.length === 0 ? (
                  <div
                    style={{
                      padding: 20,
                      textAlign: "center",
                      color: "var(--text-muted)",
                      fontSize: 12.5,
                      borderRadius: 10,
                      border: "1px dashed var(--border)",
                    }}
                  >
                    暂无固定问答规则，点击右上角「新增固定问答」添加常用问题标准答案。
                  </div>
                ) : (
                  qaDraft.rules.map((rule) => (
                    <div
                      key={rule.id}
                      style={{
                        padding: "11px 13px",
                        borderRadius: 10,
                        background:
                          rule.enabled || rule.show_quick_button
                            ? "rgba(245, 158, 11, 0.08)"
                            : "var(--bg-elevated)",
                        border:
                          rule.enabled || rule.show_quick_button
                            ? "1px solid rgba(251, 191, 36, 0.4)"
                            : "1px solid var(--border)",
                        display: "flex",
                        flexDirection: "column",
                        gap: 6,
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: 8,
                          flexWrap: "wrap",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                          <span style={{ fontWeight: 600, fontSize: 13 }}>{rule.title}</span>
                          {rule.hotkey && (
                            <span
                              style={{
                                fontSize: 11,
                                padding: "1px 6px",
                                borderRadius: 5,
                                background: "rgba(251, 191, 36, 0.16)",
                                color: "#fde68a",
                                border: "1px solid rgba(251, 191, 36, 0.35)",
                              }}
                            >
                              热键 {rule.hotkey}
                            </span>
                          )}
                          {rule.max_question_chars > 0 && (
                            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                              ≤{rule.max_question_chars}字防误触
                            </span>
                          )}
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                          <button
                            type="button"
                            className={rule.enabled ? "btn-primary" : "btn-ghost"}
                            style={{ padding: "3px 9px", fontSize: 11 }}
                            disabled={qaSaving}
                            onClick={async () => {
                              const nextCfg = {
                                ...qaDraft,
                                rules: qaDraft.rules.map((r) =>
                                  r.id === rule.id ? { ...r, enabled: !r.enabled } : r
                                ),
                              };
                              await saveQuickQaPatch(nextCfg);
                            }}
                          >
                            {rule.enabled ? "自动命中: 开" : "自动命中: 关"}
                          </button>
                          <button
                            type="button"
                            className={rule.show_quick_button ? "btn-primary" : "btn-ghost"}
                            style={{ padding: "3px 9px", fontSize: 11 }}
                            disabled={qaSaving}
                            onClick={async () => {
                              const nextCfg = {
                                ...qaDraft,
                                rules: qaDraft.rules.map((r) =>
                                  r.id === rule.id
                                    ? { ...r, show_quick_button: !r.show_quick_button }
                                    : r
                                ),
                              };
                              await saveQuickQaPatch(nextCfg);
                            }}
                          >
                            {rule.show_quick_button ? "快捷按钮: 开" : "快捷按钮: 关"}
                          </button>
                          <button
                            type="button"
                            className="icon-chip"
                            onClick={() => onTriggerQuickQa(rule.id)}
                            title="立即将此预设回答推送到浮窗预览"
                          >
                            <Zap size={11} /> 试推浮窗
                          </button>
                          <button
                            type="button"
                            className="icon-chip"
                            onClick={() => {
                              setQaStatusMsg(null);
                              setEditingQaRule(rule);
                              setEditingQaKeywordsText(rule.keywords.join(", "));
                              focusQaEditor();
                            }}
                          >
                            <Pencil size={11} /> 编辑
                          </button>
                          <button
                            type="button"
                            className="icon-chip"
                            disabled={qaSaving}
                            onClick={async () => {
                              const nextCfg = {
                                ...qaDraft,
                                rules: qaDraft.rules.filter((r) => r.id !== rule.id),
                              };
                              await saveQuickQaPatch(nextCfg, `已删除固定问答「${rule.title}」`);
                            }}
                            title="删除规则"
                          >
                            <Trash2 size={11} />
                          </button>
                        </div>
                      </div>
                      {rule.trigger_description && (
                        <div style={{ fontSize: 11.5, color: "#a5f3fc" }}>
                          语义场景：{rule.trigger_description}
                        </div>
                      )}
                      {rule.keywords.length > 0 && (
                        <div style={{ fontSize: 11.5, color: "#7dd3fc" }}>
                          参考词：{rule.keywords.join(" / ")}
                        </div>
                      )}
                      <div
                        style={{
                          fontSize: 12,
                          color: "var(--text-secondary)",
                          whiteSpace: "pre-wrap",
                          maxHeight: 68,
                          overflow: "hidden",
                        }}
                      >
                        {rule.answer}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </>
          )}

          {tab === "skills" && (
            <>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  gap: 10,
                }}
              >
                <div style={{ fontSize: 12 }}>
                  <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    <Sparkles size={14} color="#818cf8" />
                    标准 SKILL.md 技能系统（可多选组合注入系统提示词，即时生效）
                  </div>
                  <div style={{ color: "var(--text-muted)", marginTop: 3, wordBreak: "break-all" }}>
                    本地目录：{skillsDir || "数据目录/skills"}（支持直接放入外部 &lt;id&gt;/SKILL.md 文件夹）
                  </div>
                </div>
                <button
                  className="btn-primary"
                  onClick={() => {
                    setEditingSkill({
                      id: "",
                      name: "",
                      description: "",
                      instructions: "",
                    });
                    setSkillEnableNow(true);
                  }}
                >
                  <Plus size={13} /> 新建 Skill
                </button>
              </div>

              {editingSkill && (
                <div
                  style={{
                    padding: 14,
                    borderRadius: 10,
                    background: "rgba(99, 102, 241, 0.08)",
                    border: "1px solid rgba(129, 140, 248, 0.4)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 10,
                  }}
                >
                  <div style={{ fontSize: 13, fontWeight: 600 }}>编辑 / 新建 SKILL.md</div>
                  <div className="field-grid">
                    <div className="field">
                      <label>Skill ID（英文/数字/连字符）</label>
                      <input
                        className="input-control"
                        placeholder="例如：english-coach"
                        value={editingSkill.id}
                        onChange={(e) =>
                          setEditingSkill({ ...editingSkill, id: e.target.value })
                        }
                      />
                    </div>
                    <div className="field">
                      <label>显示名称</label>
                      <input
                        className="input-control"
                        placeholder="例如：英语口语纠错教练"
                        value={editingSkill.name}
                        onChange={(e) =>
                          setEditingSkill({ ...editingSkill, name: e.target.value })
                        }
                      />
                    </div>
                    <div className="field full">
                      <label>一句话简介</label>
                      <input
                        className="input-control"
                        placeholder="简述该技能的用途"
                        value={editingSkill.description}
                        onChange={(e) =>
                          setEditingSkill({ ...editingSkill, description: e.target.value })
                        }
                      />
                    </div>
                    <div className="field full">
                      <label>Skill 指令正文（Markdown，激活后自动注入模型 System Prompt）</label>
                      <textarea
                        rows={5}
                        className="textarea-control"
                        placeholder="编写该技能的角色规则、步骤和输出格式..."
                        value={editingSkill.instructions}
                        onChange={(e) =>
                          setEditingSkill({ ...editingSkill, instructions: e.target.value })
                        }
                      />
                    </div>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={skillEnableNow}
                        onChange={(e) => setSkillEnableNow(e.target.checked)}
                      />
                      保存后立即启用此 Skill
                    </label>
                    <div style={{ display: "flex", gap: 8 }}>
                      <button className="btn-ghost" onClick={() => setEditingSkill(null)}>
                        取消
                      </button>
                      <button
                        className="btn-primary"
                        disabled={!editingSkill.id.trim() || !editingSkill.instructions.trim()}
                        onClick={async () => {
                          await onSaveSkill(editingSkill, skillEnableNow);
                          setEditingSkill(null);
                        }}
                      >
                        <Check size={13} /> 保存 SKILL.md
                      </button>
                    </div>
                  </div>
                </div>
              )}

              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {skills.map((sk) => (
                  <div
                    key={sk.id}
                    style={{
                      padding: "11px 13px",
                      borderRadius: 10,
                      background: sk.enabled ? "rgba(99, 102, 241, 0.1)" : "var(--bg-elevated)",
                      border: sk.enabled
                        ? "1px solid rgba(129, 140, 248, 0.5)"
                        : "1px solid var(--border)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 6,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <span style={{ fontWeight: 600, fontSize: 13 }}>{sk.name}</span>
                        <span style={{ fontSize: 11, color: "var(--text-muted)" }}>({sk.id})</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <button
                          className={sk.enabled ? "btn-primary" : "btn-ghost"}
                          style={{ padding: "4px 10px", fontSize: 11.5 }}
                          onClick={() => onToggleSkill(sk.id, !sk.enabled)}
                        >
                          {sk.enabled ? "已启用" : "启用"}
                        </button>
                        <button
                          className="icon-chip"
                          onClick={() => {
                            setEditingSkill({
                              id: sk.id,
                              name: sk.name,
                              description: sk.description,
                              instructions: sk.instructions,
                            });
                            setSkillEnableNow(sk.enabled);
                          }}
                          title="编辑 SKILL.md"
                        >
                          <Pencil size={11} /> 编辑
                        </button>
                        <button
                          className="icon-chip"
                          onClick={() => onDeleteSkill(sk.id)}
                          title="删除 Skill"
                        >
                          <Trash2 size={11} />
                        </button>
                      </div>
                    </div>
                    {sk.description && (
                      <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                        {sk.description}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}

          {tab === "vad" && (
            <div className="field-grid">
              <div className="field">
                <label>VAD 检测内核</label>
                <select
                  className="select-control"
                  value={draft.vad_engine}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      vad_engine: e.target.value as AppConfig["vad_engine"],
                    })
                  }
                >
                  <option value="neural_earshot">Earshot 纯 Rust 神经网络 VAD（推荐）</option>
                  <option value="adaptive_energy">自适应能量 + 过零率 VAD（超低功耗）</option>
                </select>
              </div>
              <div className="field">
                <label>语音置信度阈值 ({draft.vad_threshold.toFixed(2)})</label>
                <input
                  type="range"
                  min={0.15}
                  max={0.9}
                  step={0.05}
                  value={draft.vad_threshold}
                  onChange={(e) =>
                    setDraft({ ...draft, vad_threshold: parseFloat(e.target.value) })
                  }
                />
              </div>
              <div className="field">
                <label>静音几秒后自动回复（秒）</label>
                <input
                  type="number"
                  className="input-control"
                  min={0.5}
                  max={30}
                  step={0.5}
                  value={Number((draft.vad_silence_timeout_ms / 1000).toFixed(1))}
                  onChange={(e) => {
                    const sec = parseFloat(e.target.value);
                    const clampedMs = Number.isNaN(sec)
                      ? 3000
                      : Math.round(Math.max(0.5, Math.min(30, sec)) * 1000);
                    setDraft({
                      ...draft,
                      vad_silence_timeout_ms: clampedMs,
                    });
                  }}
                />
                <span className="field-hint">说完话连续静音超过该秒数（支持 0.5 ~ 30 秒，默认 3 秒）即自动结束录音并回复</span>
              </div>
              <div className="field">
                <label>Pre-roll 前置缓存（ms）</label>
                <input
                  type="number"
                  className="input-control"
                  min={100}
                  max={1000}
                  step={50}
                  value={draft.vad_pre_roll_ms}
                  onChange={(e) =>
                    setDraft({ ...draft, vad_pre_roll_ms: Number(e.target.value) || 400 })
                  }
                />
                <span className="field-hint">避免语音激活瞬间吞掉开头第一个字</span>
              </div>
              <div className="field">
                <label>最短有效人声时长（ms）</label>
                <input
                  type="number"
                  className="input-control"
                  min={100}
                  max={1500}
                  step={50}
                  value={draft.vad_min_speech_ms}
                  onChange={(e) =>
                    setDraft({ ...draft, vad_min_speech_ms: Number(e.target.value) || 250 })
                  }
                />
                <span className="field-hint">短于该时长的瞬态敲击/咳嗽将被自动丢弃</span>
              </div>
              <div className="field">
                <label>全局录音热键</label>
                <input
                  className="input-control"
                  value={draft.hotkey_toggle_record}
                  onChange={(e) =>
                    setDraft({ ...draft, hotkey_toggle_record: e.target.value })
                  }
                />
              </div>
              <div className="field full">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={draft.prefer_opus_encoding}
                    onChange={(e) =>
                      setDraft({ ...draft, prefer_opus_encoding: e.target.checked })
                    }
                  />
                  上传大模型前优先使用 FFmpeg Ogg/Opus 24kbps 压缩（体积缩小 ~10x，无 FFmpeg 自动回退 WAV）
                </label>
              </div>
            </div>
          )}

          {tab === "secrets" && (
            <>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  fontSize: 12.5,
                  color: "var(--accent-emerald)",
                  background: "rgba(52, 211, 153, 0.08)",
                  padding: "10px 12px",
                  borderRadius: 9,
                  border: "1px solid rgba(52, 211, 153, 0.25)",
                }}
              >
                <ShieldCheck size={16} />
                所有 API Key 均通过操作系统原生安全凭据库加密存储，绝不以明文写入 SQLite 或 config.json。
              </div>

              {secrets.map((sec) => {
                const meta = SECRET_LABELS[sec.slot] || { title: sec.slot, hint: "" };
                return (
                  <div
                    key={sec.slot}
                    style={{
                      padding: 12,
                      borderRadius: 10,
                      background: "var(--bg-elevated)",
                      border: "1px solid var(--border)",
                      display: "flex",
                      flexDirection: "column",
                      gap: 7,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontSize: 13, fontWeight: 600 }}>{meta.title}</span>
                      <span
                        style={{
                          fontSize: 11.5,
                          color: sec.is_set ? "var(--accent-emerald)" : "var(--text-muted)",
                        }}
                      >
                        {sec.is_set
                          ? `已配置 (${sec.masked_preview} · ${sec.source})`
                          : "未配置"}
                      </span>
                    </div>
                    <div className="field-hint">{meta.hint}</div>
                    <div style={{ display: "flex", gap: 8 }}>
                      <input
                        type="password"
                        className="input-control"
                        style={{ flex: 1 }}
                        placeholder="输入新 API Key 覆盖写入凭据库..."
                        value={secretInputs[sec.slot] || ""}
                        onChange={(e) =>
                          setSecretInputs({ ...secretInputs, [sec.slot]: e.target.value })
                        }
                      />
                      <button
                        className="btn-primary"
                        disabled={!secretInputs[sec.slot]?.trim()}
                        onClick={async () => {
                          await onSetSecret(sec.slot, secretInputs[sec.slot]);
                          setSecretInputs({ ...secretInputs, [sec.slot]: "" });
                        }}
                      >
                        <KeyRound size={13} /> 保存
                      </button>
                      {sec.is_set && sec.source === "keyring" && (
                        <button
                          className="btn-danger"
                          onClick={() => onDeleteSecret(sec.slot)}
                          title="从系统凭据库删除"
                        >
                          <Trash2 size={13} />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </>
          )}

          {tab === "tts" && (
            <div className="field-grid">
              <div className="field full">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={draft.tts_enabled}
                    onChange={(e) => setDraft({ ...draft, tts_enabled: e.target.checked })}
                  />
                  启用大模型回复流式 TTS 自动朗读（按标点断句，首句即刻发声）
                </label>
              </div>
              <div className="field">
                <label>TTS 语音合成引擎</label>
                <select
                  className="select-control"
                  value={draft.tts_mode}
                  onChange={(e) =>
                    setDraft({ ...draft, tts_mode: e.target.value as AppConfig["tts_mode"] })
                  }
                >
                  <option value="qwen_dash_scope">Qwen 云端语音合成（qwen-audio-3.1-tts-flash）</option>
                  <option value="system_native">系统原生离线 TTS（Windows WinRT / macOS）</option>
                </select>
              </div>
              <div className="field">
                <label>Qwen TTS 模型</label>
                <input
                  className="input-control"
                  value={draft.qwen_tts_model}
                  onChange={(e) => setDraft({ ...draft, qwen_tts_model: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Qwen TTS 音色（voice）</label>
                <input
                  className="input-control"
                  list="qwen-tts-voices"
                  value={draft.qwen_tts_voice}
                  onChange={(e) => setDraft({ ...draft, qwen_tts_voice: e.target.value })}
                />
                <datalist id="qwen-tts-voices">
                  <option value="longanhuan_v3.1" />
                  <option value="longxiaochun_v3.1" />
                </datalist>
              </div>
              <div className="field">
                <label>Qwen TTS API Base URL</label>
                <input
                  className="input-control"
                  value={draft.qwen_tts_base_url}
                  onChange={(e) => setDraft({ ...draft, qwen_tts_base_url: e.target.value })}
                />
              </div>
              <div className="field">
                <label>朗读语速 ({draft.tts_rate.toFixed(2)}x)</label>
                <input
                  type="range"
                  min={0.6}
                  max={1.8}
                  step={0.1}
                  value={draft.tts_rate}
                  onChange={(e) =>
                    setDraft({ ...draft, tts_rate: parseFloat(e.target.value) })
                  }
                />
              </div>
              <div className="field">
                <label>防自激回声门控冷却时间（ms）</label>
                <input
                  type="number"
                  className="input-control"
                  min={0}
                  max={1500}
                  step={50}
                  value={draft.tts_echo_cooldown_ms}
                  onChange={(e) =>
                    setDraft({
                      ...draft,
                      tts_echo_cooldown_ms: Number(e.target.value) || 350,
                    })
                  }
                />
                <span className="field-hint">TTS 朗读期间自动锁定 VAD，结束冷却后再恢复监听</span>
              </div>
              <div className="field full">
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={draft.continuous_vad_after_reply}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        continuous_vad_after_reply: e.target.checked,
                      })
                    }
                  />
                  VAD 模式下说完一句后持续保持自动监听（免手动多轮语音对话）
                </label>
              </div>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <span
            style={{
              fontSize: 11.5,
              color: editingQaRule ? "#fcd34d" : "var(--text-muted)",
            }}
          >
            {editingQaRule
              ? "检测到正在编辑固定问答：点击「保存规则并立即生效」或右侧「保存设置」均可直接保存"
              : "配置保存在本地数据目录 · 密钥独立存于 OS 凭据管理器"}
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn-ghost" onClick={onClose}>
              取消
            </button>
            <button className="btn-primary" onClick={handleSave} disabled={saving || qaSaving}>
              <Check size={14} /> {saving || qaSaving ? "保存中..." : "保存设置"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
