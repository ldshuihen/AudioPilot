# AudioPilot

借鉴 **Audacity** 工业级实时录音架构（硬件抽象、无锁 SPSC RingBuffer、32-bit float 内部管线、SQLite WAL 不可变块存储），融合 **纯 Rust 神经网络 VAD 自动切句**、**多路线大模型流式回复**、**桌面透明防录屏浮窗 HUD**、**Audacity `.aup4`/`.aup3` 与多格式音频导入播放** 以及 **个人简历画像 + Skills 技能工作台** 的轻量桌面端语音副驾驶。

技术栈：**Rust + Tauri v2 + React 18 + TypeScript + SQLite (WAL) + CPAL + Earshot VAD**。

> 初始核心架构设计参考：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)

---

## 核心特性

### 1. 实时音频采集与 VAD 自动切句 (`src-tauri/src/audio/`)
- **CPAL 跨平台抽象 + Windows WASAPI Loopback 系统内录**：无需虚拟声卡即可直接采集麦克风或扬声器系统音频，并针对 Windows 静音挂起自动补齐静音帧，避免 Loopback 录音在静音后卡住。
- **硬实时回调铁律 + 无锁 SPSC RingBuffer (`ring_buffer.rs`)**：实时回调线程零 `malloc`、零锁、零磁盘 I/O，内置 `overrun_count` 丢帧遥测。
- **高质量重采样 (`resampler.rs`)**：纯 Rust `rubato` FFT 重采样器将任意硬件采样率（44.1 / 48 / 96 kHz）无损转为 16 kHz Mono 供 VAD 与 AI 使用。
- **Earshot 神经网络 VAD (`vad.rs`) + 手动立即切句**：纯 Rust `minGRU` 神经网络（零 ONNX DLL 依赖），内置 400ms Pre-roll 防吞字、最短人声过滤（抗敲键盘误触发）与可调静音超时；同时支持按钮或全局快捷键 `Alt+Shift+S` **立即切句并发送给大模型**，适合对方语速快、停顿短的场景。
- **原子电平表 (`meter.rs`)**：30Hz 无锁 Peak/RMS/dB 与削波指示。

### 2. SQLite WAL 块存储、音频导入与内置播放器 (`storage/`, `aup.rs`, `playback.rs`)
- **复刻 Audacity 块存储范式**：录音流按 ~1 MB（`262,144` f32 samples）不可变 `SampleBlock` 事务写入单文件 SQLite（`WAL` + `8KB page`），边录边算波形摘要（`summary.rs`），历史长录音 60fps Canvas 秒开；异常退出重启自动无损恢复。
- **多格式音频导入**：
  - **纯 Rust 直读 Audacity 4 (`.aup4`) 与 Audacity 3 (`.aup3`) SQLite 工程文件**（只读解析，不破坏原工程）。
  - 原生导入 WAV，安装 FFmpeg 后自动支持 MP3 / M4A / FLAC / OGG / OPUS / AAC / WMA / WEBM / MP4。
- **内置波形播放器 + 一键「边播边录答」**：
  - 支持播放 / 暂停 / 点击波形跳转、实时音量（`0%–150%`）、**WSOLA 变速不变调**（`0.75x / 1.0x / 1.25x / 1.5x / 2.0x`）。
  - 一键开启 **「边播边录答」**：播放导入音频/面试录音的同时自动开启系统内录与连续 VAD 自动出答案（自动静音 TTS、抑制误打断、播完自动尾音收尾）。
- **原生「另存为」导出与空间回收**：支持系统原生保存对话框导出 16-bit PCM / 32-bit float WAV；删除音频时自动执行 SQLite `wal_checkpoint(TRUNCATE)` + `VACUUM` 立即释放磁盘空间。

### 3. 多路线大模型流式回复 (`src-tauri/src/ai/`)
- **Qwen 通义千问（推荐，支持一键切换双协议模型）**：
  - **HTTP 多模态直连**：`qwen3.8-omni-flash`、`qwen3.5-omni-plus` 等（`/chat/completions` 单次直连理解语音并 SSE 流式输出）。
  - **Realtime WebSocket 实时语音**：`qwen-audio-3.1-realtime-plus`、`qwen3.8-omni-flash-realtime`、`qwen-audio-3.1-realtime-flash`（自动走 DashScope `/api-ws/v1/realtime` 发送 16kHz PCM16 音频并实时接收字幕与流式回复，主顶栏与设置页均可一键切换）。
- **DeepSeek 端到端预设**：支持 DeepSeek ASR + `DeepSeek-V4.1-Flash` / `V4-Pro` 流式回复与可调 `reasoning_effort`。
- **原生多模态音频直连**：支持 Google Gemini（如 `gemini-2.5-flash`）/ OpenAI GPT-4o Audio。
- **ASR + LLM 级联 & 一键全离线**：兼容 OpenAI Whisper / Groq / 本地 `whisper-server` + OpenAI / DeepSeek / 本地 **Ollama**，内置本地 Ollama 与 FFmpeg 健康探测。
- **流式 TTS 与 Barge-in 打断 (`tts.rs`)**：支持 **Qwen DashScope 语音合成**、系统原生离线 TTS 与 OpenAI Speech；内置 EchoGate 回声门控防自激，重新说话或录音时毫秒级中止流并停止播报。

### 4. 桌面透明浮窗 HUD (`src/components/OverlayHud.tsx`)
- **顶置轻量透明浮窗**：实时同步流式字幕与模型回答，独立小巧字号高信息密度展示。
- **顶部固定提问展示（可开关）**：支持在浮窗顶部固定显示识别到的提问者原话（命中固定问答时自动置顶显示，长答案滚动时提问栏保持固定，并支持一键改用大模型重答）。
- **无边框 8 方向自由拖拽拉伸与顺滑缩放**：支持鼠标拖拽浮窗四边与四角自由调整宽高（自动持久化窗口尺寸），同时支持右上角锚定缩放（`-` / `100%` / `+` 与 `Ctrl + 滚轮`）与一键 **最大化 / 还原**（或双击顶栏切换）。
- **防录屏保护与鼠标穿透**：支持开启 Windows 窗口内容保护（共享屏幕/录屏时隐藏浮窗），支持通过按钮或全局快捷键 `Ctrl+Shift+P` 切换鼠标穿透。

### 5. 固定问答直出、简历画像与 Skills 提示词工作台 (`quick_qa.rs`, `resume.rs`, `skills.rs`)
- **固定问答直出（独立 0 温度语义路由器 + 0ms 热键秒出）**：
  - 本地独立保存于 `quick_qa.json`（绝不打包上传，预设答案正文绝不发送给大模型）。
  - 支持 **独立 0 温度语义路由器**（`qwen3-asr-flash` 转写 + 本地专有名词/谐音模糊匹配 + 隔离 `qwen-plus` 非思考语义意图理解分类 + 实时流二次拦截兜底）：命中即秒出本地预设标准稿，未命中则纯净转发主模型正常回答；同时支持内联语义直判、纯关键词拦截以及 `Alt+1`～`Alt+9` 全局热键 / 快捷按钮 0ms 秒出。
- **个人简历上传解析**：支持 **PDF**（纯 Rust）、**Word**（`.docx` 纯 Rust 解析 + `.doc` Windows Word COM 兜底）、**TXT / Markdown**。
- **专属简历画像与简历优化**：一键提取结构化「专属简历画像」并自动拼装进 System Prompt；内置 **DeepSeek 深度完善简历**（Markdown 预览/编辑/复制/导出 `.md`/一键同步回画像）。
- **Skills 技能系统与完整提示词预览**：标准 `<data_dir>/skills/<id>/SKILL.md` 目录管理，内置多套预设系统提示词与默认 Skills（含 `english-reply` 全英文面试回答技能，配合中英自动语种识别），支持在设置页折叠展开 **「预览完整生效提示词」**（含字数与 Token 估算），并支持 **「仅留当前 / 保留历史」** 两种上下文策略。

---

## 全局快捷键

| 默认快捷键 | 功能 | 说明 |
| --- | --- | --- |
| `Alt + Shift + R` | 开始 / 停止录音 | 任意窗口前台下全局生效 |
| `Alt + Shift + S` | 手动立即切句回答 | 录音/边播边录答中立即截断当前句并送入大模型 |
| `Ctrl + Shift + P` | 切换浮窗鼠标穿透 | 开关桌面浮窗的点击穿透状态 |
| `Alt + 1` ~ `Alt + 9` | 固定问答 0ms 秒出 | 按规则绑定的热键直接将本地预设回答推至浮窗（热键可自定义） |

---

## API 密钥与本地数据存储

### 密钥安全（绝不明文落盘）
所有 API Key 均通过操作系统凭据库加密存储（Windows 凭据管理器 / macOS Keychain / Linux Secret Service，服务名 `com.audiopilot.desktop`），**不会写入 `config.json`、`audiopilot.db` 或打包产物中**。

也支持通过环境变量作为兜底（应用内凭据库优先）：

| 用途 | 支持的环境变量 |
| --- | --- |
| Qwen（通义千问） | `DASHSCOPE_API_KEY`、`QWEN_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| Native Audio（Gemini / OpenAI） | `GEMINI_API_KEY`、`OPENAI_API_KEY` |
| 自定义 ASR | `OPENAI_API_KEY`、`GROQ_API_KEY` |
| 自定义 LLM | `OPENAI_API_KEY`、`DEEPSEEK_API_KEY` |
| 云端 TTS | `DASHSCOPE_API_KEY`、`OPENAI_API_KEY` |

### 本地数据目录
- Windows 默认路径：`%LOCALAPPDATA%\audiopilot\AudioPilot\data\`
  - `config.json`：应用配置（不含密钥）
  - `audiopilot.db`：SQLite 会话消息与音频块数据库
  - `skills/`：自定义与内置 `SKILL.md` 目录
  - `resume_profile.json`：解析后的简历原文、专属画像与优化结果
  - `quick_qa.json`：本地固定问答规则与预设答案（仅存于本机数据目录）

---

## 项目目录结构

```text
AudioPilot/
├── docs/ARCHITECTURE.md          # 初始系统架构设计文档
├── src/                          # React + TypeScript 前端界面
│   ├── App.tsx                   # 主界面（录音控制、波形/播放器、流式对话）
│   ├── api/tauri.ts              # Tauri IPC 调用封装
│   ├── components/
│   │   ├── ChatStreamView.tsx    # Markdown 流式对话渲染
│   │   ├── LevelMeter.tsx        # 30Hz 实时电平表
│   │   ├── OverlayHud.tsx        # 桌面透明浮窗 HUD
│   │   ├── SessionSidebar.tsx    # 会话列表与音频管理侧边栏
│   │   ├── SettingsModal.tsx     # 模型、提示词、简历、Skills、VAD、浮窗设置
│   │   └── WaveformCanvas.tsx    # 60fps 波形与可点击播放进度条
│   └── types/audio.ts            # 前后端类型定义
├── src-tauri/                    # Rust + Tauri v2 后端
│   ├── src/
│   │   ├── audio/                # engine / playback / aup / vad / resampler / ring_buffer / encoder / meter / summary / device
│   │   ├── ai/                   # pipeline / qwen / deepseek / native_audio / asr_cascade / quick_qa / resume / skills / tts / secrets
│   │   ├── storage/              # db / repo / block_store
│   │   ├── commands.rs           # Tauri IPC 命令集合
│   │   ├── config.rs             # 配置结构与预设
│   │   ├── lib.rs                # Tauri 启动、浮窗初始化与全局热键
│   │   └── state.rs              # 全局状态与后台事件桥接
│   └── tests/e2e_pipeline.rs     # 端到端集成测试
└── start-audiopilot.bat          # Windows 一键开发启动脚本（自动适配 MinGW / MSVC）
```

---

## 本地开发、测试与打包

### 环境准备
- **Node.js** 18+ & **npm**
- **Rust**（`rustup` / `cargo`）
  - Windows 推荐使用默认 MSVC 工具链（Visual Studio Build Tools）或 MinGW-w64（`x86_64-pc-windows-gnu`）
  - Windows 运行需安装 Microsoft Edge WebView2 Runtime（Windows 11 默认自带）
- **可选依赖**：安装 `ffmpeg` 并加入 `PATH`，以支持导入 MP3/M4A/FLAC/OGG 等压缩音频及启用 Opus 上传压缩。

### 常用命令

```bash
# 1. 安装前端依赖
npm install

# 2. 运行 Rust 单元测试与端到端集成测试
cd src-tauri
cargo test

# 3. 运行前端单元测试与生产构建
cd ..
npm test
npm run build

# 4. 启动桌面端热重载开发模式
npm run tauri dev
# Windows 也可直接双击根目录 start-audiopilot.bat

# 5. 构建桌面端 Release 与安装包
npm run tauri build
# 若在 Windows 使用 MinGW-w64 工具链：
# npm run tauri build -- --target x86_64-pc-windows-gnu --bundles nsis
```

---

## License

本项目基于 [MIT License](./LICENSE) 开源。
