# AudioPilot 完整技术栈与实现架构文档

> **核心定位**：借鉴 **Audacity** 工业级低延迟录音底座（硬件抽象、实时/非实时线程隔离、无锁环形缓冲、SQLite 不可变块存储），融合 **自动录音结束检测（VAD / 手动双触发）** 与 **大模型流式自动回复管线**，构建高可靠、低延迟、可扩展的桌面端智能录音与自动应答系统。

---

## 1. 架构目标与核心设计原则

### 1.1 借鉴 Audacity 的四大工程基石
1. **硬实时与非实时严格隔离**：音频采集回调线程绝不执行内存分配（`malloc`/`new`）、互斥锁等待、磁盘写入或网络请求，确保录音零爆音、零丢帧（Zero XRuns）。
2. **无锁跨线程传递（SPSC RingBuffer）**：通过单生产者单消费者环形缓冲区吸收系统抖动、磁盘延迟与 UI 卡顿。
3. **32-bit Float 内部音频管线 + 按需重采样**：采集与归档保留高动态范围浮点 PCM；对接 AI 模型时独立支路下采样为 16 kHz 单声道，兼顾音质与推理成本。
4. **单文件事务块存储（SQLite WAL）**：复刻 Audacity `.aup3` 的 `SampleBlock` 思想，音频流式分块落盘、边录边算波形摘要、天然支持崩溃恢复。

### 1.2 面向大模型自动回复的扩展能力
1. **双模式录音结束判定**：支持手动启停 / 按住说话（PTT），以及基于 **Silero VAD** 的自动语音起止检测（含 Pre-roll 防吞字与静音超时自动收尾）。
2. **双路线 AI 推理抽象**：统一接口同时兼容「**原生多模态音频大模型直连**」与「**ASR + 文本 LLM 级联**」（支持云端 API 与全本地离线部署）。
3. **流式应答与打断控制（Barge-in）**：SSE 逐 Token 流式渲染，支持可选 TTS 播报（带防自激回声保护）与新录音即时打断。

---

## 2. 系统总体架构

### 2.1 分层架构图

```mermaid
flowchart TD
    subgraph Layer1["1. 硬件与音频采集层 (Real-Time)"]
        Mic["麦克风 / 外置声卡"]
        SysAudio["系统声音 (WASAPI Loopback)"]
        PA["PortAudio / CPAL 抽象层"]
        Mic --> PA
        SysAudio --> PA
    end

    subgraph Layer2["2. 实时缓冲与处理层 (Audacity 核心范式)"]
        RB["无锁 SPSC RingBuffer"]
        Meter["原子电平快照 (Peak / RMS)"]
        AudioThread["后台音频线程 (AudioThread)"]
        Resampler["libsoxr 重采样 (48kHz -> 16kHz)"]
        Summary["波形摘要计算 (Min / Max / RMS)"]
        VAD["Silero VAD (ONNX Runtime)"]
        PA -->|"高优先级回调 (无锁拷贝)"| RB
        PA -.->|"原子写入"| Meter
        RB -->|"异步批量拉取"| AudioThread
        AudioThread --> Resampler
        AudioThread --> Summary
        Resampler --> VAD
    end

    subgraph Layer3["3. 存储层 (复刻 .aup3)"]
        SQLite["SQLite (WAL 模式)"]
        Blocks["SampleBlock 不可变音频块表"]
        Meta["Session / Recording / Message 元数据表"]
        AudioThread -->|"批量事务写入"| Blocks
        Summary --> Blocks
        SQLite --- Blocks
        SQLite --- Meta
    end

    subgraph Layer4["4. AI 自动回复管线 (Async Runtime)"]
        Trigger["结束触发器 (手动停止 / VAD 静音超时)"]
        Finalizer["收尾封装器 (Flush + 去尾静音 + WAV/Opus 编码)"]
        Router["AI Provider 路由器"]
        NativeLLM["路线 A: 原生多模态音频 LLM (Gemini / GPT-4o / Qwen-Omni)"]
        Cascade["路线 B: ASR (whisper.cpp / SenseVoice) + LLM (DeepSeek / Claude / Ollama)"]
        TTS["可选 TTS 播报引擎 (带防回声互斥锁)"]
        VAD -->|"静音超时事件"| Trigger
        Trigger --> Finalizer
        Blocks -->|"读取完整录音"| Finalizer
        Finalizer --> Router
        Router --> NativeLLM
        Router --> Cascade
        NativeLLM -->|"SSE Token 流"| Meta
        Cascade -->|"SSE Token 流"| Meta
        NativeLLM -.-> TTS
        Cascade -.-> TTS
    end

    subgraph Layer5["5. UI 与交互层 (Main Thread)"]
        UI["桌面界面 (波形渲染 / 电平表 / Markdown 流式回复 / 历史记录)"]
        Hotkey["全局快捷键管理器"]
        Meter -.-> UI
        Summary -.-> UI
        Meta --> UI
        Hotkey --> Trigger
    end
```

### 2.2 线程模型与隔离铁律

| 线程角色 | 优先级 | 职责范围 | 严禁操作 |
| :--- | :--- | :--- | :--- |
| **1. Real-Time Audio Callback** | 最高（OS Audio RT） | 接收驱动 PCM 帧、无锁写入 `RingBuffer`、更新原子电平峰值 | 禁止 `malloc`/`free`、禁止互斥锁、禁止文件/数据库 I/O、禁止日志打印与网络调用 |
| **2. AudioThread（DSP & I/O）** | 高 | 消费 `RingBuffer`、运行 `libsoxr`、`Silero VAD` 推理、计算波形摘要、定时提交 SQLite 事务 | 禁止阻塞在网络请求上、禁止直接操作 UI 控件 |
| **3. AI Async Runtime** | 普通 | 音频切片与 Opus/WAV 编码、调用 ASR/LLM HTTP/SSE 接口、管理上下文、调度 TTS 播放 | 禁止阻塞 AudioThread；必须支持 `CancellationToken` 秒级取消 |
| **4. UI Main Thread** | 普通（响应优先） | 60fps 绘制电平与波形、接收流式文本增量更新、响应快捷键与按钮 | 禁止执行同步音频编码、数据库大查询或阻塞网络 I/O |

---

## 3. 技术栈选型方案对比

根据团队背景与产品定位，提供三套完整落地方案，均严格保留上述同一套底层架构：

| 模块层次 | 方案 A：Rust + Tauri v2（**主推：性能与工程效率平衡**） | 方案 B：C++20 + Qt6（**原教旨 Audacity 4 路线**） | 方案 C：Python + PySide6（**最快 MVP 原型**） |
| :--- | :--- | :--- | :--- |
| **音频采集层** | `portaudio-rs` 或 `cpal` + `wasapi`（Windows 内录） | **PortAudio**（C 库，与 Audacity 完全一致） | `sounddevice`（底层直接封装 PortAudio） |
| **无锁环形缓冲** | `ringbuf`（SPSC Lock-Free） | 自研原子 SPSC 或 `readerwriterqueue` | `numpy` 预分配环形数组 / C 扩展缓冲 |
| **重采样引擎** | `rubato` 或 `libsoxr` FFI | **libsoxr**（SoX Resampler） | `soxr`（libsoxr Python 绑定） |
| **本地 VAD** | `ort`（ONNX Runtime）+ **Silero VAD v5** | `onnxruntime` C++ API + **Silero VAD v5** | `onnxruntime` + `silero-vad` |
| **持久化存储** | `rusqlite`（SQLite3 + WAL） | `sqlite3` / `SQLiteCpp`（WAL） | 标准库 `sqlite3`（WAL） |
| **音频编码** | `hound`（WAV）/ `audiopus`（Opus） | `libsndfile` + `libopus` | `soundfile` / `av` / `wave` |
| **本地 ASR（可选）** | `whisper-rs`（封装 `whisper.cpp`） | `whisper.cpp` C++ 静态链接 | `faster-whisper` / `funasr`（SenseVoice） |
| **网络与流式 AI** | `tokio` + `reqwest` + `eventsource-stream` | `libcurl` / `QNetworkAccessManager` + `nlohmann/json` | `httpx`（async）+ `openai` / `google-genai` SDK |
| **桌面 UI** | **Tauri v2** + React / TypeScript + Canvas 波形 | **Qt6 / QML**（与 Audacity 4 一致） | **PySide6** 或本地 WebView |
| **打包体积 / 特点** | ~15–25 MB；内存安全、零 GC 抖动、前后端体验俱佳 | ~30–60 MB；极致音频扩展（支持 VST/ASIO） | ~150+ MB；1–2 天跑通验证，注意避免 GIL 阻塞回调 |

> [!TIP]
> **选型建议**：如果你的目标是打造类似桌面 AI 语音助手、会议副驾驶或智能录音工具（AudioPilot），优先选择 **方案 A（Rust + Tauri v2）**，音频内核具备 C++ 级硬实时确定性，同时 UI 与 AI 流式渲染（Markdown、代码高亮、多会话管理）借助 Web 生态开发效率极高；若后续计划深度支持专业宿主插件（VST3/AU/ASIO），则选择 **方案 B（C++20 + Qt6）**。

---

## 4. 核心模块详细实现设计

### 4.1 音频采集层（AudioIO & Device Manager）

#### 设备抽象与采样规范
* **多后端优先级**：
  * **Windows**：默认优先 **WASAPI**（共享模式低延迟，且原生支持 **WASAPI Loopback** 采集扬声器系统音频）；备选 DirectSound / MME。
  * **macOS**：**CoreAudio**（系统内录可配合 ScreenCaptureKit 音频流或虚拟驱动）。
  * **Linux**：**PipeWire / ALSA / JACK**。
* **双输入源支持（可选进阶）**：可同时打开一路麦克风流 + 一路 WASAPI Loopback 流，分别写入各自的 `RingBuffer`，在 `AudioThread` 中对齐时间戳后按通道分开存储（通道 0 = 用户，通道 1 = 远端/系统声音）或混音后送 AI。
* **格式约定**：
  * 采集与归档内部统一为 **`f32`（32-bit float PCM，范围 `[-1.0, 1.0]`）**，硬件采样率以设备原生优先（通常 48,000 Hz），避免操作系统层做劣质重采样。
  * 硬件回调缓冲区帧数（`frames_per_buffer`）：建议 **256 或 512 frames**（48 kHz 下单次回调约 5.3 ms ~ 10.6 ms），在延迟与 CPU 占用间取得最佳平衡。

---

### 4.2 无锁环形缓冲区（Lock-Free SPSC RingBuffer）

借鉴 Audacity 的 `RingBuffer`，必须遵循 **Single-Producer Single-Consumer（单生产者单消费者）** 与 **内存缓存行对齐（避免 False Sharing）**：

* **容量规划**：
  * 计算公式：`capacity_samples = sample_rate * channels * buffer_seconds`
  * 例如：48,000 Hz × 2 ch × 4 秒 = 384,000 samples ≈ **1.5 MB**（32-bit float），取 2 的幂次 `524,288`（2 MB），可用位运算 `& (N - 1)` 替代取模 `%`。
  * 4 秒以上的缓冲裕度足以完全吸收 SQLite Checkpoint 或系统短暂磁盘卡顿。

#### 核心实现参考（C++20 范式，Rust 可直接用 `ringbuf::HeapRb<f32>`）

```cpp
#include <atomic>
#include <cstddef>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

class alignas(64) SpscAudioRingBuffer {
public:
    // capacityPow2 必须为 2 的整数次幂
    explicit SpscAudioRingBuffer(size_t capacityPow2)
        : buffer_(capacityPow2), mask_(capacityPow2 - 1) {}

    // 仅由 Real-Time Audio Callback 线程调用：绝对无锁、无内存分配
    size_t write(const float* src, size_t count) noexcept {
        const size_t w = writeIdx_.load(std::memory_order_relaxed);
        const size_t r = readIdx_.load(std::memory_order_acquire);
        const size_t available = (mask_ + 1) - (w - r);
        const size_t toWrite = std::min(count, available);

        if (toWrite < count) {
            // 记录溢出（xrun），绝不阻塞等待
            overrunCount_.fetch_add(1, std::memory_order_relaxed);
        }

        const size_t firstPart = std::min(toWrite, (mask_ + 1) - (w & mask_));
        std::memcpy(&buffer_[w & mask_], src, firstPart * sizeof(float));
        if (toWrite > firstPart) {
            std::memcpy(&buffer_[0], src + firstPart, (toWrite - firstPart) * sizeof(float));
        }

        writeIdx_.store(w + toWrite, std::memory_order_release);
        return toWrite;
    }

    // 仅由后台 AudioThread 调用
    size_t read(float* dst, size_t maxCount) noexcept {
        const size_t r = readIdx_.load(std::memory_order_relaxed);
        const size_t w = writeIdx_.load(std::memory_order_acquire);
        const size_t available = w - r;
        const size_t toRead = std::min(maxCount, available);

        const size_t firstPart = std::min(toRead, (mask_ + 1) - (r & mask_));
        std::memcpy(dst, &buffer_[r & mask_], firstPart * sizeof(float));
        if (toRead > firstPart) {
            std::memcpy(dst + firstPart, &buffer_[0], (toRead - firstPart) * sizeof(float));
        }

        readIdx_.store(r + toRead, std::memory_order_release);
        return toRead;
    }

    uint64_t overrunCount() const noexcept {
        return overrunCount_.load(std::memory_order_relaxed);
    }

private:
    std::vector<float> buffer_;
    const size_t mask_;

    // 独立缓存行隔离，防止伪共享（False Sharing）
    alignas(64) std::atomic<size_t> writeIdx_{0};
    alignas(64) std::atomic<size_t> readIdx_{0};
    alignas(64) std::atomic<uint64_t> overrunCount_{0};
};
```

#### 实时电平表（Meter）无锁设计
* 在 PortAudio 回调中顺手扫描当前块最大值 `peak` 与平方和 `rms`，通过 `atomic<float>`（或交换写入双缓冲槽）更新，UI 线程按 30~60 Hz 定时读取并做指数衰减渲染，彻底消除回调与 UI 的锁竞争。

---

### 4.3 后台音频线程与「录音完成」状态机

`AudioThread` 每隔 10~20 ms（或由轻量事件/条件变量唤醒）从 `RingBuffer` 批量拉取数据，执行四条并行数据支路：

1. **归档支路**：累积满固定大小块（如 **262,144 samples ≈ 1 MB**，48 kHz 单声道约 5.4 秒），批量打包为 `SampleBlock` 写入 SQLite；停止录音时将不足一块的尾块立刻落盘。
2. **波形摘要支路**：每 256 个采样点计算一组 `(min, max, rms)`，存入 `summary_blob` 并通过 IPC 推送给 UI 实时追加绘制，确保 2 小时录音的波形缩放也能保持 60fps。
3. **AI 下采样支路**：使用 `libsoxr`（或 `rubato`）将 48 kHz 浮点流实时转换为 **16 kHz / Mono / f32**，供 VAD 逐帧检测（Silero VAD 标准帧长：512 samples = 32 ms @ 16 kHz）。
4. **预录环形窗（Pre-roll Buffer）**：在「自动监听（VAD）」模式下，始终在内存中滚动保留最近 **400 ms** 的音频。一旦 VAD 判定人声开始，先把 Pre-roll 写入当前录音段开头，避免截断第一个字的辅音。

#### 录音与自动回复状态机

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: 开启自动监测 (VAD Mode)
    IDLE --> RECORDING: 手动开始录音 / PTT 按下

    LISTENING --> RECORDING: Silero VAD 置信度 >= 0.5 持续 200ms (附加 400ms Pre-roll)
    LISTENING --> IDLE: 停止监测

    RECORDING --> TRAILING_SILENCE: VAD 检测到静音
    RECORDING --> FINALIZING: 手动停止 / 达到最大时长上限 (如 5min)

    TRAILING_SILENCE --> RECORDING: 静音未超时前重新检测到人声
    TRAILING_SILENCE --> FINALIZING: 连续静音 >= silence_timeout_ms (如 1500ms)

    FINALIZING --> IDLE: 有效语音 < min_speech_ms (判定为噪音丢弃)
    FINALIZING --> AI_PROCESSING: Flush RingBuffer + 落盘 SQLite + 编码 WAV/Opus

    AI_PROCESSING --> STREAMING_REPLY: 收到首个 LLM Token (SSE)
    AI_PROCESSING --> ERROR: 网络/模型超时或失败

    STREAMING_REPLY --> IDLE: 回复完成 (及可选 TTS 结束)
    STREAMING_REPLY --> LISTENING: 若开启连续对话模式 (且 TTS 已停止)
    STREAMING_REPLY --> RECORDING: 用户主动打断 (Barge-in, 取消当前流与 TTS)

    ERROR --> IDLE: 记录错误并允许手动重试该录音段
```

---

### 4.4 SQLite 持久化层设计（复刻 Audacity `.aup3` 块存储）

#### 数据库关键性能配置
初始化连接时必须执行以下 PRAGMA，确保 `AudioThread` 写盘与 `AI Worker` / `UI` 并发读取互不阻塞：

```sql
PRAGMA journal_mode = WAL;          -- Write-Ahead Logging，读写并发无锁冲突
PRAGMA synchronous = NORMAL;        -- WAL 模式下兼顾性能与断电安全
PRAGMA page_size = 8192;            -- 大页优化 BLOB 音频块连续写入
PRAGMA cache_size = -32000;         -- 32 MB 页缓存
PRAGMA foreign_keys = ON;
```

#### 核心表结构 Schema

```sql
-- 1. 会话表：管理多轮上下文与系统提示词
CREATE TABLE sessions (
    id            TEXT PRIMARY KEY,          -- UUIDv7 (按时间有序)
    title         TEXT NOT NULL,
    system_prompt TEXT NOT NULL DEFAULT '',
    ai_mode       TEXT NOT NULL DEFAULT 'native_audio', -- 'native_audio' | 'asr_llm'
    created_at    INTEGER NOT NULL,          -- Unix Epoch ms
    updated_at    INTEGER NOT NULL
);

-- 2. 录音元数据表：对应每一次完整录取
CREATE TABLE recordings (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    device_name   TEXT NOT NULL,
    source_type   TEXT NOT NULL,             -- 'mic' | 'loopback' | 'mixed'
    sample_rate   INTEGER NOT NULL,          -- 例如 48000
    channels      INTEGER NOT NULL,          -- 1 或 2
    sample_format TEXT NOT NULL DEFAULT 'f32le',
    total_samples INTEGER NOT NULL DEFAULT 0,
    duration_ms   INTEGER NOT NULL DEFAULT 0,
    trigger_mode  TEXT NOT NULL,             -- 'manual' | 'vad'
    status        TEXT NOT NULL,             -- 'recording' | 'completed' | 'aborted' | 'recovered'
    created_at    INTEGER NOT NULL
);

-- 3. 不可变音频块表（核心借鉴 Audacity SampleBlock）
CREATE TABLE sample_blocks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id  TEXT NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
    seq_no        INTEGER NOT NULL,          -- 块序号 0, 1, 2...
    num_samples   INTEGER NOT NULL,          -- 本块包含的帧数
    pcm_blob      BLOB NOT NULL,             -- 原始 32-bit float PCM 数据（约 1MB/块）
    summary_blob  BLOB NOT NULL,             -- 波形摘要 (每 256 frames 存 min/max/rms)
    UNIQUE(recording_id, seq_no)
);
CREATE INDEX idx_blocks_recording ON sample_blocks(recording_id, seq_no);

-- 4. 对话与大模型自动回复表
CREATE TABLE messages (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    recording_id  TEXT REFERENCES recordings(id) ON DELETE SET NULL,
    role          TEXT NOT NULL,             -- 'user' | 'assistant' | 'system'
    transcript    TEXT,                      -- 语音转写文本（ASR 模式或模型返回）
    content       TEXT NOT NULL,             -- 展示给用户的最终内容（Markdown）
    model_name    TEXT,
    ttft_ms       INTEGER,                   -- 首字延迟（Time To First Token）
    total_ms      INTEGER,                   -- 总响应耗时
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    status        TEXT NOT NULL DEFAULT 'done', -- 'streaming' | 'done' | 'cancelled' | 'error'
    error_message TEXT,
    created_at    INTEGER NOT NULL
);
CREATE INDEX idx_messages_session ON messages(session_id, created_at);
```

#### 崩溃恢复机制
应用启动时查询 `SELECT id FROM recordings WHERE status = 'recording'`：
* 若存在未关闭的录音记录，统计其在 `sample_blocks` 中的 `SUM(num_samples)`，回填 `total_samples` 与 `duration_ms`，将状态更新为 `recovered`，用户可一键回听或补发给大模型生成回复，绝不会因断电/崩溃丢失历史录音。

---

### 4.5 录音完成后的大模型自动回复管线

当状态机进入 `FINALIZING` 后，触发 `AutoReplyPipeline`：

#### 步骤 1：收尾、去尾静音与编码（Finalizer）
1. **Flush 尾数据**：等待 `AudioThread` 彻底清空 `RingBuffer`，保证最后几百毫秒尾音不截断。
2. **智能裁切**：如果是 VAD 静音超时触发的停止，按时间戳裁去末尾的无效静音（保留约 200 ms 自然收尾即可），减少无意义音频 Token 消耗。
3. **转码压缩**：
   * 从 SQLite 顺序读取该 `recording_id` 的 `sample_blocks`（或直接复用 `AudioThread` 缓存的 16 kHz 单声道内存流）；
   * 下采样至 **16 kHz / Mono**；
   * 根据目标接口编码：
     * 优先编码为 **Opus / Ogg（24–32 kbps）**：1 分钟语音仅约 **180–240 KB**（比 WAV 小 8~10 倍），极大缩短弱网上传时间；
     * 若接口仅支持 WAV（如部分原生音频 API 或本地 `whisper.cpp`），则导出 **16-bit PCM WAV**。

#### 步骤 2：统一 Provider 抽象与双推理路线

```typescript
// 核心抽象接口（以 TypeScript 表达协议契约，Rust / C++ 同构）
export interface AutoReplyRequest {
  sessionId: string;
  recordingId: string;
  audioData: Uint8Array;
  audioFormat: "wav" | "ogg_opus" | "mp3";
  sampleRate: 16000;
  systemPrompt: string;
  history: Array<{ role: "user" | "assistant"; content: string }>;
  signal: AbortSignal; // 用于 Barge-in 打断取消
}

export type ReplyStreamEvent =
  | { type: "transcript_ready"; text: string }       // ASR 转写结果（级联模式率先上屏）
  | { type: "token_delta"; delta: string }           // 大模型流式增量文本
  | { type: "usage"; promptTokens: number; outputTokens: number }
  | { type: "done"; fullText: string }
  | { type: "error"; code: string; message: string; retryable: boolean };

export interface AiReplyProvider {
  streamReply(req: AutoReplyRequest): AsyncIterable<ReplyStreamEvent>;
}
```

##### 路线 A：原生多模态音频大模型（Native Audio LLM — 推荐默认）
* **适用模型**：Gemini（原生音频输入）、GPT-4o Audio / Realtime、Qwen-Omni 等支持直接接收音频二进制的端点。
* **工作方式**：将音频 Base64（或先上传 File API 获取 URI）与历史文本对话历史合并为一个多模态请求，开启 `stream: true`（SSE）。
* **核心优势**：
  * **仅 1 次网络往返（RTT）**，省去独立 ASR 阶段，端到端首字延迟最低；
  * 模型能直接感知说话者的**语气、停顿、情感、中英混杂专有名词**；
  * 可在 System Prompt 中要求模型先输出简要转写（或直接进入回答），兼顾可读性。

##### 路线 B：ASR + 文本 LLM 级联管线（Cascade — 灵活/低成本/可全离线）
* **工作方式**：
  1. **ASR 转写**：
     * **纯本地离线**：集成 `whisper.cpp`（开启 CUDA / Metal / Vulkan 加速）或 `SenseVoice-Small`（ONNX，中文识别速度极快，通常 10 秒音频耗时 < 150 ms）；
     * **云端 API**：OpenAI Whisper / Deepgram / 阿里云 Paraformer / 字节豆包 ASR。
  2. **空内容 / 误触发拦截**：若转写文本为空、纯标点或命中忽略词列表，直接终止流程不消耗 LLM Token。
  3. **LLM 流式回复**：将 `history + transcript` 发送至任意 **OpenAI Compatible API**（DeepSeek、Claude、GPT、本地 **Ollama / vLLM**），开启 SSE 流式接收。
* **核心优势**：
  * 任何纯文本强推理模型都可接入；
  * 可实现 **100% 离线隐私模式**（`Silero VAD` + `whisper.cpp` + `Ollama`）；
  * UI 可以在 ASR 完成的瞬间先展示用户的文字转写气泡，心理等待感大幅下降。

#### 步骤 3：流式呈现、可选 TTS 与防回声自激机制
* **UI 流式渲染**：每收到 `token_delta` 节流（例如每 30 ms 批量刷新一次 DOM/Canvas）更新 Markdown 视图；回复完成后持久化写入 `messages` 表。
* **可选 TTS 语音播报（流式断句）**：
  * 后端设置断句缓冲器，每积累到句号/问号/感叹号/换行，即刻将单句发给 TTS 引擎（本地 `Kokoro` / `CosyVoice` / `Edge-TTS` / 云端 TTS）生成音频块并推入播放 `RingBuffer`，实现**边生成边朗读**。
* **防自激回声保护（关键！）**：
  * 如果软件同时开启了「VAD 自动监听」与「TTS 自动朗读」（或正在使用 WASAPI Loopback 内录），TTS 播出的声音会被麦克风再次录入，导致无限自问自答。
  * **基础解法（半双工门控）**：TTS 播放期间将 `AudioThread` 中的 VAD 状态锁定为 `SUPPRESSED`，播放结束延迟 `300 ms`（待室内混响消散）后再恢复监听；用户可通过全局快捷键手动强行打断。
  * **进阶解法（全双工 AEC）**：若需要随时语音插话打断，引入 **WebRTC Audio Processing（AEC3）**，将 TTS 播放流作为远端参考信号（Render Reference）输入 AEC 模块，实时消除麦克风中的回声后再送入 Silero VAD。

---

## 5. 端到端完整时序图

```mermaid
sequenceDiagram
    autonumber
    participant HW as 声卡 / PortAudio 回调
    participant RB as 无锁 SPSC RingBuffer
    participant AT as AudioThread (DSP & DB)
    participant DB as SQLite (WAL)
    participant AI as AI Pipeline (Async)
    participant LLM as 大模型 API (SSE)
    participant UI as 桌面 UI / TTS

    HW->>RB: 每 10ms 写入 32-bit float PCM (无锁)
    HW-->>UI: 更新原子 Peak/RMS 电平表
    AT->>RB: 批量读取 PCM 帧
    AT->>AT: libsoxr 下采样至 16kHz + 计算波形摘要
    AT->>AT: Silero VAD 判定语音开始 (合并 Pre-roll)
    AT->>DB: 分块事务写入 SampleBlock (每 ~1MB)
    AT-->>UI: 推送增量波形摘要并实时绘制

    Note over AT: 用户停止说话 / 点击结束按钮
    AT->>AT: 连续静音 >= 1.5s 或手动触发 FINALIZING
    AT->>RB: Flush 清空残余帧并写入最后一块
    AT->>DB: 更新 recording.status = completed
    AT->>AI: 触发 AutoReplyEvent(recording_id)

    AI->>DB: 读取音频块 + 加载会话历史上下文
    AI->>AI: 裁切尾部多余静音 & 编码 16kHz Opus/WAV
    AI->>LLM: 发送流式请求 (Audio 或 ASR+Text, stream=true)

    loop SSE 流式输出
        LLM-->>AI: 返回 Token Delta
        AI-->>UI: 实时推送增量文本 (及按句触发 TTS)
    end

    LLM-->>AI: [DONE] + Token Usage
    AI->>DB: 保存 assistant 消息与耗时统计
    AI-->>UI: 标记回复完成，状态机回归 IDLE / LISTENING
```

---

## 6. 关键工程细节、延迟预算与避坑指南

### 6.1 端到端首字延迟（TTFT）预算拆解
假设用户说完最后一句话，目标在 **2 秒内**看到大模型第一个字输出：

| 阶段 | 目标耗时 | 优化手段 |
| :--- | :--- | :--- |
| VAD 静音收尾判定 | 800 ~ 1200 ms（手动停止为 0 ms） | 手动模式下无等待；VAD 模式提供「快/中/慢」三档静音阈值给用户调节 |
| RingBuffer Flush + 编码 | < 30 ms | 边录边在内存中维护一份 16 kHz Mono 缓冲，结束时直接编码无需再从 SQLite 读盘重采样 |
| 音频网络上传 | 80 ~ 200 ms | 使用 **Opus 24 kbps** 替代 WAV，体积压缩 8~10 倍；复用 HTTP/2 Keep-Alive 长连接 |
| 本地 ASR（仅级联模式） | 120 ~ 350 ms | 使用 `SenseVoice-Small` 或 GPU 加速 `whisper.cpp`；超长录音按停顿分段流式转写 |
| 大模型 TTFT（首字生成） | 400 ~ 800 ms | 优先选择低延迟模型（如 Flash / Mini 系列）；精简 System Prompt 与历史上下文窗口 |
| **合计（手动停止模式）** | **~0.6 ~ 1.4 秒** | 配合「思考中」实时状态反馈，体验极度流畅 |

### 6.2 长录音保护策略
* **流式分段（Chunking）**：当单次录音超过阈值（如 > 3 分钟或 > 10 MB），不能一次性塞入单次多模态请求，应自动切回 **VAD 静音切分 + 并发分段 ASR + LLM 汇总回复** 策略。
* **内存有界**：所有原始 48 kHz 浮点数据写完 SQLite 即释放内存；16 kHz 临时内存缓冲设定上限（如 10 分钟约 19 MB），超限后自动落盘读取。

### 6.3 常见坑点与对策
1. **Windows WASAPI 采样率锁定**：WASAPI 共享模式强制使用系统控制面板设置的默认采样率（常见 48 kHz），切勿硬编码要求硬件按 16 kHz 打开流，必须先按设备原生率打开再经 `libsoxr` 重采样。
2. **WASAPI Loopback 静音时无回调**：Windows 扬声器没有任何声音播放时，WASAPI Loopback 不会触发回调（容易导致时长时钟停走或缓冲逻辑误判）。需配合系统时钟补零帧，或开启一个极低开销的静音渲染流保持驱动心跳。
3. **API Key 与隐私安全**：严禁将 API Key 明文存入 SQLite 或配置文件，必须调用操作系统原生凭据库（Windows Credential Manager / macOS Keychain / Linux Secret Service）；提供本地历史自动清理策略。
4. **网络断连与幂等重试**：因为录音已经完整持久化在 SQLite 中，若大模型调用因网络失败，只需从 `sample_blocks` 重新读取音频发起重试，**绝不需要用户重录一遍**。

---

## 7. 推荐工程目录结构（以方案 A：Rust + Tauri v2 为例）

```text
AudioPilot/
├── src-tauri/                        # Rust 后端与音频核心
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs                   # 入口、托盘与全局热键注册
│       ├── audio/                    # 【核心】借鉴 Audacity 的实时音频子系统
│       │   ├── mod.rs
│       │   ├── device.rs             # 设备枚举（Mic + WASAPI Loopback）
│       │   ├── engine.rs             # AudioIO 流控制（Start/Stop/Meter）
│       │   ├── ring_buffer.rs        # 无锁 SPSC RingBuffer 封装
│       │   ├── processor.rs          # AudioThread（重采样 + 波形摘要 + Pre-roll）
│       │   ├── vad.rs                # Silero VAD (ONNX Runtime) 状态机
│       │   └── encoder.rs            # 16kHz WAV / Opus 编码器
│       ├── storage/                  # 【存储】复刻 .aup3 的 SQLite 块存储
│       │   ├── mod.rs
│       │   ├── db.rs                 # 连接池、WAL 初始化、迁移脚本
│       │   ├── block_store.rs        # SampleBlock 批量读写与崩溃恢复
│       │   └── repo.rs               # Session / Recording / Message CRUD
│       ├── ai/                       # 【智能】录音后大模型自动回复管线
│       │   ├── mod.rs
│       │   ├── pipeline.rs           # 状态机协调、打断取消（CancellationToken）
│       │   ├── provider.rs           # AiReplyProvider 统一 trait
│       │   ├── native_audio.rs       # 原生多模态音频大模型实现（Gemini / OpenAI）
│       │   ├── asr_cascade.rs        # 本地 whisper.cpp / 云端 ASR + LLM 级联实现
│       │   └── tts.rs                # 可选流式 TTS 与防回声门控
│       └── commands.rs               # Tauri IPC 命令与事件通道
├── src/                              # 前端 UI (React + TypeScript)
│   ├── components/
│   │   ├── WaveformCanvas.tsx        # 基于 summary_blob 的 60fps 实时波形图
│   │   ├── LevelMeter.tsx            # 实时音频电平表
│   │   ├── ChatStreamView.tsx        # Markdown 流式自动回复渲染区
│   │   └── DeviceSelector.tsx        # 输入源与模式切换栏
│   ├── stores/                       # 状态管理（录音状态机、流式消息）
│   └── App.tsx
└── models/                           # 本地模型目录（运行时按需下载）
    ├── silero_vad_v5.onnx            # ~2 MB，本地语音活动检测
    └── ggml-base.bin                 # 可选：本地 whisper.cpp 离线转写模型
```

---

## 8. 分阶段实施路线图（Roadmap）

| 阶段 | 里程碑目标 | 核心交付物 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- |
| **M1** | **实时录音内核** | PortAudio/CPAL 采集 + SPSC `RingBuffer` + `libsoxr` + 原子电平表 | 连续录音 30 分钟 `overrunCount == 0`，CPU 占用 < 3%，支持切换麦克风与 WASAPI Loopback |
| **M2** | **SQLite 块存储与波形 UI** | WAL Schema + `SampleBlock` 写入 + 实时波形摘要 + 崩溃恢复 + WAV 导出 | 强制杀进程重启后可无损恢复已录音频；1 小时录音波形拖动保持 60fps |
| **M3** | **自动结束与 AI 回复闭环** | Silero VAD 状态机（含 Pre-roll）+ Opus 编码 + 双路线 `AiReplyProvider` + SSE 流式渲染 | 说完话自动触发并在 1.5s 内开始流式回复；手动停止与失败重试均正常；支持全局热键 |
| **M4** | **交互打磨与高级能力** | 流式 TTS + 防回声门控 / Barge-in 打断 + 离线模式（`whisper.cpp` + Ollama）+ 密钥安全存储 | 回复中途重新说话可在 100ms 内中止旧请求与播报；全断网环境下本地链路完整可用 |
