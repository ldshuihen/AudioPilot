import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { formatDuration } from "../components/WaveformCanvas";
import { LevelMeter } from "../components/LevelMeter";
import { ChatStreamView } from "../components/ChatStreamView";
import { OverlayHud } from "../components/OverlayHud";
import type { MessageRecord } from "../types/audio";

describe("AudioPilot UI Components", () => {
  it("formats recording durations cleanly", () => {
    expect(formatDuration(0)).toBe("00:00.0");
    expect(formatDuration(1540)).toBe("00:01.5");
    expect(formatDuration(65320)).toBe("01:05.3");
  });

  it("renders LevelMeter with dB readout and EchoGate badge", () => {
    render(
      <LevelMeter
        meter={{ peak: 0.5, rms: 0.25, db_peak: -6.0, db_rms: -12.0, clipping: false }}
        vad={{
          probability: 0.82,
          phase: "speaking",
          silence_elapsed_ms: 0,
          silence_timeout_ms: 1500,
        }}
        vadEnabled={true}
        echoSuppressed={true}
        overrunCount={0}
      />
    );
    expect(screen.getByText("-6.0 dB")).toBeTruthy();
    expect(screen.getByText("回声锁")).toBeTruthy();
  });

  it("renders streaming ChatStreamView messages and latency metadata", () => {
    // jsdom lacks scrollIntoView by default
    Element.prototype.scrollIntoView = vi.fn();
    const msgs: MessageRecord[] = [
      {
        id: "m1",
        session_id: "s1",
        recording_id: "rec-1234",
        role: "user",
        transcript: "测试一下自动回复",
        content: "测试一下自动回复",
        model_name: null,
        ttft_ms: null,
        total_ms: null,
        prompt_tokens: null,
        output_tokens: null,
        status: "done",
        error_message: null,
        created_at: Date.now(),
      },
      {
        id: "m2",
        session_id: "s1",
        recording_id: "rec-1234",
        role: "assistant",
        transcript: null,
        content: "收到！这是 **流式回复**。",
        model_name: "gemini:gemini-2.5-flash",
        ttft_ms: 420,
        total_ms: 1250,
        prompt_tokens: 32,
        output_tokens: 16,
        status: "done",
        error_message: null,
        created_at: Date.now(),
      },
    ];

    render(
      <ChatStreamView
        messages={msgs}
        isStreaming={false}
        onInspectWaveform={vi.fn()}
        onExportWav={vi.fn()}
        onRetryRecording={vi.fn()}
        onCancelStream={vi.fn()}
        onStopTts={vi.fn()}
      />
    );

    expect(screen.getByText("测试一下自动回复")).toBeTruthy();
    expect(screen.getByText(/gemini:gemini-2.5-flash/)).toBeTruthy();
    expect(screen.getByText(/首字 420ms/)).toBeTruthy();
  });

  it("renders OverlayHud with zoom, question toggle, opacity, screen-share hide, and click-through controls", () => {
    render(<OverlayHud />);
    expect(screen.getByText("AudioPilot")).toBeTruthy();
    expect(screen.getByLabelText("缩小浮窗")).toBeTruthy();
    expect(screen.getByLabelText("放大浮窗")).toBeTruthy();
    expect(screen.getByText("100%")).toBeTruthy();
    expect(screen.getByText("62%")).toBeTruthy();
    const qBtn = screen.getByLabelText("隐藏提问内容");
    expect(qBtn).toBeTruthy();
    fireEvent.click(qBtn);
    expect(screen.getByLabelText("显示提问内容")).toBeTruthy();
    expect(screen.getByText("共享隐藏")).toBeTruthy();
    expect(screen.getByText("穿透")).toBeTruthy();
    expect(screen.getByLabelText("向下拉伸调整浮窗高度")).toBeTruthy();
    expect(screen.getByLabelText("向右拉伸调整浮窗宽度")).toBeTruthy();
    expect(screen.getByLabelText("右下角拉伸调整浮窗宽高")).toBeTruthy();
  });
});
