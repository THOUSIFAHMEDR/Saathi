import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { encodeWav16k } from "./hooks/useVoiceSession";

const mockHealth = {
  status: "ok",
  app_name: "SAATHI MVP API",
  version: "0.1.0",
  privacy_mode: "in-memory-session-only",
  models: {
    vision_model: "yolo11n.pt",
    vision_loaded: true,
    vision_error: null,
    speech_model: "faster-whisper-base",
    speech_loaded: true,
    speech_error: null,
    configured_device: "cpu",
    active_device: "cpu",
    cuda_available: false,
    cuda_device_name: null,
  },
};

const mockCapabilities = {
  demonstrable_languages: ["en", "hi", "kn"],
  eighth_schedule_count: 22,
  languages: [
    {
      code: "en",
      name: "English",
      native_name: "English",
      eighth_schedule: false,
      demonstrable: true,
      speech_recognition: {
        supported: true,
        tier: "demonstrable",
        whisper_code: "en",
        notes: "Supported",
      },
      speech_output: {
        bcp47_tags: ["en-IN", "en-US"],
        requires_device_voice: true,
        templates_available: true,
        notes: "Browser voices",
      },
      offline_available: {
        stt_offline_after_download: true,
        templates_available: true,
        tts_depends_on_device_voices: true,
      },
    },
  ],
  offline_features: ["YOLO11n object detection"],
  online_or_device_dependent_features: ["Device TTS voices"],
  privacy_guarantees: ["In-memory session only"],
  models: mockHealth.models,
};

interface AudioMockHandle {
  emitUtterance: (rmsAmplitude?: number) => void;
  speakSpy: ReturnType<typeof vi.fn>;
  cancelSpy: ReturnType<typeof vi.fn>;
  stopTrackSpy: ReturnType<typeof vi.fn>;
}

function setupEnvironmentMocks(options?: {
  voices?: Array<{ name: string; lang: string }>;
  getUserMediaImpl?: (constraints: MediaStreamConstraints) => Promise<MediaStream>;
}): AudioMockHandle {
  const speakSpy = vi.fn((utterance: SpeechSynthesisUtterance) => {
    window.setTimeout(() => {
      utterance.onstart?.(new Event("start") as SpeechSynthesisEvent);
      utterance.onend?.(new Event("end") as SpeechSynthesisEvent);
    }, 0);
  });
  const cancelSpy = vi.fn();
  const voices = (options?.voices ?? [
    { name: "English India", lang: "en-IN" },
    { name: "Hindi India", lang: "hi-IN" },
  ]) as unknown as SpeechSynthesisVoice[];

  Object.defineProperty(window, "speechSynthesis", {
    configurable: true,
    value: {
      speaking: false,
      pending: false,
      getVoices: () => voices,
      speak: speakSpy,
      cancel: cancelSpy,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    },
  });

  Object.defineProperty(window, "SpeechSynthesisUtterance", {
    configurable: true,
    value: class MockUtterance {
      text: string;
      lang = "";
      voice: SpeechSynthesisVoice | null = null;
      rate = 1;
      pitch = 1;
      onstart: ((ev: Event) => void) | null = null;
      onend: ((ev: Event) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      constructor(text: string) {
        this.text = text;
      }
    },
  });

  const stopTrackSpy = vi.fn();
  const fakeStream = {
    active: true,
    getTracks: () => [{ stop: stopTrackSpy }],
  } as unknown as MediaStream;

  const defaultGetUserMedia = vi.fn(async () => fakeStream);
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: {
      getUserMedia: options?.getUserMediaImpl ?? defaultGetUserMedia,
    },
  });

  Object.defineProperty(HTMLMediaElement.prototype, "play", {
    configurable: true,
    value: vi.fn(async () => undefined),
  });

  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage: vi.fn(),
  } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation((cb) => {
    cb(new Blob(["fake-jpg"], { type: "image/jpeg" }));
  });

  let audioProcessorCallback: ((ev: AudioProcessingEvent) => void) | null = null;

  class MockAudioContext {
    sampleRate = 16000;
    state = "running";
    destination = {};
    resume = vi.fn(async () => undefined);
    close = vi.fn(async () => undefined);
    createMediaStreamSource = () => ({ connect: vi.fn() });
    createGain = () => ({ gain: { value: 1 }, connect: vi.fn() });
    createAnalyser = () => ({
      fftSize: 256,
      frequencyBinCount: 128,
      smoothingTimeConstant: 0.78,
      connect: vi.fn(),
      disconnect: vi.fn(),
      getByteFrequencyData: (arr: Uint8Array) => {
        arr.fill(110);
      },
      getByteTimeDomainData: (arr: Uint8Array) => {
        arr.fill(140);
      },
    });
    createScriptProcessor = () => {
      const node = {
        connect: vi.fn(),
        disconnect: vi.fn(),
        set onaudioprocess(fn: ((ev: AudioProcessingEvent) => void) | null) {
          audioProcessorCallback = fn;
        },
        get onaudioprocess() {
          return audioProcessorCallback;
        },
      };
      return node;
    };
  }

  Object.defineProperty(window, "AudioContext", {
    configurable: true,
    value: MockAudioContext,
  });

  const emitUtterance = (rmsAmplitude = 0.25) => {
    if (!audioProcessorCallback) {
      throw new Error("Audio processor is not initialized");
    }
    const nowSpy = vi.spyOn(Date, "now");
    let t = Date.now() + 1000;
    const makeEvent = (amp: number) => {
      const buf = new Float32Array(2048).fill(amp);
      return {
        inputBuffer: {
          getChannelData: () => buf,
        },
      } as unknown as AudioProcessingEvent;
    };

    // 3 loud frames (speech onset + body ~384ms at 16kHz) followed by silence exceeding 900ms
    nowSpy.mockImplementation(() => t);
    audioProcessorCallback(makeEvent(rmsAmplitude));
    t += 150;
    audioProcessorCallback(makeEvent(rmsAmplitude));
    t += 200;
    audioProcessorCallback(makeEvent(rmsAmplitude));
    t += 1000;
    audioProcessorCallback(makeEvent(0));
    nowSpy.mockRestore();
  };

  return { emitUtterance, speakSpy, cancelSpy, stopTrackSpy };
}

function mockBackendFetch(
  customHandler?: (url: string, init?: RequestInit) => Response | null,
) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    if (customHandler) {
      const custom = customHandler(url, init);
      if (custom) return custom;
    }
    if (url.endsWith("/api/health")) {
      return new Response(JSON.stringify(mockHealth), { status: 200 });
    }
    if (url.endsWith("/api/capabilities")) {
      return new Response(JSON.stringify(mockCapabilities), { status: 200 });
    }
    if (url.endsWith("/api/session/start")) {
      return new Response(
        JSON.stringify({
          session_id: "default",
          status: "active",
          active_language: "en",
          has_observation_1: false,
          has_observation_2: false,
          has_comparison: false,
          observation_1: null,
          observation_2: null,
          comparison: null,
          message: "Started",
        }),
        { status: 200 },
      );
    }
    if (url.endsWith("/api/session/pause")) {
      return new Response(
        JSON.stringify({
          session_id: "default",
          status: "paused",
          active_language: "en",
          has_observation_1: true,
          has_observation_2: false,
          has_comparison: false,
          observation_1: null,
          observation_2: null,
          comparison: null,
          message: "Paused",
        }),
        { status: 200 },
      );
    }
    if (url.endsWith("/api/session/resume")) {
      return new Response(
        JSON.stringify({
          session_id: "default",
          status: "active",
          active_language: "en",
          has_observation_1: true,
          has_observation_2: false,
          has_comparison: false,
          observation_1: null,
          observation_2: null,
          comparison: null,
          message: "Resumed",
        }),
        { status: 200 },
      );
    }
    if (url.endsWith("/api/session/stop")) {
      return new Response(
        JSON.stringify({
          session_id: "default",
          status: "idle",
          active_language: "en",
          has_observation_1: false,
          has_observation_2: false,
          has_comparison: false,
          observation_1: null,
          observation_2: null,
          comparison: null,
          message: "Stopped",
        }),
        { status: 200 },
      );
    }
    return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
  });
}

describe("SAATHI Voice-First Accessibility Companion", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("encodes valid 16kHz mono PCM WAV buffers", () => {
    const samples = new Float32Array(4800).fill(0.25);
    const wav = encodeWav16k(samples, 48000);
    expect(wav.type).toBe("audio/wav");
    // 4800 samples at 48kHz -> 1600 samples at 16kHz -> 3200 bytes + 44 byte header
    expect(wav.size).toBe(44 + 1600 * 2);
  });

  it("renders minimal voice-first UI without dashboard clutter by default", async () => {
    setupEnvironmentMocks();
    mockBackendFetch();

    render(<App />);

    expect(screen.getByRole("heading", { name: "SAATHI" })).toBeInTheDocument();
    expect(screen.getByText("Cam: Off")).toBeInTheDocument();
    expect(screen.getByText("Mic: Off")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Start Listening/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Emergency Stop/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Open SAATHI settings/i })).toBeInTheDocument();

    // Dashboard controls must NOT be present on the primary UI by default
    expect(screen.queryByText(/Developer \/ Debug Mode/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Capture View 1/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Test Voice Output/i })).not.toBeInTheDocument();
    expect(screen.queryByPlaceholderText(/Ask e\.g\./i)).not.toBeInTheDocument();
  });

  it("plays spoken onboarding on first activation and completes eyes-free voice workflow", async () => {
    const user = userEvent.setup();
    const { emitUtterance, speakSpy, stopTrackSpy } = setupEnvironmentMocks();

    const commandsQueue = [
      {
        text: "Start awareness",
        detected_language: "en",
        detected_language_name: "English",
        language_confidence: 0.96,
        recognized_command: "start_awareness",
        active_language: "en",
      },
      {
        text: "Check again",
        detected_language: "en",
        detected_language_name: "English",
        language_confidence: 0.95,
        recognized_command: "check_again",
        active_language: "en",
      },
      {
        text: "How many people are there?",
        detected_language: "en",
        detected_language_name: "English",
        language_confidence: 0.94,
        recognized_command: "follow_up",
        active_language: "en",
      },
      {
        text: "High contrast",
        detected_language: "en",
        detected_language_name: "English",
        language_confidence: 0.97,
        recognized_command: "high_contrast",
        active_language: "en",
      },
    ];
    let obsCount = 0;

    mockBackendFetch((url) => {
      if (url.endsWith("/api/transcribe")) {
        const next = commandsQueue.shift();
        return new Response(
          JSON.stringify({
            session_id: "default",
            duration_seconds: 1.2,
            target_language: null,
            language_supported_for_speech_templates: true,
            notice: null,
            ...next,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/observations")) {
        obsCount += 1;
        return new Response(
          JSON.stringify({
            observation_index: obsCount === 1 ? 1 : 2,
            session_id: "default",
            captured_at: "2026-11-29T12:00:00Z",
            image_width: 640,
            image_height: 480,
            mean_brightness: 120,
            is_low_light: false,
            is_blurry: false,
            blur_score: 95,
            detections: [],
            uncertain_detections: [],
            class_counts: obsCount === 1 ? { chair: 1 } : { chair: 1, person: 1 },
            total_reliable_objects: obsCount === 1 ? 1 : 2,
            spoken_summary:
              obsCount === 1
                ? "Observation 1 captured. Detected 1 chair."
                : "Observation 2 captured. Detected 1 person and 1 chair.",
            language: "en",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/compare")) {
        return new Response(
          JSON.stringify({
            session_id: "default",
            compared_at: "2026-11-29T12:00:05Z",
            reliability: "high",
            camera_shifted: false,
            scene_similarity_score: 0.92,
            angle_warning: null,
            uncertainty_reasons: [],
            changes: [
              {
                class_name: "person",
                change_type: "appeared",
                count_before: 0,
                count_after: 1,
                delta: 1,
                avg_confidence_before: 0,
                avg_confidence_after: 0.9,
              },
            ],
            unchanged_classes: [],
            uncertain_classes: [],
            has_meaningful_change: true,
            spoken_summary: "Detected changes: 1 person now visible.",
            language: "en",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/ask")) {
        return new Response(
          JSON.stringify({
            session_id: "default",
            question: "How many people are there?",
            answer: "In the latest (second) observation, 1 person detected.",
            language: "en",
            grounded: true,
            answered_from_data: true,
            referenced_observation: "obs2",
          }),
          { status: 200 },
        );
      }
      return null;
    });

    const { container } = render(<App />);

    // 1. Toggle Start Listening -> plays onboarding & turns mic on
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));
    await waitFor(() => {
      expect(screen.getByText("Mic: Listening")).toBeInTheDocument();
      expect(speakSpy).toHaveBeenCalled();
    });
    expect(speakSpy.mock.calls[0][0].text).toMatch(/Hello, I am SAATHI/i);

    // 2. Utterance: "Start awareness" -> auto-activates camera & captures baseline Obs 1
    await act(async () => {
      emitUtterance();
    });
    await waitFor(() => {
      expect(screen.getByText("Cam: Active")).toBeInTheDocument();
      expect(
        screen.getByText(/Observation 1 captured\. Detected 1 chair\./i),
      ).toBeInTheDocument();
    });

    // 3. Utterance: "Check again" -> auto-captures Obs 2 & compares
    await act(async () => {
      emitUtterance();
    });
    await waitFor(() => {
      expect(
        screen.getByText(/Detected changes: 1 person now visible\./i),
      ).toBeInTheDocument();
    });

    // 4. Utterance: "How many people are there?" -> grounded Q&A
    await act(async () => {
      emitUtterance();
    });
    await waitFor(() => {
      expect(
        screen.getByText(/In the latest \(second\) observation, 1 person detected\./i),
      ).toBeInTheDocument();
    });

    // 5. Utterance: "High contrast" -> switches shell to high contrast
    await act(async () => {
      emitUtterance();
    });
    await waitFor(() => {
      expect(container.querySelector('[data-contrast="high"]')).toBeInTheDocument();
    });

    // 6. Emergency Stop -> stops both mic and camera and resets state
    await user.click(screen.getByRole("button", { name: /Emergency Stop/i }));
    await waitFor(() => {
      expect(screen.getByText("Cam: Off")).toBeInTheDocument();
      expect(screen.getByText("Mic: Off")).toBeInTheDocument();
    });
    expect(stopTrackSpy).toHaveBeenCalled();
  });

  it("recovers cleanly from transcription errors and returns to listening state", async () => {
    const user = userEvent.setup();
    localStorage.setItem("saathi_onboarded_v1", "true");
    const { emitUtterance, speakSpy } = setupEnvironmentMocks();

    mockBackendFetch((url) => {
      if (url.endsWith("/api/transcribe")) {
        return new Response(
          JSON.stringify({ detail: "No clear speech detected in the recording." }),
          { status: 400 },
        );
      }
      return null;
    });

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));
    await waitFor(() => expect(screen.getByText("Mic: Listening")).toBeInTheDocument());

    await act(async () => {
      emitUtterance();
    });

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/No clear speech detected/i);
      expect(
        speakSpy.mock.calls.some((call) =>
          /couldn't hear that clearly/i.test(call[0].text),
        ),
      ).toBe(true);
    });

    // Must return to listening state instead of getting stuck
    await waitFor(() => {
      expect(screen.getByText("Mic: Listening")).toBeInTheDocument();
    });
  });

  it("handles microphone permission denial and missing voice output honestly", async () => {
    const user = userEvent.setup();
    setupEnvironmentMocks({
      voices: [{ name: "English India", lang: "en-IN" }],
      getUserMediaImpl: async () => {
        throw new DOMException("Denied", "NotAllowedError");
      },
    });
    mockBackendFetch();

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));

    await waitFor(() => {
      expect(screen.getByText("Mic: Denied")).toBeInTheDocument();
      expect(screen.getByRole("alert")).toHaveTextContent(/Microphone permission was denied/i);
    });

    // Open settings and select Kannada (no Kannada voice in mock)
    await user.click(screen.getByRole("button", { name: /Open SAATHI settings/i }));
    await user.selectOptions(screen.getByLabelText(/Preferred Language/i), "kn");
    await user.click(screen.getByRole("button", { name: /Close settings/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/No compatible .* voice is installed on this device/i),
      ).toBeInTheDocument();
    });
  });

  it("keeps developer dashboard hidden until Developer Mode is toggled on in Settings", async () => {
    const user = userEvent.setup();
    setupEnvironmentMocks();
    mockBackendFetch();

    render(<App />);
    expect(screen.queryByText(/Manual Observation & Voice Tools/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Open SAATHI settings/i }));
    await user.click(screen.getByLabelText(/Developer \/ Debug Mode/i));
    await user.click(screen.getByRole("button", { name: /Close settings/i }));

    await waitFor(() => {
      expect(screen.getByText(/Manual Observation & Voice Tools/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Test Voice Output/i })).toBeInTheDocument();
    });
  });

  it("switches TTS voice dynamically per utterance across English, Hindi, and Kannada without locking", async () => {
    const user = userEvent.setup();
    localStorage.setItem("saathi_onboarded_v1", "true");
    const { emitUtterance, speakSpy } = setupEnvironmentMocks({
      voices: [
        { name: "English India", lang: "en-IN" },
        { name: "Hindi India", lang: "hi-IN" },
        { name: "Kannada India", lang: "kn-IN" },
      ],
    });

    const turns = [
      {
        text: "Start awareness",
        detected_language: "en",
        detected_language_name: "English",
        language_confidence: 0.95,
        recognized_command: "start_awareness",
        active_language: "en",
        semantic_analysis: {
          command_intent: "start_awareness",
          semantic_intent: "describe_surroundings",
          confidence: 0.95,
          target_class: null,
          used_coreference: false,
          needs_fresh_observation: true,
          modifier: "none",
          target_language: null,
          method: "semantic_onnx",
        },
      },
      {
        text: "मेरे आसपास क्या है?",
        detected_language: "hi",
        detected_language_name: "Hindi",
        language_confidence: 0.88,
        recognized_command: "follow_up",
        active_language: "hi",
        semantic_analysis: {
          command_intent: "follow_up",
          semantic_intent: "describe_surroundings",
          confidence: 0.91,
          target_class: null,
          used_coreference: false,
          needs_fresh_observation: false,
          modifier: "none",
          target_language: null,
          method: "semantic_onnx",
        },
      },
      {
        text: "Chair ಇನ್ನೂ ಇದೆಯಾ?",
        detected_language: "kn",
        detected_language_name: "Kannada",
        language_confidence: 0.81,
        recognized_command: "follow_up",
        active_language: "kn",
        semantic_analysis: {
          command_intent: "follow_up",
          semantic_intent: "object_query",
          confidence: 0.97,
          target_class: "chair",
          used_coreference: false,
          needs_fresh_observation: true,
          modifier: "still_there",
          target_language: null,
          method: "semantic_onnx",
        },
      },
    ];

    let obsCounter = 0;
    mockBackendFetch((url, init) => {
      if (url.endsWith("/api/transcribe")) {
        const next = turns.shift();
        return new Response(
          JSON.stringify({
            session_id: "default",
            duration_seconds: 1.1,
            target_language: null,
            language_supported_for_speech_templates: true,
            notice: null,
            ...next,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/observations")) {
        obsCounter += 1;
        return new Response(
          JSON.stringify({
            observation_index: obsCounter === 1 ? 1 : 2,
            session_id: "default",
            captured_at: "2026-11-29T12:00:00Z",
            image_width: 640,
            image_height: 480,
            mean_brightness: 120,
            is_low_light: false,
            is_blurry: false,
            blur_score: 95,
            detections: [],
            uncertain_detections: [],
            class_counts: { chair: 1 },
            total_reliable_objects: 1,
            spoken_summary: "Observation 1 captured. Detected 1 chair.",
            language: "en",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/compare")) {
        return new Response(
          JSON.stringify({
            session_id: "default",
            compared_at: "2026-11-29T12:00:05Z",
            reliability: "high",
            camera_shifted: false,
            scene_similarity_score: 0.95,
            angle_warning: null,
            uncertainty_reasons: [],
            changes: [],
            unchanged_classes: [],
            uncertain_classes: [],
            has_meaningful_change: false,
            spoken_summary: "No meaningful changes.",
            language: "kn",
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/ask")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as { language?: string };
        const ans =
          body.language === "hi"
            ? "आपके आसपास 1 कुर्सी दिखाई दे रही है।"
            : "ಹೌದು, ಈಗ 1 ಕುರ್ಚಿ ಕಾಣಿಸುತ್ತಿದೆ.";
        return new Response(
          JSON.stringify({
            session_id: "default",
            question: "q",
            answer: ans,
            language: body.language ?? "en",
            grounded: true,
            answered_from_data: true,
            referenced_observation: "obs2",
            referenced_class: "chair",
          }),
          { status: 200 },
        );
      }
      return null;
    });

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));
    await waitFor(() => expect(screen.getByText("Mic: Listening")).toBeInTheDocument());

    await act(async () => emitUtterance());
    await waitFor(() =>
      expect(screen.getByText(/Observation 1 captured\. Detected 1 chair\./i)).toBeInTheDocument(),
    );

    await act(async () => emitUtterance());
    await waitFor(() =>
      expect(screen.getByText(/आपके आसपास 1 कुर्सी दिखाई दे रही है/i)).toBeInTheDocument(),
    );

    await act(async () => emitUtterance());
    await waitFor(() =>
      expect(screen.getByText(/ಹೌದು, ಈಗ 1 ಕುರ್ಚಿ ಕಾಣಿಸುತ್ತಿದೆ/i)).toBeInTheDocument(),
    );

    const spokenLangs = speakSpy.mock.calls.map((c) => c[0].lang);
    expect(spokenLangs).toContain("en-IN");
    expect(spokenLangs).toContain("hi-IN");
    expect(spokenLangs).toContain("kn-IN");
  });

  it("stops continuous listening after repeated HTTP 500 transcription errors instead of looping", async () => {
    const user = userEvent.setup();
    localStorage.setItem("saathi_onboarded_v1", "true");
    const { emitUtterance, stopTrackSpy } = setupEnvironmentMocks();

    let transcribeCalls = 0;
    mockBackendFetch((url) => {
      if (url.endsWith("/api/transcribe")) {
        transcribeCalls += 1;
        return new Response(JSON.stringify({ detail: "Internal error" }), { status: 500 });
      }
      return null;
    });

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));
    await waitFor(() => expect(screen.getByText("Mic: Listening")).toBeInTheDocument());

    await act(async () => emitUtterance());
    await waitFor(() => {
      expect(transcribeCalls).toBe(1);
      expect(screen.getByRole("alert")).toHaveTextContent(/Internal error/i);
    });

    // Second consecutive 500 stops microphone listening automatically to halt the loop
    await act(async () => emitUtterance());
    await waitFor(() => {
      expect(transcribeCalls).toBe(2);
      expect(screen.getByText("Mic: Off")).toBeInTheDocument();
      expect(screen.getByRole("alert")).toHaveTextContent(/Stopped listening/i);
    });
    expect(stopTrackSpy).toHaveBeenCalled();
  });

  it("stops local hardware immediately on Emergency Stop and reports backend cleanup failure honestly", async () => {
    const user = userEvent.setup();
    localStorage.setItem("saathi_onboarded_v1", "true");
    const { stopTrackSpy } = setupEnvironmentMocks();

    let stopCalls = 0;
    mockBackendFetch((url) => {
      if (url.endsWith("/api/session/stop")) {
        stopCalls += 1;
        return new Response(JSON.stringify({ detail: "Stop failed" }), { status: 500 });
      }
      return null;
    });

    render(<App />);
    await user.click(screen.getByRole("button", { name: /Start Listening/i }));
    await waitFor(() => expect(screen.getByText("Mic: Listening")).toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: /Emergency Stop/i }));

    await waitFor(() => {
      expect(screen.getByText("Mic: Off")).toBeInTheDocument();
      expect(screen.getByText("Cam: Off")).toBeInTheDocument();
      expect(stopCalls).toBe(2); // Initial attempt + 1 safe retry
      expect(screen.getByRole("alert")).toHaveTextContent(/backend session cleanup failed/i);
    });
    expect(stopTrackSpy).toHaveBeenCalled();
  });
});
