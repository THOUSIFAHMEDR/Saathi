import { useCallback, useEffect, useRef, useState } from "react";
import { ApiHttpError, isServerOrNetworkError, saathiApi } from "./api/client";
import { DeveloperPanel } from "./components/DeveloperPanel";
import { SettingsModal } from "./components/SettingsModal";
import { VoiceOrb } from "./components/VoiceOrb";
import { useCamera } from "./hooks/useCamera";
import { useSpeechOutput } from "./hooks/useSpeechOutput";
import { useVoiceSession, type UtteranceMetadata } from "./hooks/useVoiceSession";
import { UI_STRINGS, toSupportedLanguage } from "./i18n/uiStrings";
import type {
  AskResponse,
  CapabilitiesResponse,
  ComparisonResult,
  DiagnosticTrace,
  HealthResponse,
  ObservationResult,
  SessionStatus,
  SupportedLanguage,
  TranscriptionResult,
  VoiceVisualState,
} from "./types";

const SESSION_ID = "default";
const LANGUAGE_PREF_KEY = "saathi_preferred_language";
const REMEMBER_LANG_KEY = "saathi_remember_language";
const ONBOARDED_KEY = "saathi_onboarded_v1";

function triggerHaptic(enabled: boolean, pattern: number | number[]) {
  if (!enabled || typeof navigator === "undefined" || typeof navigator.vibrate !== "function") {
    return;
  }
  try {
    navigator.vibrate(pattern);
  } catch {
    // Ignore vibration errors on unsupported devices
  }
}

export function App() {
  const [sessionStatus, setSessionStatus] = useState<SessionStatus>("idle");
  const [rememberLanguage, setRememberLanguage] = useState<boolean>(() => {
    try {
      const val = localStorage.getItem(REMEMBER_LANG_KEY);
      return val === null ? true : val === "true";
    } catch {
      return true;
    }
  });
  const [activeLanguage, setActiveLanguage] = useState<SupportedLanguage>(() => {
    try {
      const saved = localStorage.getItem(LANGUAGE_PREF_KEY);
      return toSupportedLanguage(saved);
    } catch {
      return "en";
    }
  });

  // Accessibility & assistant settings (Debug mode OFF by default)
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [highContrast, setHighContrast] = useState(false);
  const [vibrationEnabled, setVibrationEnabled] = useState(true);
  const [speechRate, setSpeechRate] = useState(0.96);
  const [autoObserveSeconds, setAutoObserveSeconds] = useState(0);
  const [debugMode, setDebugMode] = useState(false);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState<boolean>(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  // Backend & session data (kept internally / shown only in Developer Mode)
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(null);
  const [transcription, setTranscription] = useState<TranscriptionResult | null>(null);
  const [obs1, setObs1] = useState<ObservationResult | null>(null);
  const [obs2, setObs2] = useState<ObservationResult | null>(null);
  const [comparison, setComparison] = useState<ComparisonResult | null>(null);
  const [askResponse, setAskResponse] = useState<AskResponse | null>(null);
  const [traces, setTraces] = useState<DiagnosticTrace[]>([]);

  // Conversational UI state
  const [statusMessage, setStatusMessage] = useState(
    "Tap Start Listening and say Start awareness.",
  );
  const [spokenCaption, setSpokenCaption] = useState<string>("");
  const [urgentAlert, setUrgentAlert] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(
    typeof navigator !== "undefined" ? navigator.onLine : true,
  );

  const camera = useCamera();
  const speech = useSpeechOutput(activeLanguage, speechRate);

  const transcribeAbortRef = useRef<AbortController | null>(null);
  const processingLockRef = useRef<boolean>(false);
  const isListeningRef = useRef<boolean>(false);
  const consecutiveBackendErrorsRef = useRef<number>(0);
  const obs1Ref = useRef<ObservationResult | null>(null);
  const obs2Ref = useRef<ObservationResult | null>(null);
  const sessionStatusRef = useRef<SessionStatus>("idle");
  const activeLangRef = useRef<SupportedLanguage>(activeLanguage);

  obs1Ref.current = obs1;
  obs2Ref.current = obs2;
  sessionStatusRef.current = sessionStatus;
  activeLangRef.current = activeLanguage;

  // Placeholder ref for utterance callback wiring
  const handleUtteranceRef = useRef<
    (blob: Blob, filename: string, meta?: UtteranceMetadata) => Promise<void>
  >(async () => undefined);

  const voiceSession = useVoiceSession({
    onUtteranceReady: (blob, filename, meta) => {
      void handleUtteranceRef.current(blob, filename, meta);
    },
    reducedMotion: prefersReducedMotion,
  });

  const lastResponseMetaRef = useRef<{
    text: string;
    apiStatus: string;
    extraTimings: Record<string, number>;
    error: string | null;
  }>({ text: "", apiStatus: "200 OK", extraTimings: {}, error: null });

  isListeningRef.current = voiceSession.isListening;

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const listener = (ev: MediaQueryListEvent) => setPrefersReducedMotion(ev.matches);
    mq.addEventListener?.("change", listener);
    return () => mq.removeEventListener?.("change", listener);
  }, []);

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener("online", onOnline);
    window.addEventListener("offline", onOffline);
    return () => {
      window.removeEventListener("online", onOnline);
      window.removeEventListener("offline", onOffline);
    };
  }, []);

  useEffect(() => {
    let active = true;
    async function loadInitial() {
      try {
        const [h, c] = await Promise.all([
          saathiApi.getHealth(),
          saathiApi.getCapabilities(),
        ]);
        if (!active) return;
        setHealth(h);
        setCapabilities(c);
      } catch {
        // Backend status will surface when an action is attempted or in Developer Mode
      }
    }
    void loadInitial();
    return () => {
      active = false;
    };
  }, []);

  const persistLanguage = useCallback(
    (lang: SupportedLanguage, remember: boolean) => {
      try {
        localStorage.setItem(REMEMBER_LANG_KEY, String(remember));
        if (remember) {
          localStorage.setItem(LANGUAGE_PREF_KEY, lang);
        } else {
          localStorage.removeItem(LANGUAGE_PREF_KEY);
        }
      } catch {
        // Ignore storage errors
      }
    },
    [],
  );

  const handleLanguageChange = useCallback(
    async (nextLang: SupportedLanguage) => {
      setActiveLanguage(nextLang);
      activeLangRef.current = nextLang;
      persistLanguage(nextLang, rememberLanguage);
      try {
        await saathiApi.setLanguage(nextLang, SESSION_ID);
      } catch {
        // Local UI still reflects language
      }
    },
    [persistLanguage, rememberLanguage],
  );

  // Helper to ensure any response, object, or error is strictly coerced to a human-speakable string
  const coerceSpeakableText = (val: unknown): string => {
    if (typeof val === "string") return val;
    if (!val) return "";
    if (typeof (val as any).answer === "string") return (val as any).answer;
    if (typeof (val as any).spoken_summary === "string") return (val as any).spoken_summary;
    if (typeof (val as any).message === "string") return (val as any).message;
    if (typeof (val as any).detail === "string") return (val as any).detail;
    try {
      const serialized = JSON.stringify(val);
      return serialized !== "{}" ? serialized : "";
    } catch {
      return String(val);
    }
  };

  // Speak with strict microphone echo-gating so SAATHI never transcribes itself
  const speakSafely = useCallback(
    async (
      rawText: unknown,
      langOverride?: SupportedLanguage,
      rateOverride?: number,
      fallbackEnglishText?: string,
    ): Promise<void> => {
      const text = coerceSpeakableText(rawText);
      lastResponseMetaRef.current.text = text;
      setSpokenCaption(text);
      setStatusMessage(text);
      voiceSession.setGated(true);
      try {
        await speech.speakAsync(
          text,
          langOverride ?? activeLangRef.current,
          rateOverride,
          fallbackEnglishText,
        );
      } finally {
        if (isListeningRef.current) {
          voiceSession.setGated(false);
        }
      }
    },
    [speech, voiceSession],
  );

  // Start awareness + automatically capture first baseline observation
  const handleStartAwareness = useCallback(
    async (langOverride?: SupportedLanguage) => {
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction("Starting camera awareness...");
      setStatusMessage(UI_STRINGS[targetLang].cameraConfirmPhrase);
      try {
        const camRes = await camera.startCamera();
        if (!camRes.ok) {
          const errMsg = camRes.error || "Camera unavailable.";
          setUrgentAlert(errMsg);
          await speakSafely(errMsg, targetLang);
          return;
        }

        const state = await saathiApi.startSession(SESSION_ID, targetLang);
        setSessionStatus(state.status);
        sessionStatusRef.current = state.status;
        setObs1(null);
        setObs2(null);
        setComparison(null);
        setAskResponse(null);
        obs1Ref.current = null;
        obs2Ref.current = null;

        // Capture baseline observation immediately without blocking on a pre-capture TTS wait
        setBusyAction("Analyzing surroundings...");
        const tCap0 = performance.now();
        const frameBlob = await camera.captureFrameBlob();
        const captureMs = Math.round(performance.now() - tCap0);
        const firstObs = await saathiApi.sendObservation(
          frameBlob,
          1,
          targetLang,
          SESSION_ID,
          false,
        );
        lastResponseMetaRef.current.extraTimings = {
          camera_capture_ms: captureMs,
          ...(firstObs.timing_ms || {}),
        };
        lastResponseMetaRef.current.apiStatus = "200 OK";
        setObs1(firstObs);
        obs1Ref.current = firstObs;
        triggerHaptic(vibrationEnabled, [40, 30, 40]);
        await speakSafely(firstObs.spoken_summary, targetLang);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Could not start awareness.";
        lastResponseMetaRef.current.error = msg;
        lastResponseMetaRef.current.apiStatus =
          err instanceof ApiHttpError ? `HTTP ${err.status}` : "Error";
        setUrgentAlert(msg);
        await speakSafely(msg, targetLang);
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely, vibrationEnabled],
  );

  // Capture fresh view, compare against previous baseline, and slide baseline forward
  const handleCheckAgain = useCallback(
    async (langOverride?: SupportedLanguage, silentIfNoChange = false) => {
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);

      if (sessionStatusRef.current !== "active") {
        // If paused with existing comparison, answer from cached session or guide user
        if (obs1Ref.current && obs2Ref.current) {
          const ans = await saathiApi.askQuestion("What changed?", targetLang, SESSION_ID);
          setAskResponse(ans);
          await speakSafely(ans.answer, targetLang);
          return;
        }
        await speakSafely(UI_STRINGS[targetLang].awarenessNotActivePhrase, targetLang);
        return;
      }

      setBusyAction("Checking surroundings...");
      try {
        const frameBlob = await camera.captureFrameBlob();
        if (!obs1Ref.current) {
          const firstObs = await saathiApi.sendObservation(
            frameBlob,
            1,
            targetLang,
            SESSION_ID,
            false,
          );
          setObs1(firstObs);
          obs1Ref.current = firstObs;
          triggerHaptic(vibrationEnabled, [40, 30, 40]);
          await speakSafely(firstObs.spoken_summary, targetLang);
          return;
        }

        const promotePrev = Boolean(obs2Ref.current);
        const tCheck0 = performance.now();
        const freshObs = await saathiApi.sendObservation(
          frameBlob,
          2,
          targetLang,
          SESSION_ID,
          promotePrev,
        );
        if (promotePrev && obs2Ref.current) {
          setObs1({ ...obs2Ref.current, observation_index: 1 });
          obs1Ref.current = { ...obs2Ref.current, observation_index: 1 };
        }
        setObs2(freshObs);
        obs2Ref.current = freshObs;

        const comp = await saathiApi.compareViews(targetLang, SESSION_ID);
        setComparison(comp);
        lastResponseMetaRef.current.extraTimings = {
          ...(freshObs.timing_ms || {}),
          ...(comp.timing_ms || {}),
          check_roundtrip_ms: Math.round(performance.now() - tCheck0),
        };
        lastResponseMetaRef.current.apiStatus = "200 OK";

        if (silentIfNoChange && !comp.has_meaningful_change && !comp.camera_shifted) {
          return;
        }
        triggerHaptic(vibrationEnabled, [40, 30, 40]);
        await speakSafely(comp.spoken_summary, targetLang);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Could not check surroundings.";
        setUrgentAlert(msg);
        await speakSafely(msg, targetLang);
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely, vibrationEnabled],
  );

  const handlePauseAwareness = useCallback(
    async (langOverride?: SupportedLanguage) => {
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction("Pausing awareness...");
      camera.stopCamera();
      try {
        const state = await saathiApi.pauseSession(SESSION_ID);
        setSessionStatus(state.status);
        sessionStatusRef.current = state.status;
        await speakSafely(UI_STRINGS[targetLang].sessionPausedPhrase, targetLang);
      } catch (err) {
        setUrgentAlert(err instanceof Error ? err.message : "Failed to pause awareness.");
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely],
  );

  const handleResumeAwareness = useCallback(
    async (langOverride?: SupportedLanguage) => {
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction("Resuming awareness...");
      try {
        const camRes = await camera.startCamera();
        if (!camRes.ok) {
          const errMsg = camRes.error || "Camera unavailable.";
          setUrgentAlert(errMsg);
          await speakSafely(errMsg, targetLang);
          return;
        }
        const state = await saathiApi.resumeSession(SESSION_ID);
        setSessionStatus(state.status);
        sessionStatusRef.current = state.status;
        await speakSafely(UI_STRINGS[targetLang].sessionResumedPhrase, targetLang);
      } catch (err) {
        setUrgentAlert(err instanceof Error ? err.message : "Failed to resume awareness.");
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely],
  );

  const handleStopAwareness = useCallback(
    async (langOverride?: SupportedLanguage) => {
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction("Stopping awareness...");
      camera.stopCamera();
      try {
        const state = await saathiApi.stopSession(SESSION_ID);
        setSessionStatus(state.status);
        sessionStatusRef.current = state.status;
        setObs1(null);
        setObs2(null);
        setComparison(null);
        setAskResponse(null);
        obs1Ref.current = null;
        obs2Ref.current = null;
        await speakSafely(UI_STRINGS[targetLang].sessionStoppedPhrase, targetLang);
      } catch (err) {
        setUrgentAlert(err instanceof Error ? err.message : "Failed to stop awareness.");
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely],
  );

  const handleStopListening = useCallback(
    async (speakConfirmation = true) => {
      transcribeAbortRef.current?.abort();
      transcribeAbortRef.current = null;
      processingLockRef.current = false;
      setIsProcessing(false);
      voiceSession.stopListening();
      isListeningRef.current = false;
      triggerHaptic(vibrationEnabled, 40);
      if (speakConfirmation) {
        const lang = activeLangRef.current;
        setStatusMessage(UI_STRINGS[lang].listeningStoppedPhrase);
        setSpokenCaption(UI_STRINGS[lang].listeningStoppedPhrase);
        await speech.speakAsync(UI_STRINGS[lang].listeningStoppedPhrase, lang);
      }
    },
    [speech, vibrationEnabled, voiceSession],
  );

  const handleEmergencyStop = useCallback(async () => {
    transcribeAbortRef.current?.abort();
    transcribeAbortRef.current = null;
    processingLockRef.current = false;
    setIsProcessing(false);
    setBusyAction(null);
    setUrgentAlert(null);

    voiceSession.stopListening();
    isListeningRef.current = false;
    consecutiveBackendErrorsRef.current = 0;
    camera.stopCamera();
    speech.cancelSpeech();
    triggerHaptic(vibrationEnabled, [80, 40, 80]);

    setSessionStatus("idle");
    sessionStatusRef.current = "idle";
    setObs1(null);
    setObs2(null);
    setComparison(null);
    setAskResponse(null);
    setTranscription(null);
    setTraces([]);
    obs1Ref.current = null;
    obs2Ref.current = null;

    let backendStopError: string | null = null;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        await saathiApi.stopSession(SESSION_ID);
        backendStopError = null;
        break;
      } catch (err) {
        backendStopError =
          err instanceof Error ? err.message : "Backend session cleanup failed.";
        if (attempt === 0) {
          await new Promise((r) => window.setTimeout(r, 250));
        }
      }
    }

    const lang = activeLangRef.current;
    if (backendStopError) {
      const honestMsg = `Camera and microphone stopped, but backend session cleanup failed: ${backendStopError}`;
      setUrgentAlert(honestMsg);
      setStatusMessage(UI_STRINGS[lang].emergencyStoppedPhrase);
      setSpokenCaption(honestMsg);
      void speech.speakAsync(honestMsg, lang);
    } else {
      setStatusMessage(UI_STRINGS[lang].emergencyStoppedPhrase);
      setSpokenCaption(UI_STRINGS[lang].emergencyStoppedPhrase);
      void speech.speakAsync(UI_STRINGS[lang].emergencyStoppedPhrase, lang);
    }
  }, [camera, speech, vibrationEnabled, voiceSession]);

  const isObservationFresh = useCallback((obs: ObservationResult | null, maxAgeSec = 20): boolean => {
    if (!obs || !obs.captured_at) return false;
    const capturedMs = new Date(obs.captured_at).getTime();
    if (Number.isNaN(capturedMs)) return false;
    const ageSec = (Date.now() - capturedMs) / 1000;
    return ageSec <= maxAgeSec;
  }, []);

  const refreshObservationSilently = useCallback(
    async (targetLang: SupportedLanguage, triggerComparison = false) => {
      if (sessionStatusRef.current !== "active") return;
      const frameBlob = await camera.captureFrameBlob();
      if (!obs1Ref.current) {
        const firstObs = await saathiApi.sendObservation(
          frameBlob,
          1,
          targetLang,
          SESSION_ID,
          false,
        );
        setObs1(firstObs);
        obs1Ref.current = firstObs;
        return;
      }
      const promotePrev = Boolean(obs2Ref.current);
      const freshObs = await saathiApi.sendObservation(
        frameBlob,
        2,
        targetLang,
        SESSION_ID,
        promotePrev,
      );
      if (promotePrev && obs2Ref.current) {
        setObs1({ ...obs2Ref.current, observation_index: 1 });
        obs1Ref.current = { ...obs2Ref.current, observation_index: 1 };
      }
      setObs2(freshObs);
      obs2Ref.current = freshObs;

      if (triggerComparison) {
        const comp = await saathiApi.compareViews(targetLang, SESSION_ID);
        setComparison(comp);
      }
    },
    [camera],
  );

  const handleAsk = useCallback(
    async (
      questionText: string,
      langOverride?: SupportedLanguage,
      needsFreshObservation = false,
    ) => {
      const trimmed = questionText.trim();
      if (!trimmed) return;
      const targetLang = langOverride ?? activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction("Answering...");
      try {
        const latestObs = obs2Ref.current || obs1Ref.current;
        const isFresh = isObservationFresh(latestObs, 20);
        // Refresh frame if explicitly requested, observation is absent, or observation is stale (>20s)
        const shouldRefresh = (needsFreshObservation || !isFresh) && sessionStatusRef.current === "active";
        if (shouldRefresh) {
          await refreshObservationSilently(targetLang, false);
        }
        const answer = await saathiApi.askQuestion(trimmed, targetLang, SESSION_ID);
        setAskResponse(answer);
        await speakSafely(answer.answer, targetLang, undefined, answer.answer_en || undefined);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Could not answer question.";
        setUrgentAlert(msg);
        await speakSafely(msg, targetLang);
      } finally {
        setBusyAction(null);
      }
    },
    [isObservationFresh, refreshObservationSilently, speakSafely],
  );

  // Manual observation trigger for Developer / Debug Mode
  const handleManualCapture = useCallback(
    async (index: 1 | 2) => {
      const targetLang = activeLangRef.current;
      setUrgentAlert(null);
      setBusyAction(`Capturing observation ${index}...`);
      try {
        const blob = await camera.captureFrameBlob();
        const obs = await saathiApi.sendObservation(blob, index, targetLang, SESSION_ID, false);
        if (index === 1) {
          setObs1(obs);
          obs1Ref.current = obs;
          setObs2(null);
          obs2Ref.current = null;
          setComparison(null);
          await speakSafely(obs.spoken_summary, targetLang);
        } else {
          setObs2(obs);
          obs2Ref.current = obs;
          const comp = await saathiApi.compareViews(targetLang, SESSION_ID);
          setComparison(comp);
          await speakSafely(`${obs.spoken_summary} ${comp.spoken_summary}`, targetLang);
        }
      } catch (err) {
        setUrgentAlert(err instanceof Error ? err.message : "Manual capture failed.");
      } finally {
        setBusyAction(null);
      }
    },
    [camera, speakSafely],
  );

  const executePipelineResult = useCallback(
    async (
      result: TranscriptionResult,
      source: "microphone" | "debug_text",
      startedAtMs: number,
      audioMeta?: UtteranceMetadata,
      transcribeRoundtripMs?: number,
    ) => {
      const interactionId = `int-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      lastResponseMetaRef.current = {
        text: "",
        apiStatus: "200 OK",
        extraTimings: {},
        error: null,
      };

      setTranscription(result);
      const nextLang = toSupportedLanguage(result.active_language);
      if (nextLang !== activeLangRef.current) {
        setActiveLanguage(nextLang);
        activeLangRef.current = nextLang;
      }
      if (result.recognized_command === "switch_language") {
        persistLanguage(nextLang, rememberLanguage);
      }

      const needsFresh = Boolean(result.semantic_analysis?.needs_fresh_observation);
      const selectedAction = result.recognized_command;

      switch (selectedAction) {
        case "start_awareness":
          await handleStartAwareness(nextLang);
          break;
        case "capture_first":
          if (sessionStatusRef.current !== "active") {
            await handleStartAwareness(nextLang);
          } else {
            await handleManualCapture(1);
          }
          break;
        case "capture_second":
        case "check_again":
        case "compare":
          await handleCheckAgain(nextLang);
          break;
        case "pause":
          await handlePauseAwareness(nextLang);
          break;
        case "resume":
          await handleResumeAwareness(nextLang);
          break;
        case "stop":
          await handleStopAwareness(nextLang);
          break;
        case "stop_listening":
          await handleStopListening(true);
          break;
        case "stop_everything":
          await handleEmergencyStop();
          break;
        case "switch_language":
          await speakSafely(
            `Switched to ${UI_STRINGS[nextLang].languageName}.`,
            nextLang,
          );
          break;
        case "repeat":
          await speakSafely(
            speech.lastSpokenText || UI_STRINGS[nextLang].nothingToRepeatPhrase,
            nextLang,
          );
          break;
        case "clarify":
          await handleAsk(result.text, nextLang, false);
          break;
        case "speak_slowly":
          setSpeechRate(0.76);
          await speakSafely(UI_STRINGS[nextLang].speakSlowlyPhrase, nextLang, 0.76);
          break;
        case "speak_normal":
          setSpeechRate(0.96);
          await speakSafely(UI_STRINGS[nextLang].speakNormalPhrase, nextLang, 0.96);
          break;
        case "high_contrast":
          setHighContrast(true);
          await speakSafely(UI_STRINGS[nextLang].highContrastOnPhrase, nextLang);
          break;
        case "normal_contrast":
          setHighContrast(false);
          await speakSafely(UI_STRINGS[nextLang].highContrastOffPhrase, nextLang);
          break;
        case "help":
          await speakSafely(UI_STRINGS[nextLang].helpPhrase, nextLang);
          break;
        case "follow_up":
          await handleAsk(result.text, nextLang, needsFresh);
          break;
        case "unknown":
          if (result.semantic_analysis?.target_class) {
            await handleAsk(result.text, nextLang, needsFresh);
          } else {
            await speakSafely(UI_STRINGS[nextLang].retrySpeechPhrase, nextLang);
          }
          break;
        default:
          await handleAsk(result.text, nextLang, needsFresh);
      }

      const voiceInfo = speech.getVoiceInfoForLang(nextLang);
      const totalLatencyMs = Math.round(performance.now() - startedAtMs);
      const trace: DiagnosticTrace = {
        interaction_id: interactionId,
        timestamp: new Date().toISOString(),
        app_version: health?.version ?? "0.2.0",
        git_commit: health?.git_commit ?? "unknown",
        build_id: result.build_id ?? health?.build_id ?? (health?.git_commit ? `v${health?.version ?? "0.2.0"}-${health.git_commit}` : "unknown"),
        input_source: source,
        audio_duration_s: audioMeta ? audioMeta.durationSec : result.duration_seconds,
        audio_format: audioMeta ? audioMeta.mimeType : source === "debug_text" ? "text/plain" : null,
        audio_size_bytes: audioMeta ? audioMeta.sizeBytes : null,
        raw_transcription: result.text,
        normalized_transcription: result.text.trim().toLowerCase(),
        detected_language: result.detected_language,
        language_confidence: result.language_confidence,
        whisper_language: result.whisper_language,
        whisper_confidence: result.whisper_confidence,
        transcript_language: result.transcript_language,
        retry_attempted: result.retry_attempted,
        retry_target_language: result.retry_target_language,
        retry_transcript: result.retry_transcript,
        retry_accepted: result.retry_accepted,
        language_selection_reason: result.language_selection_reason,
        session_language_before: result.session_language_before,
        session_language_after: result.session_language_after,
        response_language: result.response_language,
        predicted_intent: result.recognized_command,
        semantic_intent: result.semantic_analysis?.semantic_intent ?? result.recognized_command,
        semantic_confidence: result.semantic_analysis?.confidence ?? null,
        nlu_method: result.semantic_analysis?.method ?? "unknown",
        extracted_objects: result.semantic_analysis?.target_class
          ? [result.semantic_analysis.target_class]
          : [],
        used_coreference: Boolean(result.semantic_analysis?.used_coreference),
        session_id: result.session_id,
        selected_action: selectedAction,
        camera_status: `${camera.permission} (stream=${camera.isStreamActive}, session=${sessionStatusRef.current})`,
        observation_availability: `obs1=${Boolean(obs1Ref.current)}, obs2=${Boolean(obs2Ref.current)}`,
        api_status: lastResponseMetaRef.current.apiStatus,
        generated_response: lastResponseMetaRef.current.text,
        tts_language: voiceInfo.voiceLang,
        tts_voice: voiceInfo.voiceName,
        error_details: lastResponseMetaRef.current.error,
        stage_timings_ms: {
          ...(transcribeRoundtripMs !== undefined ? { transcribe_roundtrip_ms: transcribeRoundtripMs } : {}),
          ...(result.timing_ms || {}),
          ...lastResponseMetaRef.current.extraTimings,
        },
        total_latency_ms: totalLatencyMs,
      };
      setTraces((prev) => [trace, ...prev].slice(0, 15));
    },
    [
      camera.isStreamActive,
      camera.permission,
      handleAsk,
      handleCheckAgain,
      handleEmergencyStop,
      handleManualCapture,
      handlePauseAwareness,
      handleResumeAwareness,
      handleStartAwareness,
      handleStopAwareness,
      handleStopListening,
      persistLanguage,
      rememberLanguage,
      speakSafely,
      speech,
    ],
  );

  const handleRunDebugTextCommand = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed) return;
      const t0 = performance.now();
      setUrgentAlert(null);
      setIsProcessing(true);
      try {
        const res = await saathiApi.debugEvaluateText(trimmed, undefined, SESSION_ID);
        await executePipelineResult(res, "debug_text", t0);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Debug text pipeline failed.";
        setUrgentAlert(msg);
      } finally {
        setIsProcessing(false);
      }
    },
    [executePipelineResult],
  );

  // Main continuous utterance handler
  const handleUtterance = useCallback(
    async (blob: Blob, filename: string, audioMeta?: UtteranceMetadata) => {
      if (processingLockRef.current || !isListeningRef.current) {
        return;
      }
      const tStart = performance.now();
      processingLockRef.current = true;
      voiceSession.setGated(true);
      setIsProcessing(true);
      setUrgentAlert(null);
      setStatusMessage("Understanding your speech...");

      const controller = new AbortController();
      transcribeAbortRef.current = controller;
      const slowHintTimer = window.setTimeout(() => {
        if (processingLockRef.current) {
          setStatusMessage("Still checking...");
        }
      }, 1800);

      try {
        const tTrans0 = performance.now();
        const result = await saathiApi.transcribeAudio(
          blob,
          filename,
          SESSION_ID,
          controller.signal,
        );
        const transcribeRoundtripMs = Math.round(performance.now() - tTrans0);
        if (!isListeningRef.current) return;

        consecutiveBackendErrorsRef.current = 0;
        await executePipelineResult(
          result,
          "microphone",
          tStart,
          audioMeta,
          transcribeRoundtripMs,
        );
      } catch (err) {
        if ((err as DOMException)?.name === "AbortError") {
          return;
        }
        const msg = err instanceof Error ? err.message : "Speech processing failed.";
        triggerHaptic(vibrationEnabled, 110);
        setUrgentAlert(msg);
        const lang = activeLangRef.current;

        const errTrace: DiagnosticTrace = {
          interaction_id: `err-${Date.now()}`,
          timestamp: new Date().toISOString(),
          app_version: health?.version ?? "0.2.0",
          git_commit: health?.git_commit ?? "unknown",
          build_id: health?.build_id ?? (health?.git_commit ? `v${health?.version ?? "0.2.0"}-${health.git_commit}` : "unknown"),
          input_source: "microphone",
          audio_duration_s: audioMeta ? audioMeta.durationSec : null,
          audio_format: audioMeta ? audioMeta.mimeType : blob.type || null,
          audio_size_bytes: audioMeta ? audioMeta.sizeBytes : blob.size,
          raw_transcription: "",
          normalized_transcription: "",
          detected_language: lang,
          language_confidence: null,
          predicted_intent: "error",
          semantic_intent: "error",
          semantic_confidence: null,
          nlu_method: "none",
          extracted_objects: [],
          used_coreference: false,
          session_id: SESSION_ID,
          selected_action: "error_recovery",
          camera_status: `${camera.permission} (stream=${camera.isStreamActive}, session=${sessionStatusRef.current})`,
          observation_availability: `obs1=${Boolean(obs1Ref.current)}, obs2=${Boolean(obs2Ref.current)}`,
          api_status: err instanceof ApiHttpError ? `HTTP ${err.status}` : "Network/Error",
          generated_response: "",
          tts_language: lang,
          tts_voice: speech.getVoiceInfoForLang(lang).voiceName,
          error_details: msg,
          stage_timings_ms: { total_until_error_ms: Math.round(performance.now() - tStart) },
          total_latency_ms: Math.round(performance.now() - tStart),
        };
        setTraces((prev) => [errTrace, ...prev].slice(0, 15));

        if (isServerOrNetworkError(err)) {
          consecutiveBackendErrorsRef.current += 1;
          const isUnreachable = err instanceof ApiHttpError && err.status === 503;
          if (isUnreachable || consecutiveBackendErrorsRef.current >= 2) {
            voiceSession.stopListening();
            isListeningRef.current = false;
            const haltMsg =
              "Speech service is unavailable or returning server errors. Stopped listening to prevent repeated requests. Please verify the backend server and try again.";
            setUrgentAlert(`${msg} ${haltMsg}`);
            await speakSafely(haltMsg, lang);
          } else {
            await speakSafely(
              "The speech server had an error. Please try speaking again, or tap Emergency Stop if this continues.",
              lang,
            );
          }
        } else {
          consecutiveBackendErrorsRef.current = 0;
          await speakSafely(UI_STRINGS[lang].retrySpeechPhrase, lang);
        }
      } finally {
        window.clearTimeout(slowHintTimer);
        transcribeAbortRef.current = null;
        processingLockRef.current = false;
        setIsProcessing(false);
        if (isListeningRef.current) {
          voiceSession.setGated(false);
          setStatusMessage(UI_STRINGS[activeLangRef.current].listeningStartedPhrase);
        }
      }
    },
    [
      camera.isStreamActive,
      camera.permission,
      executePipelineResult,
      speakSafely,
      speech,
      vibrationEnabled,
      voiceSession,
    ],
  );

  handleUtteranceRef.current = handleUtterance;

  // Toggle primary voice session
  const handleToggleListening = useCallback(async () => {
    setUrgentAlert(null);
    if (voiceSession.isListening) {
      await handleStopListening(true);
      return;
    }

    speech.cancelSpeech();
    voiceSession.setGated(true);
    const res = await voiceSession.startListening();
    if (!res.ok) {
      const errMsg = res.error || "Microphone unavailable.";
      setUrgentAlert(errMsg);
      triggerHaptic(vibrationEnabled, 110);
      void speech.speakAsync(errMsg, activeLangRef.current);
      return;
    }

    isListeningRef.current = true;
    consecutiveBackendErrorsRef.current = 0;
    triggerHaptic(vibrationEnabled, 30);

    let alreadyOnboarded = false;
    try {
      alreadyOnboarded = localStorage.getItem(ONBOARDED_KEY) === "true";
      if (!alreadyOnboarded) {
        localStorage.setItem(ONBOARDED_KEY, "true");
      }
    } catch {
      alreadyOnboarded = true;
    }

    const lang = activeLangRef.current;
    const prompt = alreadyOnboarded
      ? UI_STRINGS[lang].listeningStartedPhrase
      : UI_STRINGS[lang].onboardingPhrase;

    await speakSafely(prompt, lang);
    if (isListeningRef.current) {
      setStatusMessage(UI_STRINGS[lang].listeningStartedPhrase);
    }
  }, [handleStopListening, speakSafely, speech, vibrationEnabled, voiceSession]);

  // Optional periodic auto-observation interval (only when user enables it in Settings)
  useEffect(() => {
    if (autoObserveSeconds <= 0 || sessionStatus !== "active") {
      return;
    }
    const timer = window.setInterval(() => {
      if (
        !processingLockRef.current &&
        !speech.isSpeaking &&
        !voiceSession.isCapturingUtterance &&
        !busyAction
      ) {
        void handleCheckAgain(activeLangRef.current, true);
      }
    }, autoObserveSeconds * 1000);
    return () => window.clearInterval(timer);
  }, [
    autoObserveSeconds,
    busyAction,
    handleCheckAgain,
    sessionStatus,
    speech.isSpeaking,
    voiceSession.isCapturingUtterance,
  ]);

  // Determine orb visual state cleanly
  let visualState: VoiceVisualState = "idle";
  if (urgentAlert || camera.cameraError || voiceSession.micError) {
    visualState = "error";
  } else if (speech.isSpeaking) {
    visualState = "speaking";
  } else if (isProcessing || busyAction) {
    visualState = "processing";
  } else if (sessionStatus === "paused" && !voiceSession.isListening) {
    visualState = "paused";
  } else if (voiceSession.isListening) {
    visualState = "listening";
  }

  const cameraLabel =
    camera.permission === "denied"
      ? "Denied"
      : camera.permission === "unavailable"
        ? "Unavailable"
        : sessionStatus === "paused"
          ? "Paused"
          : camera.isStreamActive
            ? "Active"
            : "Off";

  const micLabel =
    voiceSession.permission === "denied"
      ? "Denied"
      : voiceSession.permission === "unavailable"
        ? "Unavailable"
        : isProcessing
          ? "Processing"
          : voiceSession.isListening
            ? "Listening"
            : "Off";

  return (
    <div
      className={`saathi-shell ${highContrast ? "high-contrast" : ""}`}
      data-contrast={highContrast ? "high" : "standard"}
    >
      <a className="skip-link" href="#primary-voice-control">
        Skip to voice control
      </a>

      {/* Minimal Top Bar */}
      <header className="saathi-header">
        <div className="brand-block">
          <h1 className="brand-title">SAATHI</h1>
          <p className="brand-subtitle">Personal Awareness Companion</p>
        </div>

        <div className="header-right">
          <div className="activity-indicators" aria-label="Device activity status">
            <span
              className={`activity-pill ${
                camera.isStreamActive
                  ? "pill-active"
                  : camera.permission === "denied" || camera.permission === "unavailable"
                    ? "pill-error"
                    : "pill-idle"
              }`}
            >
              Cam: {cameraLabel}
            </span>
            <span
              className={`activity-pill ${
                voiceSession.isListening
                  ? "pill-active"
                  : voiceSession.permission === "denied" || voiceSession.permission === "unavailable"
                    ? "pill-error"
                    : "pill-idle"
              }`}
            >
              Mic: {micLabel}
            </span>
          </div>

          <button
            type="button"
            className="btn-settings"
            onClick={() => setSettingsOpen(true)}
            aria-label="Open SAATHI settings"
            aria-expanded={settingsOpen}
          >
            Settings
          </button>
        </div>
      </header>

      {/* Primary Voice-First Workspace */}
      <main className="voice-stage">
        <VoiceOrb
          visualState={visualState}
          awarenessActive={sessionStatus === "active"}
          audioLevels={voiceSession.audioLevels}
          rmsLevel={voiceSession.rmsLevel}
          reducedMotion={prefersReducedMotion}
        />

        {/* Accessible Status & Spoken Caption */}
        <div className="status-area">
          <p
            role="status"
            aria-live={speech.isSpeaking ? "off" : "polite"}
            className="interaction-status"
          >
            {busyAction || statusMessage}
          </p>

          {spokenCaption && spokenCaption !== (busyAction || statusMessage) && (
            <p className="spoken-caption">{spokenCaption}</p>
          )}

          {(urgentAlert || camera.cameraError || voiceSession.micError) && (
            <div role="alert" aria-live="assertive" className="error-notice">
              {urgentAlert || camera.cameraError || voiceSession.micError}
            </div>
          )}

          {!speech.voiceStatus.available && speech.voiceStatus.voicesLoaded && (
            <p className="voice-limit-note" role="status" aria-live="polite">
              {speech.voiceStatus.reason}
            </p>
          )}
        </div>

        {/* Single Primary Voice Toggle + Minimal Pause/Stop Controls */}
        <section id="primary-voice-control" className="primary-controls" aria-label="Voice and safety controls">
          <button
            type="button"
            className={`btn-voice-primary ${voiceSession.isListening ? "is-listening" : ""}`}
            onClick={handleToggleListening}
            aria-pressed={voiceSession.isListening}
          >
            {voiceSession.isListening ? "Stop Listening" : "Start Listening"}
          </button>

          <div className="secondary-controls">
            {sessionStatus === "active" && (
              <button
                type="button"
                className="btn-control btn-pause"
                onClick={() => void handlePauseAwareness()}
              >
                Pause Awareness
              </button>
            )}
            {sessionStatus === "paused" && (
              <button
                type="button"
                className="btn-control btn-resume"
                onClick={() => void handleResumeAwareness()}
              >
                Resume Awareness
              </button>
            )}
            <button
              type="button"
              className="btn-control btn-emergency-stop"
              onClick={() => void handleEmergencyStop()}
              aria-label="Emergency Stop: immediately stop camera and microphone"
            >
              Emergency Stop
            </button>
          </div>
        </section>

        {/* Live video element stays hidden from primary view unless Developer Mode is enabled */}
        <div className={debugMode ? "debug-video-wrap" : "sr-only"} aria-hidden={!debugMode}>
          <video
            ref={camera.videoRef}
            autoPlay
            playsInline
            muted
            aria-label="Developer camera preview"
            className="debug-video"
          />
        </div>

        <p className="safety-footnote">
          SAATHI assists situational awareness and does not replace a white cane, guide dog, or human judgment.
        </p>

        {debugMode && (
          <DeveloperPanel
            health={health}
            capabilities={capabilities}
            isOnline={isOnline}
            installedVoiceCount={speech.voices.length}
            voiceOutputReason={speech.voiceStatus.reason}
            voiceAvailable={speech.voiceStatus.available}
            sessionStatus={sessionStatus}
            transcription={transcription}
            obs1={obs1}
            obs2={obs2}
            comparison={comparison}
            askResponse={askResponse}
            quickQuestions={UI_STRINGS[activeLanguage].quickQuestions}
            traces={traces}
            onRunDebugTextCommand={(txt) => void handleRunDebugTextCommand(txt)}
            onManualCapture={(idx) => void handleManualCapture(idx)}
            onManualCompare={() => void handleCheckAgain(activeLanguage)}
            onManualAsk={(q) => void handleAsk(q)}
            onTestVoice={() => {
              const res = speech.testVoice();
              if (!res.ok) setUrgentAlert(res.message);
            }}
            busyAction={busyAction}
          />
        )}
      </main>

      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        highContrast={highContrast}
        onToggleHighContrast={setHighContrast}
        vibrationEnabled={vibrationEnabled}
        onToggleVibration={setVibrationEnabled}
        speechRate={speechRate}
        onChangeSpeechRate={setSpeechRate}
        autoObserveSeconds={autoObserveSeconds}
        onChangeAutoObserveSeconds={setAutoObserveSeconds}
        activeLanguage={activeLanguage}
        onChangeLanguage={(l) => void handleLanguageChange(l)}
        rememberLanguage={rememberLanguage}
        onToggleRememberLanguage={(next) => {
          setRememberLanguage(next);
          persistLanguage(activeLanguage, next);
        }}
        debugMode={debugMode}
        onToggleDebugMode={setDebugMode}
      />
    </div>
  );
}

export default App;
