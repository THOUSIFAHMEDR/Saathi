import { useCallback, useEffect, useRef, useState } from "react";
import type { SupportedLanguage } from "../types";
import { UI_STRINGS, toSupportedLanguage } from "../i18n/uiStrings";

const LANG_TAG_PRIORITY: Record<string, string[]> = {
  en: ["en-in", "en-us", "en-gb", "en"],
  hi: ["hi-in", "hi"],
  kn: ["kn-in", "kn"],
};

export function splitIntoSpokenSentences(text: string): string[] {
  const parts = text
    .split(/(?<=[.!?।])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return parts.length > 0 ? parts : [text.trim()];
}

export interface VoiceMatchResult {
  voice: SpeechSynthesisVoice | null;
  available: boolean;
  isFallback?: boolean;
  browserSupported: boolean;
  voicesLoaded: boolean;
  reason: string;
}

export function findCompatibleVoice(
  voices: SpeechSynthesisVoice[],
  languageCode: string,
): SpeechSynthesisVoice | null {
  const base = languageCode.toLowerCase().split("-")[0];
  const priorities = LANG_TAG_PRIORITY[base] ?? [base];

  for (const tag of priorities) {
    const exact = voices.find((v) => v.lang.toLowerCase() === tag);
    if (exact) return exact;
  }
  for (const tag of priorities) {
    const prefix = voices.find((v) => v.lang.toLowerCase().startsWith(tag));
    if (prefix) return prefix;
  }
  return null;
}

export function findCompatibleVoiceWithFallback(
  voices: SpeechSynthesisVoice[],
  languageCode: string,
): { voice: SpeechSynthesisVoice | null; isFallback: boolean; fallbackReason?: string } {
  const direct = findCompatibleVoice(voices, languageCode);
  if (direct) {
    return { voice: direct, isFallback: false };
  }

  // Cascade fallback: blind users must never experience total silence when an Indian language
  // voice is missing from Windows/device. Fall back gracefully to regional/English voices.
  const fallbackOrder = languageCode.startsWith("kn")
    ? ["hi-in", "hi", "en-in", "en-us", "en-gb", "en"]
    : languageCode.startsWith("hi")
    ? ["en-in", "en-us", "en-gb", "en"]
    : ["en-in", "en-us", "en-gb", "en"];

  for (const tag of fallbackOrder) {
    const candidate = voices.find(
      (v) => v.lang.toLowerCase() === tag || v.lang.toLowerCase().startsWith(tag),
    );
    if (candidate) {
      return {
        voice: candidate,
        isFallback: true,
        fallbackReason: `Using ${candidate.name} (${candidate.lang}) as fallback for ${languageCode}`,
      };
    }
  }

  if (voices.length > 0) {
    const defaultVoice = voices.find((v) => v.default) || voices[0];
    return {
      voice: defaultVoice,
      isFallback: true,
      fallbackReason: `Using default voice ${defaultVoice.name} (${defaultVoice.lang}) as fallback`,
    };
  }

  return { voice: null, isFallback: false };
}

export function resolveSpokenTextForVoice(
  text: string,
  targetLang: SupportedLanguage,
  voice: SpeechSynthesisVoice,
  fallbackEnglishText?: string,
): string {
  const vLang = voice.lang.toLowerCase();
  const isIndicVoice = vLang.startsWith("kn") || vLang.startsWith("hi");
  const isEnglishVoice = vLang.startsWith("en");
  const hasIndicChars = /[\u0900-\u097F\u0C80-\u0CFF]/.test(text);

  // If the voice natively supports Indic or the text contains no Indic script, speak directly
  if (isIndicVoice || !hasIndicChars || !isEnglishVoice) {
    return text;
  }

  // An English voice is being asked to speak Indic script.
  // Never pronounce Kannada/Hindi Unicode characters through an English acoustic model.
  if (fallbackEnglishText && fallbackEnglishText.trim()) {
    return fallbackEnglishText.trim();
  }

  // Check known UI strings for localized template counterpart
  const normLang = toSupportedLanguage(targetLang);
  const targetStrings = (UI_STRINGS[normLang] ?? UI_STRINGS.en) as unknown as Record<string, unknown>;
  const enStrings = UI_STRINGS.en as unknown as Record<string, unknown>;
  for (const [key, val] of Object.entries(targetStrings)) {
    if (typeof val === "string" && val.trim() === text.trim() && typeof enStrings[key] === "string") {
      return enStrings[key] as string;
    }
  }

  return text;
}

export function useSpeechOutput(activeLanguage: string, speechRate = 0.96) {
  const browserSupported =
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof SpeechSynthesisUtterance !== "undefined";

  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>(() =>
    browserSupported ? window.speechSynthesis.getVoices() : [],
  );
  const [voicesLoaded, setVoicesLoaded] = useState<boolean>(
    () => browserSupported && window.speechSynthesis.getVoices().length > 0,
  );
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [lastSpokenText, setLastSpokenText] = useState("");
  const activeResolveRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (!browserSupported) return;
    const synth = window.speechSynthesis;

    const refreshVoices = () => {
      const list = synth.getVoices();
      setVoices(list);
      setVoicesLoaded(true);
    };

    refreshVoices();
    synth.addEventListener?.("voiceschanged", refreshVoices);
    const timer = window.setTimeout(refreshVoices, 500);

    return () => {
      synth.removeEventListener?.("voiceschanged", refreshVoices);
      window.clearTimeout(timer);
    };
  }, [browserSupported]);

  const { voice: matchedVoice, isFallback: activeIsFallback } = browserSupported
    ? findCompatibleVoiceWithFallback(voices, activeLanguage)
    : { voice: null, isFallback: false };

  const langMeta = UI_STRINGS[toSupportedLanguage(activeLanguage)];

  let voiceStatus: VoiceMatchResult;
  if (!browserSupported) {
    voiceStatus = {
      voice: null,
      available: false,
      browserSupported: false,
      voicesLoaded: true,
      reason: "Web Speech Synthesis API is not supported in this browser.",
    };
  } else if (matchedVoice) {
    voiceStatus = {
      voice: matchedVoice,
      available: !activeIsFallback,
      isFallback: activeIsFallback,
      browserSupported: true,
      voicesLoaded,
      reason: activeIsFallback
        ? `No compatible ${langMeta.languageName} voice is installed on this device/browser. Speaking using fallback voice: ${matchedVoice.name} (${matchedVoice.lang}).`
        : `Using device voice: ${matchedVoice.name} (${matchedVoice.lang}).`,
    };
  } else if (!voicesLoaded && voices.length === 0) {
    voiceStatus = {
      voice: null,
      available: false,
      browserSupported: true,
      voicesLoaded: false,
      reason: "Waiting for browser speech voices to load...",
    };
  } else {
    voiceStatus = {
      voice: null,
      available: false,
      browserSupported: true,
      voicesLoaded: true,
      reason: `No speech synthesis voices are available on this device.`,
    };
  }

  const cancelSpeech = useCallback(() => {
    if (!browserSupported) return;
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
    if (activeResolveRef.current) {
      activeResolveRef.current();
      activeResolveRef.current = null;
    }
  }, [browserSupported]);

  const speakAsync = useCallback(
    (
      text: string,
      overrideLang?: string,
      rateOverride?: number,
      fallbackEnglishText?: string,
    ): Promise<boolean> => {
      const targetLang = toSupportedLanguage(overrideLang ?? activeLanguage);
      setLastSpokenText(text);

      if (!browserSupported || !text.trim()) {
        return Promise.resolve(false);
      }

      const synth = window.speechSynthesis;
      synth.cancel();
      if (activeResolveRef.current) {
        activeResolveRef.current();
        activeResolveRef.current = null;
      }

      const currentVoices = synth.getVoices().length > 0 ? synth.getVoices() : voices;
      const { voice } = findCompatibleVoiceWithFallback(currentVoices, targetLang);

      if (!voice) {
        setIsSpeaking(false);
        return Promise.resolve(false);
      }

      const resolvedSpokenText = resolveSpokenTextForVoice(
        text,
        targetLang,
        voice,
        fallbackEnglishText,
      );

      return new Promise<boolean>((resolve) => {
        const sentences = splitIntoSpokenSentences(resolvedSpokenText);
        let settled = false;

        const finish = (ok: boolean) => {
          if (settled) return;
          settled = true;
          window.clearTimeout(safetyTimer);
          setIsSpeaking(false);
          activeResolveRef.current = null;
          resolve(ok);
        };

        const safetyTimer = window.setTimeout(() => finish(true), Math.max(4500, text.length * 145));
        activeResolveRef.current = () => finish(false);

        sentences.forEach((sentence, idx) => {
          const utterance = new SpeechSynthesisUtterance(sentence);
          utterance.voice = voice;
          utterance.lang = voice.lang;
          utterance.rate = rateOverride ?? speechRate;
          utterance.pitch = 1.0;

          if (idx === 0) {
            utterance.onstart = () => setIsSpeaking(true);
          }
          if (idx === sentences.length - 1) {
            utterance.onend = () => finish(true);
            utterance.onerror = () => finish(false);
          } else {
            utterance.onerror = () => finish(false);
          }

          synth.speak(utterance);
        });

        if (synth.speaking === false && synth.pending === false) {
          window.setTimeout(() => {
            if (!settled && synth.speaking === false && synth.pending === false) {
              finish(true);
            }
          }, 80);
        }
      });
    },
    [activeLanguage, browserSupported, speechRate, voices],
  );

  const speak = useCallback(
    (text: string, overrideLang?: string, fallbackEnglishText?: string): boolean => {
      const targetLang = toSupportedLanguage(overrideLang ?? activeLanguage);
      const currentVoices =
        browserSupported && window.speechSynthesis.getVoices().length > 0
          ? window.speechSynthesis.getVoices()
          : voices;
      const available = browserSupported && Boolean(findCompatibleVoice(currentVoices, targetLang));
      void speakAsync(text, overrideLang, undefined, fallbackEnglishText);
      return available;
    },
    [activeLanguage, browserSupported, speakAsync, voices],
  );

  const testVoice = useCallback((): { ok: boolean; message: string } => {
    const langKey = toSupportedLanguage(activeLanguage);
    const phrase = UI_STRINGS[langKey].voiceTestPhrase;
    const spoken = speak(phrase, langKey);
    if (!spoken) {
      return {
        ok: false,
        message: voiceStatus.reason,
      };
    }
    return {
      ok: true,
      message: `Playing voice test in ${UI_STRINGS[langKey].languageName}.`,
    };
  }, [activeLanguage, speak, voiceStatus.reason]);

  const getVoiceInfoForLang = useCallback(
    (langCode: string) => {
      const currentVoices =
        browserSupported && window.speechSynthesis.getVoices().length > 0
          ? window.speechSynthesis.getVoices()
          : voices;
      const { voice: v, isFallback } = browserSupported
        ? findCompatibleVoiceWithFallback(currentVoices, langCode)
        : { voice: null, isFallback: false };
      return {
        available: Boolean(v),
        voiceName: v
          ? isFallback
            ? `${v.name} (${v.lang} fallback)`
            : v.name
          : "None installed",
        voiceLang: v ? v.lang : toSupportedLanguage(langCode),
      };
    },
    [browserSupported, voices],
  );

  return {
    voices,
    voiceStatus,
    isSpeaking,
    lastSpokenText,
    speak,
    speakAsync,
    cancelSpeech,
    testVoice,
    getVoiceInfoForLang,
  };
}
