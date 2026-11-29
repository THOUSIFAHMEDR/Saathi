import { useCallback, useEffect, useRef, useState } from "react";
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
  const fallbackNoticeShownRef = useRef<Set<string>>(new Set());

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

  const matchedVoice = browserSupported
    ? findCompatibleVoice(voices, activeLanguage)
    : null;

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
      available: true,
      browserSupported: true,
      voicesLoaded,
      reason: `Using device voice: ${matchedVoice.name} (${matchedVoice.lang}).`,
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
      reason: `No compatible ${langMeta.languageName} voice is installed on this device/browser.`,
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
    (text: string, overrideLang?: string, rateOverride?: number): Promise<boolean> => {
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
      const voice = findCompatibleVoice(currentVoices, targetLang);

      if (!voice) {
        setIsSpeaking(false);
        // Honest fallback: if target voice is unavailable, inform the user once via English voice if installed
        const fallbackVoice = targetLang !== "en" ? findCompatibleVoice(currentVoices, "en") : null;
        if (fallbackVoice && !fallbackNoticeShownRef.current.has(targetLang)) {
          fallbackNoticeShownRef.current.add(targetLang);
          const langLabel = UI_STRINGS[targetLang].languageName;
          return new Promise<boolean>((resolve) => {
            const notice = new SpeechSynthesisUtterance(
              `No compatible ${langLabel} voice is installed on this device. Showing response on screen.`,
            );
            notice.voice = fallbackVoice;
            notice.lang = fallbackVoice.lang;
            notice.rate = rateOverride ?? speechRate;
            activeResolveRef.current = () => resolve(false);
            notice.onstart = () => setIsSpeaking(true);
            notice.onend = () => {
              setIsSpeaking(false);
              activeResolveRef.current = null;
              resolve(false);
            };
            notice.onerror = () => {
              setIsSpeaking(false);
              activeResolveRef.current = null;
              resolve(false);
            };
            synth.speak(notice);
          });
        }
        return Promise.resolve(false);
      }

      return new Promise<boolean>((resolve) => {
        const sentences = splitIntoSpokenSentences(text);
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
    (text: string, overrideLang?: string): boolean => {
      const targetLang = toSupportedLanguage(overrideLang ?? activeLanguage);
      const currentVoices =
        browserSupported && window.speechSynthesis.getVoices().length > 0
          ? window.speechSynthesis.getVoices()
          : voices;
      const available = browserSupported && Boolean(findCompatibleVoice(currentVoices, targetLang));
      void speakAsync(text, overrideLang);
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
      const v = browserSupported ? findCompatibleVoice(currentVoices, langCode) : null;
      return {
        available: Boolean(v),
        voiceName: v ? v.name : "None installed",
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
