import { useCallback, useEffect, useRef, useState } from "react";
import type { PermissionStateStatus } from "../types";

export const WAVEFORM_BAR_COUNT = 24;
const TARGET_SAMPLE_RATE = 16000;
const PRE_ROLL_MS = 500;
const MIN_SPEECH_MS = 240;
const SILENCE_HOLD_MS = 850;
const MAX_UTTERANCE_MS = 12000;
const POST_SPEECH_COOLDOWN_MS = 650;
const MIN_ACTIVE_VOICE_FRAMES = 3;

export interface UtteranceMetadata {
  durationSec: number;
  sizeBytes: number;
  mimeType: string;
  utteranceEndedAt: number;
}

export interface VoiceSessionOptions {
  onUtteranceReady: (blob: Blob, filename: string, meta?: UtteranceMetadata) => void;
  reducedMotion?: boolean;
}

/** Resample float PCM from AudioContext sample rate to 16 kHz mono 16-bit WAV with anti-alias averaging. */
export function encodeWav16k(samples: Float32Array, inputRate: number): Blob {
  const sameRate = Math.abs(inputRate - TARGET_SAMPLE_RATE) < 1;
  const ratio = sameRate ? 1 : inputRate / TARGET_SAMPLE_RATE;
  const outputLength = sameRate
    ? Math.max(1, samples.length)
    : Math.max(1, Math.floor(samples.length / ratio));
  const buffer = new ArrayBuffer(44 + outputLength * 2);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + outputLength * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, TARGET_SAMPLE_RATE, true);
  view.setUint32(28, TARGET_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeString(36, "data");
  view.setUint32(40, outputLength * 2, true);

  let offset = 44;
  if (sameRate) {
    for (let i = 0; i < outputLength; i += 1) {
      const s = i < samples.length ? samples[i] : 0;
      const clamped = Math.max(-1, Math.min(1, s));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }
  } else if (ratio > 1.0) {
    // Low-pass triangular window over the decimation stride prevents sibilant frequency aliasing
    const radius = Math.max(1, ratio * 0.55);
    for (let i = 0; i < outputLength; i += 1) {
      const center = i * ratio;
      const start = Math.max(0, Math.floor(center - radius));
      const end = Math.min(samples.length - 1, Math.ceil(center + radius));
      let weightedSum = 0;
      let weightTotal = 0;
      for (let j = start; j <= end; j += 1) {
        const w = Math.max(0.05, 1 - Math.abs(j - center) / (radius + 0.5));
        weightedSum += samples[j] * w;
        weightTotal += w;
      }
      const sample = weightTotal > 0 ? weightedSum / weightTotal : 0;
      const clamped = Math.max(-1, Math.min(1, sample));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }
  } else {
    for (let i = 0; i < outputLength; i += 1) {
      const srcIdx = i * ratio;
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(samples.length - 1, idx0 + 1);
      const frac = srcIdx - idx0;
      const sample = samples[idx0] * (1 - frac) + samples[idx1] * frac;
      const clamped = Math.max(-1, Math.min(1, sample));
      view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
      offset += 2;
    }
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export function useVoiceSession({ onUtteranceReady, reducedMotion = false }: VoiceSessionOptions) {
  const hasWebAudio =
    typeof window !== "undefined" &&
    Boolean(window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext);
  const isSupported =
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia) &&
    (hasWebAudio || typeof MediaRecorder !== "undefined");

  const [permission, setPermission] = useState<PermissionStateStatus>(
    isSupported ? "prompt" : "unavailable",
  );
  const [isListening, setIsListening] = useState(false);
  const [isCapturingUtterance, setIsCapturingUtterance] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [audioLevels, setAudioLevels] = useState<number[]>(() =>
    new Array<number>(WAVEFORM_BAR_COUNT).fill(0),
  );
  const [rmsLevel, setRmsLevel] = useState(0);

  const onUtteranceRef = useRef(onUtteranceReady);
  onUtteranceRef.current = onUtteranceReady;

  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const fallbackChunksRef = useRef<Blob[]>([]);
  const rafRef = useRef<number | null>(null);

  // VAD & echo-gating state refs
  const gatedRef = useRef<boolean>(false);
  const cooldownUntilRef = useRef<number>(0);
  const isSpeakingUserRef = useRef<boolean>(false);
  const speechStartedAtRef = useRef<number>(0);
  const lastVoiceAtRef = useRef<number>(0);
  const noiseFloorRef = useRef<number>(0.004);
  const onsetFramesRef = useRef<number>(0);
  const activeVoiceFramesRef = useRef<number>(0);
  const preRollRef = useRef<Float32Array[]>([]);
  const preRollSamplesRef = useRef<number>(0);
  const speechChunksRef = useRef<Float32Array[]>([]);
  const speechSamplesRef = useRef<number>(0);

  const resetCaptureBuffers = useCallback(() => {
    isSpeakingUserRef.current = false;
    onsetFramesRef.current = 0;
    activeVoiceFramesRef.current = 0;
    preRollRef.current = [];
    preRollSamplesRef.current = 0;
    speechChunksRef.current = [];
    speechSamplesRef.current = 0;
    setIsCapturingUtterance(false);
  }, []);

  const setGated = useCallback(
    (gated: boolean) => {
      gatedRef.current = gated;
      if (gated) {
        resetCaptureBuffers();
        setRmsLevel(0);
        setAudioLevels(new Array<number>(WAVEFORM_BAR_COUNT).fill(0));
      } else {
        resetCaptureBuffers();
        cooldownUntilRef.current = Date.now() + POST_SPEECH_COOLDOWN_MS;
      }
    },
    [resetCaptureBuffers],
  );

  const flushUtterance = useCallback(
    (sampleRate: number) => {
      const chunks = speechChunksRef.current;
      const total = speechSamplesRef.current;
      const activeFrames = activeVoiceFramesRef.current;
      resetCaptureBuffers();
      if (
        !chunks.length ||
        activeFrames < MIN_ACTIVE_VOICE_FRAMES ||
        total < sampleRate * (MIN_SPEECH_MS / 1000)
      ) {
        return;
      }
      const merged = new Float32Array(total);
      let cursor = 0;
      for (const chunk of chunks) {
        merged.set(chunk, cursor);
        cursor += chunk.length;
      }
      const wavBlob = encodeWav16k(merged, sampleRate);
      onUtteranceRef.current(wavBlob, "utterance.wav", {
        durationSec: Number((total / sampleRate).toFixed(2)),
        sizeBytes: wavBlob.size,
        mimeType: wavBlob.type || "audio/wav",
        utteranceEndedAt: Date.now(),
      });
    },
    [resetCaptureBuffers],
  );

  const stopListening = useCallback(() => {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        // Ignore stop errors during cleanup
      }
    }
    mediaRecorderRef.current = null;
    fallbackChunksRef.current = [];

    if (processorRef.current) {
      processorRef.current.disconnect?.();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (analyserRef.current) {
      analyserRef.current.disconnect?.();
      analyserRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    resetCaptureBuffers();
    setIsListening(false);
    setRmsLevel(0);
    setAudioLevels(new Array<number>(WAVEFORM_BAR_COUNT).fill(0));
  }, [resetCaptureBuffers]);

  useEffect(() => {
    return () => {
      stopListening();
    };
  }, [stopListening]);

  const startWaveformLoop = useCallback(() => {
    const analyser = analyserRef.current;
    if (!analyser) return;

    const freqData = new Uint8Array(analyser.frequencyBinCount);
    const timeData = new Uint8Array(analyser.fftSize);
    let lastDrawAt = 0;

    const tick = (timestamp: number) => {
      if (!analyserRef.current) return;

      if (timestamp - lastDrawAt >= 50) {
        lastDrawAt = timestamp;
        if (gatedRef.current) {
          setRmsLevel((prev) => (prev === 0 ? prev : 0));
          setAudioLevels((prev) =>
            prev.some((v) => v > 0) ? new Array<number>(WAVEFORM_BAR_COUNT).fill(0) : prev,
          );
        } else {
          analyser.getByteFrequencyData(freqData);
          analyser.getByteTimeDomainData(timeData);

          let sumSq = 0;
          for (let i = 0; i < timeData.length; i += 1) {
            const norm = (timeData[i] - 128) / 128;
            sumSq += norm * norm;
          }
          const rms = Math.sqrt(sumSq / timeData.length);
          const scaledRms = Math.min(1, rms * 4.2);
          setRmsLevel((prev) => (Math.abs(prev - scaledRms) < 0.01 ? prev : scaledRms));

          if (!reducedMotion) {
            const usableBins = Math.min(freqData.length, 48);
            const step = Math.max(1, Math.floor(usableBins / WAVEFORM_BAR_COUNT));
            const bars: number[] = [];
            for (let b = 0; b < WAVEFORM_BAR_COUNT; b += 1) {
              const start = Math.min(usableBins - 1, b * step);
              let maxVal = 0;
              for (let k = start; k < Math.min(usableBins, start + step); k += 1) {
                if (freqData[k] > maxVal) maxVal = freqData[k];
              }
              bars.push(Number((maxVal / 255).toFixed(3)));
            }
            setAudioLevels(bars);
          }
        }
      }

      rafRef.current = window.requestAnimationFrame(tick);
    };

    rafRef.current = window.requestAnimationFrame(tick);
  }, [reducedMotion]);

  const startListening = useCallback(async (): Promise<{ ok: boolean; error?: string }> => {
    if (!isSupported) {
      const msg = "Microphone audio capture is unavailable in this browser.";
      setPermission("unavailable");
      setMicError(msg);
      return { ok: false, error: msg };
    }
    if (isListening) {
      return { ok: true };
    }

    setMicError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      streamRef.current = stream;
      setPermission("granted");

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;

      if (AudioCtx) {
        let ctx: AudioContext;
        try {
          ctx = new AudioCtx({ sampleRate: TARGET_SAMPLE_RATE });
        } catch {
          ctx = new AudioCtx();
        }
        if (ctx.state === "suspended") {
          await ctx.resume().catch(() => undefined);
        }
        audioCtxRef.current = ctx;
        noiseFloorRef.current = 0.004;

        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.78;
        analyserRef.current = analyser;

        const bufferSize = ctx.sampleRate >= 32000 ? 2048 : 1024;
        const processor = ctx.createScriptProcessor(bufferSize, 1, 1);
        processorRef.current = processor;

        // Connect through a zero-gain node so audio input is never played back through speakers
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;

        source.connect(analyser);
        analyser.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(ctx.destination);

        const maxPreRollSamples = Math.floor(ctx.sampleRate * (PRE_ROLL_MS / 1000));

        processor.onaudioprocess = (event: AudioProcessingEvent) => {
          const now = Date.now();
          if (gatedRef.current || now < cooldownUntilRef.current) {
            return;
          }

          const input = event.inputBuffer.getChannelData(0);
          const copy = new Float32Array(input.length);
          copy.set(input);

          let sumSq = 0;
          for (let i = 0; i < copy.length; i += 1) {
            sumSq += copy[i] * copy[i];
          }
          const rms = Math.sqrt(sumSq / copy.length);
          const threshold = Math.max(0.009, Math.min(0.025, noiseFloorRef.current * 2.2));

          if (!isSpeakingUserRef.current) {
            // Track rolling pre-speech buffer and adapt noise floor during silence
            preRollRef.current.push(copy);
            preRollSamplesRef.current += copy.length;
            while (preRollSamplesRef.current > maxPreRollSamples && preRollRef.current.length > 1) {
              const removed = preRollRef.current.shift();
              if (removed) preRollSamplesRef.current -= removed.length;
            }

            if (rms > threshold) {
              onsetFramesRef.current += 1;
              if (onsetFramesRef.current >= 2) {
                isSpeakingUserRef.current = true;
                setIsCapturingUtterance(true);
                speechStartedAtRef.current = now;
                lastVoiceAtRef.current = now;
                activeVoiceFramesRef.current = onsetFramesRef.current;
                speechChunksRef.current = [...preRollRef.current];
                speechSamplesRef.current = preRollSamplesRef.current;
                preRollRef.current = [];
                preRollSamplesRef.current = 0;
              }
            } else {
              onsetFramesRef.current = 0;
              noiseFloorRef.current = Math.min(
                0.012,
                Math.max(0.002, noiseFloorRef.current * 0.96 + rms * 0.04),
              );
            }
          } else {
            speechChunksRef.current.push(copy);
            speechSamplesRef.current += copy.length;

            if (rms > threshold * 0.65) {
              lastVoiceAtRef.current = now;
              activeVoiceFramesRef.current += 1;
            }

            const silenceDuration = now - lastVoiceAtRef.current;
            const totalDuration = now - speechStartedAtRef.current;
            if (silenceDuration >= SILENCE_HOLD_MS || totalDuration >= MAX_UTTERANCE_MS) {
              flushUtterance(ctx.sampleRate);
            }
          }
        };

        startWaveformLoop();
      } else if (typeof MediaRecorder !== "undefined") {
        // Fallback path for environments without Web Audio AudioContext (e.g. jsdom tests)
        const recorder = new MediaRecorder(stream);
        fallbackChunksRef.current = [];
        recorder.ondataavailable = (ev: BlobEvent) => {
          if (ev.data && ev.data.size > 0) {
            fallbackChunksRef.current.push(ev.data);
          }
        };
        recorder.onstop = () => {
          if (fallbackChunksRef.current.length > 0 && !gatedRef.current) {
            const blob = new Blob(fallbackChunksRef.current, {
              type: recorder.mimeType || "audio/webm",
            });
            fallbackChunksRef.current = [];
            if (blob.size > 0) {
              onUtteranceRef.current(blob, "speech.webm");
            }
          }
        };
        mediaRecorderRef.current = recorder;
        recorder.start(150);
      }

      setIsListening(true);
      return { ok: true };
    } catch (err) {
      stopListening();
      const domErr = err as DOMException;
      let msg: string;
      if (domErr?.name === "NotAllowedError" || domErr?.name === "PermissionDeniedError") {
        setPermission("denied");
        msg = "Microphone permission was denied. Please allow microphone access in your browser settings.";
      } else if (domErr?.name === "NotFoundError" || domErr?.name === "DevicesNotFoundError") {
        setPermission("unavailable");
        msg = "No microphone device was found on this device.";
      } else {
        msg = `Could not access microphone: ${domErr?.message || "Unknown error"}`;
      }
      setMicError(msg);
      return { ok: false, error: msg };
    }
  }, [flushUtterance, isListening, isSupported, startWaveformLoop, stopListening]);

  return {
    isSupported,
    permission,
    isListening,
    isCapturingUtterance,
    micError,
    audioLevels,
    rmsLevel,
    startListening,
    stopListening,
    setGated,
    clearMicError: () => setMicError(null),
  };
}
