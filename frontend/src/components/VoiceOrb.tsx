import { useEffect, useState } from "react";
import { WAVEFORM_BAR_COUNT } from "../hooks/useVoiceSession";
import type { VoiceVisualState } from "../types";

interface VoiceOrbProps {
  visualState: VoiceVisualState;
  awarenessActive: boolean;
  audioLevels: number[];
  rmsLevel: number;
  reducedMotion: boolean;
}

const STATE_LABEL: Record<VoiceVisualState, string> = {
  idle: "Ready",
  listening: "Listening",
  processing: "Thinking",
  speaking: "Speaking",
  paused: "Paused",
  error: "Attention needed",
};

export function VoiceOrb({
  visualState,
  awarenessActive,
  audioLevels,
  rmsLevel,
  reducedMotion,
}: VoiceOrbProps) {
  const [speakPhase, setSpeakPhase] = useState(0);

  // State-based deterministic animation while Web Speech synthesis is speaking
  // (Web Speech API does not expose audio PCM samples)
  useEffect(() => {
    if (visualState !== "speaking" || reducedMotion) {
      setSpeakPhase(0);
      return;
    }
    const id = window.setInterval(() => {
      setSpeakPhase((prev) => (prev + 0.55) % (Math.PI * 2));
    }, 75);
    return () => window.clearInterval(id);
  }, [reducedMotion, visualState]);

  const orbScale =
    !reducedMotion && visualState === "listening"
      ? 1 + Math.min(0.12, rmsLevel * 0.14)
      : 1;

  return (
    <div className="orb-stage" aria-hidden="true">
      <div
        className={`orb-halo ${awarenessActive ? "orb-halo-active" : ""} orb-state-${visualState}`}
      >
        <div
          className={`orb-core orb-core-${visualState}`}
          style={{ transform: `scale(${orbScale.toFixed(3)})` }}
        >
          {visualState === "processing" && <div className="orb-spinner" />}

          <div className="waveform-bars">
            {Array.from({ length: WAVEFORM_BAR_COUNT }).map((_, index) => {
              let heightPct = 18;

              if (visualState === "listening") {
                const level = audioLevels[index] ?? 0;
                heightPct = Math.round(16 + level * 78);
              } else if (visualState === "speaking") {
                if (reducedMotion) {
                  heightPct = 42;
                } else {
                  const wave =
                    0.5 +
                    0.5 *
                      Math.sin(speakPhase + index * 0.45) *
                      Math.cos(speakPhase * 0.5 + index * 0.2);
                  heightPct = Math.round(22 + wave * 64);
                }
              } else if (visualState === "processing") {
                heightPct = 28;
              } else if (visualState === "error") {
                heightPct = 22;
              } else if (visualState === "paused") {
                heightPct = 14;
              } else {
                // Idle gentle symmetric curve
                const centerDist = Math.abs(index - (WAVEFORM_BAR_COUNT - 1) / 2);
                heightPct = Math.round(28 - centerDist * 1.1);
              }

              return (
                <span
                  key={index}
                  className="waveform-bar"
                  style={{ height: `${Math.max(12, Math.min(94, heightPct))}%` }}
                />
              );
            })}
          </div>
        </div>
      </div>

      <span className="orb-state-pill">
        {STATE_LABEL[visualState]}
        {awarenessActive ? " • Awareness On" : ""}
      </span>
    </div>
  );
}
