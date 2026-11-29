import type { SupportedLanguage } from "../types";

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  highContrast: boolean;
  onToggleHighContrast: (next: boolean) => void;
  vibrationEnabled: boolean;
  onToggleVibration: (next: boolean) => void;
  speechRate: number;
  onChangeSpeechRate: (rate: number) => void;
  autoObserveSeconds: number;
  onChangeAutoObserveSeconds: (seconds: number) => void;
  activeLanguage: SupportedLanguage;
  onChangeLanguage: (lang: SupportedLanguage) => void;
  rememberLanguage: boolean;
  onToggleRememberLanguage: (next: boolean) => void;
  debugMode: boolean;
  onToggleDebugMode: (next: boolean) => void;
}

export function SettingsModal({
  isOpen,
  onClose,
  highContrast,
  onToggleHighContrast,
  vibrationEnabled,
  onToggleVibration,
  speechRate,
  onChangeSpeechRate,
  autoObserveSeconds,
  onChangeAutoObserveSeconds,
  activeLanguage,
  onChangeLanguage,
  rememberLanguage,
  onToggleRememberLanguage,
  debugMode,
  onToggleDebugMode,
}: SettingsModalProps) {
  if (!isOpen) return null;

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-title"
    >
      <div className="modal-sheet">
        <div className="modal-header">
          <h2 id="settings-title">SAATHI Settings</h2>
          <button
            type="button"
            className="btn-icon"
            onClick={onClose}
            aria-label="Close settings"
          >
            Close
          </button>
        </div>

        <div className="settings-list">
          <label className="setting-toggle">
            <span>
              <strong>High-Contrast Mode</strong>
              <small>Extra-strong contrast and borders (also via voice: &ldquo;High contrast&rdquo;)</small>
            </span>
            <input
              type="checkbox"
              checked={highContrast}
              onChange={(e) => onToggleHighContrast(e.target.checked)}
            />
          </label>

          <label className="setting-toggle">
            <span>
              <strong>Vibration Feedback</strong>
              <small>Gentle haptic pulse when listening, capturing, or stopping (where supported)</small>
            </span>
            <input
              type="checkbox"
              checked={vibrationEnabled}
              onChange={(e) => onToggleVibration(e.target.checked)}
            />
          </label>

          <div className="setting-field">
            <label htmlFor="setting-speech-rate">
              <strong>Speech Speed</strong>
            </label>
            <select
              id="setting-speech-rate"
              value={speechRate < 0.85 ? "slow" : "normal"}
              onChange={(e) => onChangeSpeechRate(e.target.value === "slow" ? 0.76 : 0.96)}
            >
              <option value="normal">Normal (0.96x)</option>
              <option value="slow">Slow (0.76x)</option>
            </select>
          </div>

          <div className="setting-field">
            <label htmlFor="setting-auto-observe">
              <strong>Automatic Observation Interval</strong>
            </label>
            <select
              id="setting-auto-observe"
              value={String(autoObserveSeconds)}
              onChange={(e) => onChangeAutoObserveSeconds(Number(e.target.value))}
            >
              <option value="0">Off (Voice-triggered only)</option>
              <option value="15">Every 15 seconds (when awareness is active)</option>
              <option value="30">Every 30 seconds (when awareness is active)</option>
            </select>
          </div>

          <div className="setting-field">
            <label htmlFor="setting-language">
              <strong>Preferred Language (Auto-detected from speech)</strong>
            </label>
            <select
              id="setting-language"
              value={activeLanguage}
              onChange={(e) => onChangeLanguage(e.target.value as SupportedLanguage)}
            >
              <option value="en">English (en)</option>
              <option value="hi">Hindi / हिन्दी (hi)</option>
              <option value="kn">Kannada / ಕನ್ನಡ (kn)</option>
            </select>
          </div>

          <label className="setting-toggle">
            <span>
              <strong>Remember Language Locally</strong>
              <small>Keep your spoken or selected language preference in this browser</small>
            </span>
            <input
              type="checkbox"
              checked={rememberLanguage}
              onChange={(e) => onToggleRememberLanguage(e.target.checked)}
            />
          </label>

          <hr className="settings-divider" />

          <label className="setting-toggle">
            <span>
              <strong>Developer / Debug Mode</strong>
              <small>Show camera preview, backend health, manual capture controls, and language table</small>
            </span>
            <input
              type="checkbox"
              checked={debugMode}
              onChange={(e) => onToggleDebugMode(e.target.checked)}
            />
          </label>
        </div>
      </div>
    </div>
  );
}
