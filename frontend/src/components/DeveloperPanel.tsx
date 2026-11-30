import { FormEvent, useState } from "react";
import { CapabilityPanel } from "./CapabilityPanel";
import type {
  AskResponse,
  CapabilitiesResponse,
  ComparisonResult,
  DiagnosticTrace,
  HealthResponse,
  ObservationResult,
  SessionStatus,
  TranscriptionResult,
} from "../types";

interface DeveloperPanelProps {
  health: HealthResponse | null;
  capabilities: CapabilitiesResponse | null;
  isOnline: boolean;
  installedVoiceCount: number;
  voiceOutputReason: string;
  voiceAvailable: boolean;
  sessionStatus: SessionStatus;
  transcription: TranscriptionResult | null;
  obs1: ObservationResult | null;
  obs2: ObservationResult | null;
  comparison: ComparisonResult | null;
  askResponse: AskResponse | null;
  quickQuestions: string[];
  traces: DiagnosticTrace[];
  onRunDebugTextCommand: (text: string) => void;
  onManualCapture: (index: 1 | 2) => void;
  onManualCompare: () => void;
  onManualAsk: (question: string) => void;
  onTestVoice: () => void;
  busyAction: string | null;
}

export function DeveloperPanel({
  health,
  capabilities,
  isOnline,
  installedVoiceCount,
  voiceOutputReason,
  voiceAvailable,
  sessionStatus,
  transcription,
  obs1,
  obs2,
  comparison,
  askResponse,
  quickQuestions,
  traces,
  onRunDebugTextCommand,
  onManualCapture,
  onManualCompare,
  onManualAsk,
  onTestVoice,
  busyAction,
}: DeveloperPanelProps) {
  const [questionInput, setQuestionInput] = useState("");
  const [debugCommandInput, setDebugCommandInput] = useState("");
  const [copyStatus, setCopyStatus] = useState<string | null>(null);

  const latestTrace = traces[0] ?? null;

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!questionInput.trim()) return;
    onManualAsk(questionInput);
    setQuestionInput("");
  };

  const handleDebugCommandSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!debugCommandInput.trim()) return;
    onRunDebugTextCommand(debugCommandInput);
    setDebugCommandInput("");
  };

  const handleCopyTrace = async () => {
    if (!traces.length) return;
    const payload = JSON.stringify(traces, null, 2);
    try {
      await navigator.clipboard.writeText(payload);
      setCopyStatus("Copied diagnostic trace JSON!");
    } catch {
      setCopyStatus("Clipboard copy blocked by browser; select text below.");
    }
    window.setTimeout(() => setCopyStatus(null), 3000);
  };

  return (
    <aside className="dev-drawer" aria-label="Developer and Debug Mode">
      <div className="dev-header">
        <h2>Developer / Debug Mode</h2>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
          <span className="badge badge-info">
            Backend: {health ? `${health.status} (${health.models.active_device.toUpperCase()})` : "checking"}
          </span>
          {health?.models?.adv_reasoning_status === "key_not_set" && (
            <span className="badge badge-warning" title="Local offline features work without keys. Only optional remote LLM is disabled.">
              Optional Remote Reasoning: Key not set
            </span>
          )}
          <span className="badge badge-muted" title={health?.server_started_at ? `Started: ${health.server_started_at}` : undefined}>
            {health?.build_id || `v${health?.version || "0.2.0"}-${health?.git_commit || "latest"}`}
          </span>
        </div>
      </div>

      {/* Developer-only Text Pipeline Tester */}
      <section className="dev-card">
        <h3>Direct Text-to-Pipeline Tester (Bypasses Microphone STT)</h3>
        <p className="meta-line">
          Sends text through the exact same NLU, intent dispatch, camera observation, reasoning, and TTS pipeline used by spoken commands.
        </p>
        <div className="quick-chips" style={{ marginBottom: "0.5rem" }}>
          {[
            "Capture again",
            "ok, start awareness",
            "Look again",
            "Scan again",
            "Take another look",
            "Check my surroundings",
            "Can you look once more?",
            "Tell me what is here",
            "Has anything changed?",
            "What is on my left?",
            "Anything else?",
            "ನನ್ನ ಸುತ್ತಮುತ್ತ ಏನಿದೆ?",
            "मेरे आसपास कितने लोग हैं?",
            "Chair ಇನ್ನೂ ಇದೆಯಾ?",
            "Stop everything",
          ].map((sample) => (
            <button
              key={sample}
              type="button"
              className="btn-dev-chip"
              onClick={() => onRunDebugTextCommand(sample)}
              disabled={Boolean(busyAction)}
            >
              {sample}
            </button>
          ))}
        </div>
        <form className="qa-form" onSubmit={handleDebugCommandSubmit}>
          <label htmlFor="dev-cmd-input" className="sr-only">
            Direct text command
          </label>
          <input
            id="dev-cmd-input"
            type="text"
            value={debugCommandInput}
            onChange={(e) => setDebugCommandInput(e.target.value)}
            placeholder="Type any utterance e.g. Start awareness..."
          />
          <button type="submit" className="btn-dev" disabled={Boolean(busyAction)}>
            Run Through Pipeline
          </button>
        </form>
      </section>

      {/* Per-Interaction Diagnostic Trace */}
      <section className="dev-card">
        <div className="card-header-row">
          <h3>Interaction Diagnostics ({traces.length} recorded)</h3>
          <div className="button-row">
            <button
              type="button"
              className="btn-dev"
              onClick={() => void handleCopyTrace()}
              disabled={!traces.length}
            >
              Copy Diagnostic Trace
            </button>
            {copyStatus && <span className="meta-line">{copyStatus}</span>}
          </div>
        </div>

        {latestTrace ? (
          <div className="table-wrap">
            <table className="lang-table">
              <tbody>
                <tr><th>Build / Commit</th><td><code>{latestTrace.build_id ?? `v${latestTrace.app_version ?? "0.2.0"}-${latestTrace.git_commit ?? "unknown"}`}</code></td></tr>
                <tr><th>Interaction ID</th><td><code>{latestTrace.interaction_id}</code> ({latestTrace.input_source})</td></tr>
                <tr><th>Session ID</th><td><code>{latestTrace.session_id}</code></td></tr>
                <tr><th>Audio Duration / Format / Size</th><td>{latestTrace.audio_duration_s ?? "N/A"}s | {latestTrace.audio_format ?? "N/A"} | {latestTrace.audio_size_bytes ?? "N/A"} bytes</td></tr>
                <tr><th>Raw Transcription</th><td>{latestTrace.raw_transcription || "(empty)"}</td></tr>
                <tr><th>Normalized Transcription</th><td>{latestTrace.normalized_transcription || "(empty)"}</td></tr>
                <tr><th>Detected Language &amp; Confidence</th><td><code>{latestTrace.detected_language}</code> ({latestTrace.language_confidence !== null ? `${Math.round(latestTrace.language_confidence * 100)}%` : "N/A"}) via <em>{latestTrace.language_selection_reason ?? "unknown"}</em></td></tr>
                <tr><th>Whisper vs Transcript Language</th><td>Whisper: <code>{latestTrace.whisper_language ?? "N/A"}</code> ({latestTrace.whisper_confidence !== undefined && latestTrace.whisper_confidence !== null ? `${Math.round(latestTrace.whisper_confidence * 100)}%` : "N/A"}) | Transcript: <code>{latestTrace.transcript_language ?? "N/A"}</code></td></tr>
                <tr><th>Language Retry Status</th><td>{latestTrace.retry_attempted ? `Attempted: ${latestTrace.retry_target_language} (Accepted: ${String(latestTrace.retry_accepted)})` : "None (fast pass - no retry needed)"}</td></tr>
                <tr><th>Session Language Tracking</th><td>Before: <code>{latestTrace.session_language_before ?? "N/A"}</code> &rarr; After: <code>{latestTrace.session_language_after ?? "N/A"}</code> (Response: <code>{latestTrace.response_language ?? "N/A"}</code>)</td></tr>
                <tr><th>Predicted Intent &amp; Confidence</th><td><code>{latestTrace.predicted_intent}</code> / <code>{latestTrace.semantic_intent}</code> ({latestTrace.semantic_confidence ?? "N/A"}, {latestTrace.nlu_method})</td></tr>
                <tr><th>Extracted Objects / Coreference</th><td>{latestTrace.extracted_objects.length ? latestTrace.extracted_objects.join(", ") : "None"} (coref: {String(latestTrace.used_coreference)})</td></tr>
                <tr><th>Selected Frontend Action</th><td><code>{latestTrace.selected_action}</code></td></tr>
                <tr><th>Camera Status</th><td>{latestTrace.camera_status}</td></tr>
                <tr><th>Observation Availability</th><td>{latestTrace.observation_availability}</td></tr>
                <tr><th>API Response Status</th><td>{latestTrace.api_status}</td></tr>
                <tr><th>Generated Response Text</th><td>{latestTrace.generated_response || "(none)"}</td></tr>
                <tr>
                  <th>TTS Language &amp; Voice</th>
                  <td>
                    <code>{latestTrace.tts_language}</code> | {latestTrace.tts_voice}
                    {latestTrace.tts_voice.toLowerCase().includes("fallback") && (
                      <span className="badge badge-warn" style={{ marginLeft: "0.5rem", fontSize: "0.75rem" }}>
                        OS Voice Missing (Fallback Active)
                      </span>
                    )}
                  </td>
                </tr>
                <tr><th>Error Details</th><td className={latestTrace.error_details ? "text-warn" : ""}>{latestTrace.error_details || "None"}</td></tr>
                <tr><th>Stage Timings (ms)</th><td><code>{JSON.stringify(latestTrace.stage_timings_ms)}</code></td></tr>
                <tr><th>Total Response Latency</th><td><strong>{latestTrace.total_latency_ms} ms</strong></td></tr>
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">Speak or run a text command to capture a diagnostic trace.</p>
        )}
      </section>

      <div className="dev-grid">
        <section className="dev-card">
          <h3>Manual Observation &amp; Voice Tools</h3>
          <p className="meta-line">
            Voice Output:{" "}
            <strong className={voiceAvailable ? "text-ok" : "text-warn"}>
              {voiceOutputReason}
            </strong>
          </p>
          <div className="button-row">
            <button
              type="button"
              className="btn-dev"
              onClick={() => onManualCapture(1)}
              disabled={sessionStatus !== "active" || Boolean(busyAction)}
            >
              Capture Baseline (1)
            </button>
            <button
              type="button"
              className="btn-dev"
              onClick={() => onManualCapture(2)}
              disabled={sessionStatus !== "active" || !obs1 || Boolean(busyAction)}
            >
              Capture Fresh (2) &amp; Compare
            </button>
            <button
              type="button"
              className="btn-dev"
              onClick={onManualCompare}
              disabled={!obs1 || !obs2 || Boolean(busyAction)}
            >
              Re-compare
            </button>
            <button type="button" className="btn-dev" onClick={onTestVoice}>
              Test Voice Output
            </button>
          </div>
        </section>

        <section className="dev-card">
          <h3>Last Transcription &amp; Intent</h3>
          {transcription ? (
            <>
              <p>
                &ldquo;{transcription.text}&rdquo; ({transcription.detected_language_name},{" "}
                {Math.round(transcription.language_confidence * 100)}%, {transcription.duration_seconds}s)
              </p>
              <p className="meta-line">
                Command: <code>{transcription.recognized_command}</code> | Active:{" "}
                <code>{transcription.active_language}</code>
              </p>
            </>
          ) : (
            <p className="muted">No speech transcribed yet.</p>
          )}
        </section>

        <section className="dev-card">
          <h3>Observation Baseline (1) &amp; Latest (2)</h3>
          <p>
            <strong>Obs 1:</strong> {obs1 ? obs1.spoken_summary : "None"}
          </p>
          <p>
            <strong>Obs 2:</strong> {obs2 ? obs2.spoken_summary : "None"}
          </p>
          {comparison && (
            <p>
              <strong>Comparison ({comparison.reliability}, sim {comparison.scene_similarity_score.toFixed(2)}):</strong>{" "}
              {comparison.spoken_summary}
            </p>
          )}
        </section>

        <section className="dev-card">
          <h3>Manual Follow-Up Q&amp;A</h3>
          <div className="quick-chips">
            {quickQuestions.map((q) => (
              <button
                key={q}
                type="button"
                className="btn-dev-chip"
                onClick={() => onManualAsk(q)}
                disabled={Boolean(busyAction)}
              >
                {q}
              </button>
            ))}
          </div>
          <form className="qa-form" onSubmit={handleSubmit}>
            <label htmlFor="dev-qa-input" className="sr-only">
              Manual question
            </label>
            <input
              id="dev-qa-input"
              type="text"
              value={questionInput}
              onChange={(e) => setQuestionInput(e.target.value)}
              placeholder="Ask a grounded question..."
            />
            <button type="submit" className="btn-dev" disabled={Boolean(busyAction)}>
              Ask
            </button>
          </form>
          {askResponse && (
            <p className="meta-line">
              <strong>A ({askResponse.referenced_observation}):</strong> {askResponse.answer}
            </p>
          )}
        </section>
      </div>

      <CapabilityPanel
        capabilities={capabilities}
        isOnline={isOnline}
        installedVoiceCount={installedVoiceCount}
      />
    </aside>
  );
}
