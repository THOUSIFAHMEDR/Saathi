import type { CapabilitiesResponse } from "../types";

interface CapabilityPanelProps {
  capabilities: CapabilitiesResponse | null;
  isOnline: boolean;
  installedVoiceCount: number;
}

export function CapabilityPanel({
  capabilities,
  isOnline,
  installedVoiceCount,
}: CapabilityPanelProps) {
  if (!capabilities) {
    return (
      <section className="card" aria-labelledby="cap-heading">
        <h2 id="cap-heading">Capabilities, Languages &amp; Privacy</h2>
        <p className="muted">Connect to the local SAATHI backend to view language and model capabilities.</p>
      </section>
    );
  }

  return (
    <section className="card span-full" aria-labelledby="cap-heading">
      <div className="card-header-row">
        <h2 id="cap-heading">Capabilities, 22 Eighth Schedule Languages &amp; Privacy</h2>
        <span className={`badge ${isOnline ? "badge-info" : "badge-warn"}`}>
          Network: {isOnline ? "Online" : "Offline"}
        </span>
      </div>

      <div className="cap-grid">
        <div className="subcard">
          <h3>Works Offline (After Initial Model Download)</h3>
          <ul>
            {capabilities.offline_features.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
        <div className="subcard">
          <h3>Connectivity / Device-Dependent</h3>
          <ul>
            {capabilities.online_or_device_dependent_features.map((item) => (
              <li key={item}>{item}</li>
            ))}
            <li>Installed browser speech voices detected right now: {installedVoiceCount}</li>
          </ul>
        </div>
        <div className="subcard">
          <h3>Privacy &amp; Ephemeral Session Guarantees</h3>
          <ul>
            {capabilities.privacy_guarantees.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      </div>

      <details className="lang-details">
        <summary>
          View all {capabilities.eighth_schedule_count} Indian Eighth Schedule languages + English
          ({capabilities.demonstrable_languages.join(", ").toUpperCase()} verified for MVP)
        </summary>
        <div className="table-wrap">
          <table className="lang-table">
            <thead>
              <tr>
                <th scope="col">Language</th>
                <th scope="col">MVP Demo</th>
                <th scope="col">Speech Recognition (STT)</th>
                <th scope="col">Speech Output (TTS)</th>
                <th scope="col">Offline Ready</th>
              </tr>
            </thead>
            <tbody>
              {capabilities.languages.map((lang) => (
                <tr key={lang.code}>
                  <td>
                    <strong>{lang.name}</strong> ({lang.native_name}){" "}
                    <span className="muted">[{lang.code}]</span>
                  </td>
                  <td>
                    <span className={`badge ${lang.demonstrable ? "badge-ok" : "badge-neutral"}`}>
                      {lang.demonstrable ? "Verified" : "Not verified"}
                    </span>
                  </td>
                  <td>
                    <span
                      className={`badge ${
                        lang.speech_recognition.tier === "demonstrable"
                          ? "badge-ok"
                          : lang.speech_recognition.tier === "experimental"
                            ? "badge-warn"
                            : "badge-danger"
                      }`}
                    >
                      {lang.speech_recognition.tier}
                    </span>
                  </td>
                  <td>
                    {lang.speech_output.templates_available
                      ? `Templates ready (${lang.speech_output.bcp47_tags[0]})`
                      : "No SAATHI templates yet"}
                  </td>
                  <td>
                    {lang.offline_available.stt_offline_after_download &&
                    lang.offline_available.templates_available
                      ? "STT + Templates (TTS needs OS voice)"
                      : lang.offline_available.stt_offline_after_download
                        ? "STT experimental only"
                        : "Not offline-capable"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
