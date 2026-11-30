import type {
  AskResponse,
  CapabilitiesResponse,
  ComparisonResult,
  HealthResponse,
  ObservationResult,
  SessionStateResponse,
  TranscriptionResult,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export class ApiHttpError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
  }
}

export function isServerOrNetworkError(err: unknown): boolean {
  if (err instanceof ApiHttpError) {
    return err.status >= 500;
  }
  if (err instanceof TypeError) {
    return true;
  }
  return false;
}

async function handleJsonResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const errData = (await resp.json()) as { detail?: unknown };
      if (errData?.detail !== undefined && errData?.detail !== null) {
        if (typeof errData.detail === "string") {
          detail = errData.detail;
        } else if (Array.isArray(errData.detail)) {
          detail = errData.detail
            .map((item) => {
              if (typeof item === "string") return item;
              if (item && typeof item === "object" && "msg" in item) {
                const msg = String((item as { msg: unknown }).msg);
                const locArr = (item as { loc?: unknown[] }).loc;
                const loc = Array.isArray(locArr) ? locArr.slice(1).join(".") : "";
                return loc ? `${loc}: ${msg}` : msg;
              }
              return JSON.stringify(item);
            })
            .join("; ");
        } else if (typeof errData.detail === "object") {
          detail = JSON.stringify(errData.detail);
        } else {
          detail = String(errData.detail);
        }
      }
    } catch {
      // Ignore non-JSON error body
    }
    throw new ApiHttpError(detail, resp.status);
  }
  return (await resp.json()) as T;
}

export const saathiApi = {
  async getHealth(): Promise<HealthResponse> {
    const resp = await fetch(`${API_BASE}/api/health`);
    return handleJsonResponse<HealthResponse>(resp);
  },

  async getCapabilities(): Promise<CapabilitiesResponse> {
    const resp = await fetch(`${API_BASE}/api/capabilities`);
    return handleJsonResponse<CapabilitiesResponse>(resp);
  },

  async startSession(sessionId = "default", language?: string): Promise<SessionStateResponse> {
    const resp = await fetch(`${API_BASE}/api/session/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, language }),
    });
    return handleJsonResponse<SessionStateResponse>(resp);
  },

  async pauseSession(sessionId = "default"): Promise<SessionStateResponse> {
    const resp = await fetch(`${API_BASE}/api/session/pause`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    return handleJsonResponse<SessionStateResponse>(resp);
  },

  async resumeSession(sessionId = "default"): Promise<SessionStateResponse> {
    const resp = await fetch(`${API_BASE}/api/session/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    return handleJsonResponse<SessionStateResponse>(resp);
  },

  async stopSession(sessionId = "default"): Promise<SessionStateResponse> {
    const resp = await fetch(`${API_BASE}/api/session/stop`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    return handleJsonResponse<SessionStateResponse>(resp);
  },

  async setLanguage(language: string, sessionId = "default"): Promise<SessionStateResponse> {
    const resp = await fetch(`${API_BASE}/api/session/language`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, language }),
    });
    return handleJsonResponse<SessionStateResponse>(resp);
  },

  async transcribeAudio(
    blob: Blob,
    filename: string,
    sessionId = "default",
    signal?: AbortSignal,
  ): Promise<TranscriptionResult> {
    const form = new FormData();
    form.append("audio", blob, filename);
    form.append("session_id", sessionId);
    const resp = await fetch(`${API_BASE}/api/transcribe`, {
      method: "POST",
      body: form,
      signal,
    });
    return handleJsonResponse<TranscriptionResult>(resp);
  },

  async sendObservation(
    imageBlob: Blob,
    observationIndex: 1 | 2,
    language: string,
    sessionId = "default",
    promotePrevious = false,
  ): Promise<ObservationResult> {
    const form = new FormData();
    form.append("image", imageBlob, `observation_${observationIndex}.jpg`);
    form.append("observation_index", String(observationIndex));
    form.append("session_id", sessionId);
    form.append("language", language);
    form.append("promote_previous", String(promotePrevious));
    const resp = await fetch(`${API_BASE}/api/observations`, {
      method: "POST",
      body: form,
    });
    return handleJsonResponse<ObservationResult>(resp);
  },

  async compareViews(language: string, sessionId = "default"): Promise<ComparisonResult> {
    const resp = await fetch(`${API_BASE}/api/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, language }),
    });
    return handleJsonResponse<ComparisonResult>(resp);
  },

  async askQuestion(
    question: string,
    language?: string,
    sessionId = "default",
  ): Promise<AskResponse> {
    const resp = await fetch(`${API_BASE}/api/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, language, session_id: sessionId }),
    });
    return handleJsonResponse<AskResponse>(resp);
  },

  async debugEvaluateText(
    text: string,
    language?: string,
    sessionId = "default",
  ): Promise<TranscriptionResult> {
    const resp = await fetch(`${API_BASE}/api/debug/text-intent`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, language, session_id: sessionId }),
    });
    return handleJsonResponse<TranscriptionResult>(resp);
  },
};
