# SAATHI — Voice-First Multilingual Situational Awareness Companion

SAATHI is a voice-first, multilingual AI accessibility companion for blind and visually impaired people in India. It pairs a minimal conversational voice interface with local computer vision (**Ultralytics YOLO11n + OpenCV**) and local multilingual speech recognition (**Faster-Whisper `base`, CPU INT8**), using the browser **Web Audio API** for real-time voice waveforms and automatic speech endpoint detection, and browser **Web Speech Synthesis** for spoken responses.

> **Safety & Scope Notice:** SAATHI provides object-level situational awareness and scene-change descriptions from a stationary camera. It does **not** replace a white cane, guide dog, mobility aid, or human judgment, and does not provide road-crossing or navigation safety instructions.

---

## Voice-First & Conversational AI Architecture

- **Minimal Main Screen:** SAATHI branding, compact `Cam` / `Mic` activity pills, a central real-time voice orb/waveform driven by `AudioContext` + `AnalyserNode`, concise interaction status, a single primary **Start Listening / Stop Listening** toggle, accessible **Pause / Resume Awareness**, **Emergency Stop**, and a discreet **Settings** button.
- **Continuous Utterance Loop:** Once listening starts, SAATHI detects speech onset and silence automatically (`600 ms` silence hold with pre-roll buffering and echo gating so SAATHI never transcribes its own speech), runs the spoken utterance, speaks the answer sentence-by-sentence, and resumes listening automatically.
- **Multilingual Semantic NLU & Context Manager (`backend/app/services/nlu.py`, `backend/app/services/reasoning.py`, `backend/app/services/session_store.py`):**
  - Uses local quantized ONNX **`paraphrase-multilingual-MiniLM-L12-v2` (INT8)** (~113 MB) to understand unseen paraphrases, natural conversational questions, and mixed-language inputs across **English, Hindi, and Kannada**.
  - Supports **per-utterance language detection** (never locked to the first command), Unicode script resolution for mixed-language speech (e.g. *"Chair ಇನ್ನೂ ಇದೆಯಾ?"*, *"कितने people हैं?"*), and automatic per-utterance TTS voice switching.
  - Maintains temporary in-memory conversational context (recent turns, previously referenced objects for pronoun resolution like *"Can you see a chair?"* -> *"Is it still there?"*, and clarification context for *"Explain that again"* / *"What do you mean?"*).
  - **Hybrid Reasoning:** Fast structured path handles commands, object counts, approximate left/center/right image positions, and scene comparisons; optional configurable `SAATHI_ADV_REASONING_*` provider handles complex queries only when explicitly enabled (disabled by default; local mode requires zero paid API keys).
- **Developer / Debug Mode (Off by Default):** Available inside **Settings** for inspecting backend health, raw camera preview, manual observation/comparison controls, voice output testing, and the 22 Eighth Schedule language capability table.

---

## Windows PowerShell Setup & Startup

### 1. Backend Setup (Python 3.12)

From `f:\R Thousif Ahmed\Projects\Saathi`:

```powershell
uv venv backend\.venv --python 3.12
uv pip install -r backend\requirements.txt --python backend\.venv\Scripts\python.exe
backend\.venv\Scripts\python.exe backend\smoke_test_models.py
```

### 2. Start Backend Server

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend Setup & Startup

In a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome or Edge.

---

## Running Automated Tests

```powershell
# Backend tests
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# AI model smoke test
cd ..
backend\.venv\Scripts\python.exe backend\smoke_test_models.py

# Frontend tests & production build
cd frontend
npm test
npm run build
```

---

## Privacy & Offline Architecture

- **Works offline after first model weight download:** YOLO11n object detection, Faster-Whisper multilingual transcription, scene comparison, and grounded follow-up Q&A.
- **Device/Browser dependent:** Spoken responses rely on Web Speech Synthesis voices installed on the user's OS/browser. When a compatible voice is missing, SAATHI reports the limitation honestly rather than faking playback.
- **Ephemeral processing:** Raw camera frames and audio clips are never stored permanently; temporary audio files are deleted immediately after inference, and session observations are cleared from memory on Stop Awareness or Emergency Stop.
