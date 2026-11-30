# SAATHI — Voice-First Multilingual Situational Awareness Companion

SAATHI is a voice-first, multilingual AI accessibility companion for blind and visually impaired people in India. It pairs a minimal conversational voice interface with local computer vision (**Ultralytics YOLO26s + YOLOE-26n**) and local multilingual speech recognition (**Faster-Whisper `base`, CPU INT8**), using the browser **Web Audio API** for real-time voice waveforms and automatic speech endpoint detection, and browser **Web Speech Synthesis** for natural spoken responses across **English, Hindi, and Kannada**.

> **Safety & Scope Notice:** SAATHI provides object-level situational awareness and scene-change descriptions from a stationary camera. It does **not** replace a white cane, guide dog, mobility aid, or human judgment, and does not provide road-crossing or navigation safety instructions.

---

## Quickstart with Docker Compose (Recommended)

SAATHI is designed to run cleanly using Docker Compose without requiring any GPU, CUDA, or paid API keys. All required AI models use CPU-optimized quantized formats and download automatically on first launch into persistent Docker volumes.

### 1. Start Application

From the repository root:

```bash
docker compose up --build
```

*(or run in background with `docker compose up --build -d`)*

> **Note on Environment Variables:**
> No working API keys or `.env` file are needed to run SAATHI. All settings have safe, offline, CPU-compatible defaults. If no `.env` file exists, the application starts immediately with zero configuration. An example file `.env.example` is provided for reference or customization.

### 2. Access the Application

- **Frontend User Interface:** [`http://localhost:5173`](http://localhost:5173) (Open in Chrome, Edge, or Firefox)
- **Backend API & Swagger Docs:** [`http://localhost:8000/docs`](http://localhost:8000/docs)
- **Backend Health Endpoint:** [`http://localhost:8000/api/health`](http://localhost:8000/api/health)

### 3. Check Container Status & Logs

```bash
# Check container status
docker compose ps

# View backend and frontend logs
docker compose logs -f

# Verify backend health directly
curl http://localhost:8000/api/health
```

### 4. Stop Application

```bash
docker compose down
```

---

## Docker Architecture & Persistence

- **Frontend Container (`saathi-frontend`):**
  - High-performance, lightweight Nginx container listening on port `5173`.
  - Automatically proxies `/api/` calls to the backend container (`http://backend:8000/api/`) over the internal bridge network (`saathi-network`).
  - Loads immediately in `< 100 ms`.
- **Backend Container (`saathi-backend`):**
  - Python 3.12 FastAPI service listening on port `8000`.
  - Non-blocking startup: FastAPI binds and responds to `/api/health` immediately. Preloading of AI models executes in a background worker thread.
  - CPU-compatible inference: Uses Faster-Whisper INT8 and YOLO CPU inference by default. No NVIDIA GPU or CUDA drivers are required.
- **Camera & Microphone Access:**
  - Preserved entirely through the user's browser via the HTML5 `getUserMedia` and Web Audio API. Docker containers require zero host hardware camera/mic access.
- **Model Cache Persistence:**
  - AI model weights (Objects365 YOLO, Faster-Whisper, and ONNX MiniLM) are stored in persistent Docker volumes (`saathi_model_cache` and `saathi_hf_cache`). They download once on initial run and persist across container restarts.

---

## Voice-First & Conversational AI Architecture

- **Minimal Main Screen:** SAATHI branding, compact `Cam` / `Mic` activity pills, a central real-time voice orb/waveform driven by `AudioContext` + `AnalyserNode`, concise interaction status, a single primary **Start Listening / Stop Listening** toggle, accessible **Pause / Resume Awareness**, **Emergency Stop**, and a discreet **Settings** button.
- **Continuous Utterance Loop:** Once listening starts, SAATHI detects speech onset and silence automatically (`600 ms` silence hold with pre-roll buffering and echo gating so SAATHI never transcribes its own speech), processes the spoken utterance, speaks the answer sentence-by-sentence, and resumes listening automatically.
- **Multilingual Semantic NLU & Context Manager (`backend/app/services/nlu.py`, `backend/app/services/reasoning.py`, `backend/app/services/session_store.py`):**
  - Uses local quantized ONNX **`paraphrase-multilingual-MiniLM-L12-v2` (INT8)** (~113 MB) to understand unseen paraphrases, natural conversational questions, and mixed-language inputs across **English, Hindi, and Kannada**.
  - Supports **multi-signal language classification** (combining Unicode script evidence, transcript lexicon analysis, and acoustic probabilities) to prevent false classification of Indian-accented English as Hindi.
  - Supports **per-utterance language detection** (never locked to the first command), Unicode script resolution for mixed-language speech (e.g. *"Chair ಇನ್ನೂ ಇದೆಯಾ?"*, *"कितने people हैं?"*), and automatic per-utterance TTS voice switching.
  - Maintains temporary in-memory conversational context (recent turns, previously referenced objects for pronoun resolution like *"Can you see a chair?"* -> *"Is it still there?"*, and clarification context for *"Explain that again"* / *"What do you mean?"*).
  - **Hybrid Reasoning:** Fast structured path handles commands, object counts, approximate left/center/right image positions, and scene comparisons; optional configurable `SAATHI_ADV_REASONING_*` provider handles complex queries only when explicitly enabled (disabled by default; local mode requires zero paid API keys). If enabled without an API key, it displays "Key not set" while the rest of the app continues working.
- **Developer / Debug Mode (Off by Default):** Available inside **Settings** for inspecting backend health, raw camera preview, manual observation/comparison controls, voice output testing, and the 22 Eighth Schedule language capability table.

---

## Local Development (Without Docker)

### 1. Backend Setup (Python 3.12)

```powershell
uv venv backend\.venv --python 3.12
uv pip install -r backend\requirements.txt --python backend\.venv\Scripts\python.exe
```

Start the backend server:

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup (Node.js 20+)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Running Automated Tests

```powershell
# Run all 59 backend tests
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Run AI model smoke test
cd ..
backend\.venv\Scripts\python.exe backend\smoke_test_models.py

# Run frontend tests & production build
cd frontend
npm test
npm run build
```

---

## Privacy & Offline Architecture

- **Works offline after first model weight download:** YOLO object detection, Faster-Whisper multilingual transcription, scene comparison, and grounded follow-up Q&A.
- **Device/Browser dependent:** Spoken responses rely on Web Speech Synthesis voices installed on the user's OS/browser. When a compatible voice is missing, SAATHI reports the limitation honestly rather than faking playback.
- **Ephemeral processing:** Raw camera frames and audio clips are never stored permanently; temporary audio files are deleted immediately after inference, and session observations are cleared from memory on Stop Awareness or Emergency Stop.
