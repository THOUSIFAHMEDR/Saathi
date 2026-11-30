FROM python:3.12-slim

# Prevent writing .pyc files and enable unbuffered output for real-time logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PORT=8000 \
    HOST=0.0.0.0 \
    SAATHI_DEVICE=cpu \
    SAATHI_YOLO_DEVICE=cpu \
    HF_HOME=/app/.model_cache/hf \
    TORCH_HOME=/app/.model_cache/torch \
    YOLO_CONFIG_DIR=/app/.model_cache/ultralytics \
    MPLCONFIGDIR=/app/.model_cache/matplotlib

# Install runtime system packages:
# - git: needed for git-based dependencies (clip from github)
# - ffmpeg: needed for audio decoding via faster-whisper / av
# - curl: needed for container healthchecks
# - libgl1 & libglib2.0-0: needed for OpenCV and headless graphics
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source code
COPY . .

# Ensure cache directories exist with full write access
RUN mkdir -p /app/.model_cache /app/eval_dataset

EXPOSE 8000

# Health check to ensure FastAPI is responding
HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Start FastAPI server on port 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
