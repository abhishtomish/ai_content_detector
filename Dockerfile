# AI Content Detector — OpenEnv Environment
# HuggingFace Spaces deployment (port 7860)
#
# Build:  docker build -t ai-content-detector .
# Run:    docker run -p 7860:7860 \
#           -e API_BASE_URL=https://api-inference.huggingface.co/v1 \
#           -e MODEL_NAME=meta-llama/Llama-3-8b-Instruct \
#           -e HF_TOKEN=hf_... \
#           ai-content-detector

FROM python:3.11-slim

WORKDIR /app

# ffmpeg is required by imageio[ffmpeg] for video support
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download HC3 dataset at build time for faster cold start
# (comment out to keep image smaller; dataset downloads on first request)
RUN python -c "from dataset import load_samples; \
    load_samples('easy'); load_samples('medium'); load_samples('hard')" \
    || echo 'Dataset pre-load skipped (no internet at build time)'

# Run as non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

ENV PRELOAD=1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
