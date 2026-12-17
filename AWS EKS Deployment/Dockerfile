# =============================================================================
# THIN CODE-ONLY DOCKERFILE — ZERO MODEL WEIGHTS BAKED INTO THE IMAGE!
# =============================================================================
# Transformer / LLM weights live in Amazon S3 (or EFS / S3 CSI) and are mounted
# into `/models` at runtime by Kubernetes. This keeps ECR pushes & Pod pulls fast
# and lets you update model checkpoints without rebuilding application code.
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# 1. Install CPU-only PyTorch (much smaller than default CUDA build) + dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      torch \
    && pip install --no-cache-dir -r requirements.txt

# 2. Copy ONLY application code (NO weights / NO .pkl / NO .safetensors!)
COPY app.py .

# 3. Run as non-root user (Kubernetes security best practice)
RUN useradd --create-home appuser && mkdir -p /models && chown -R appuser:appuser /app /models
USER appuser

ENV MODEL_ID="google/flan-t5-small" \
    MODEL_TASK="seq2seq" \
    MODEL_DIR="/models"

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
