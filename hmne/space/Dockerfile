FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR $HOME/app

# Lightweight deps first (cached layer)
COPY --chown=user requirements.txt ./
RUN pip install --user --no-cache-dir -r requirements.txt

# CUDA-enabled PyTorch (required for ZeroGPU to actually use the GPU)
RUN pip install --user --no-cache-dir \
    "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cu121

# Model inference deps + ZeroGPU support
RUN pip install --user --no-cache-dir \
    "transformers>=4.40.0" \
    "accelerate>=0.27.0" \
    "bitsandbytes>=0.43.0" \
    "spaces>=0.26.0"

COPY --chown=user hmne ./hmne

EXPOSE 8000
CMD ["uvicorn", "hmne.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
