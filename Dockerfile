FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git \
    libsndfile1 ffmpeg \
    build-essential cmake ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:/root/.cargo/bin:${PATH}"

# Install Python 3.10 via uv and create venv
RUN uv python install 3.10
RUN uv venv /opt/venv --python 3.10
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Install PyTorch from PyPI (includes CUDA 12.8 support in default wheel)
RUN uv pip install torch==2.8.0 torchaudio==2.8.0

# Install fairseq2 from Meta's custom index (must match PyTorch + CUDA version exactly)
RUN uv pip install fairseq2 \
    --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cu128

# Install omnilingual-asr and remaining dependencies
RUN uv pip install omnilingual-asr soundfile numpy

# Copy application scripts
COPY transcribe.py /app/transcribe.py

# Environment — direct all caches to /app/.cache so Docker volume persists model weights
ENV PYTHONUNBUFFERED=1
ENV XDG_CACHE_HOME=/app/.cache
ENV HF_HOME=/app/.cache/huggingface
ENV TORCH_HOME=/app/.cache/torch

CMD ["python", "transcribe.py", \
     "--input", "/app/data/minutes.mp3", \
     "--output", "/app/data/output/transcript_raw.txt", \
     "--lang", "yue_Hant"]
