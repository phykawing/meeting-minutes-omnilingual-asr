# Cantonese Meeting Transcriber

Transcribe Cantonese meeting recordings to Traditional Chinese text using [Meta's OmniLingual-ASR](https://github.com/facebookresearch/omnilingual-asr), then consolidate into formal Hong Kong-style meeting minutes.

## Architecture

```
minutes.mp3 ──► OmniLingual-ASR ──► transcript_raw.txt ──► clean ──► Claude ──► 會議紀錄.txt
                 (Docker/GPU)          (raw transcript)              (API/WebUI)  (formal minutes)
```

## Prerequisites

- **Docker Desktop** with WSL 2 backend enabled
- **NVIDIA GPU drivers** installed on Windows host
- **NVIDIA GPU** with ≥4 GB VRAM (see [Model Options](#model-options))

### Verify GPU passthrough

```bash
docker run --gpus all nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04 nvidia-smi
```

If this fails, ensure:
1. Docker Desktop is using WSL 2 backend (Settings > General)
2. NVIDIA drivers are up to date
3. WSL 2 kernel is updated (`wsl --update`)

## Quick Start

### 1. Build the Docker image

```bash
docker compose build
```

### 2. Run transcription

```bash
docker compose run transcribe
```

This will:
- Load the `omniASR_LLM_Unlimited_300M_v2` model (~3 GB VRAM in bfloat16)
- Split audio into 20-minute chunks
- Transcribe `minutes.mp3` using Cantonese (`yue_Hant`) language code
- Output to `output/transcript_raw.txt`

First run downloads model weights (cached in `.cache/` directory for subsequent runs).
Transcription runs at approximately 0.7x real-time speed (~76 minutes for a ~108 minute recording).

### 3. Clean transcript

Remove hallucinated repetitions from the raw ASR output:
```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  omnilingual-transcribe python /app/data/clean_transcript.py \
  /app/data/output/transcript_raw.txt /app/data/output/transcript.txt
```

### 4. Generate formal meeting minutes

**Option A: Claude WebUI (no API key needed)**
```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  omnilingual-transcribe python /app/data/format_minutes.py \
  /app/data/output/transcript.txt --agenda /app/data/Agenda.txt \
  --mode prompt --output /app/data/output/prompt_for_webui.txt
```
This generates `output/prompt_for_webui.txt`. Copy-paste its contents into [Claude WebUI](https://claude.ai) to produce formal minutes.

**Option B: Claude API**
```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
  omnilingual-transcribe python /app/data/format_minutes.py \
  /app/data/output/transcript.txt --agenda /app/data/Agenda.txt --mode api
```
This calls Claude API directly and outputs `會議紀錄.txt`.

## Model Options

| Model | VRAM (bfloat16) | Speed | Quality |
|-------|-----------------|-------|---------|
| `omniASR_LLM_Unlimited_300M_v2` (default) | ~3 GB + ~1 GB inference | ~0.7x real-time | Good |
| `omniASR_LLM_Unlimited_1B_v2` | ~4.3 GB + ~1.3 GB inference | ~0.85x real-time | ⚠️ Hallucinates on Cantonese |

To try the 1B model (⚠️ known to hallucinate on Cantonese — not recommended):
```bash
docker compose run transcribe python transcribe.py \
  --model omniASR_LLM_Unlimited_1B_v2 \
  --chunk-minutes 10 --overlap-seconds 60 \
  --input /app/data/minutes.mp3 \
  --output /app/data/output/transcript_raw.txt
```

> **Note**: The 1B model fits on 8 GB GPUs (e.g., RTX 2070 Super) with bfloat16 precision and 10-minute chunks, but produces severe hallucination on Cantonese audio (repeated tokens, random scripts). Use the 300M model instead. Audio must be chunked to prevent hallucination from the autoregressive decoder.

## Project Structure

```
OmniLingual/
  CLAUDE.md              # Claude Code project docs
  README.md              # This file
  Dockerfile             # Container: CUDA 12.8 + Python 3.10 + uv
  docker-compose.yml     # GPU passthrough and volume config
  pyproject.toml         # Python dependencies
  transcribe.py          # ASR transcription with overlapping chunks (runs in Docker)
  clean_transcript.py    # Remove hallucinated repetitions from ASR output
  format_minutes.py      # Transcript → formal minutes via Claude (runs in Docker)
  Agenda.txt             # Meeting agenda (input)
  minutes.mp3            # Meeting audio (input)
  output/                # Generated files
    transcript_raw.txt   # Raw ASR output (with hallucination)
    transcript.txt       # Cleaned transcript
    prompt_for_webui.txt # Prompt for Claude WebUI
    會議紀錄.txt          # Formal meeting minutes
```

## Technical Details

### Dependency Chain

The critical dependency chain that must be version-matched:

```
omnilingual-asr
  └── fairseq2 >=0.5.2,<=0.6.0
        └── PyTorch 2.8.0 + CUDA 12.8
```

- **PyTorch**: installed from `https://download.pytorch.org/whl/cu128`
- **fairseq2**: installed from `https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cu128`
- **omnilingual-asr**: installed from PyPI

These are installed in separate Docker layers to ensure each resolves from the correct index.

### Why Docker?

`fairseq2` (the underlying toolkit for OmniLingual-ASR) only provides Linux x86_64 wheels. Docker with WSL 2 backend provides a Linux environment with GPU passthrough on Windows.

## Troubleshooting

### Out of memory (OOM)

If you see `torch.cuda.OutOfMemoryError`, try these in order:

1. Use smaller chunks: `--chunk-minutes 5`
2. Use float16: `--dtype float16`
3. Use the smaller model: `--model omniASR_LLM_Unlimited_300M_v2`

```bash
docker compose run transcribe python transcribe.py \
  --model omniASR_LLM_Unlimited_300M_v2 \
  --chunk-minutes 5 \
  --input /app/data/minutes.mp3 \
  --output /app/data/output/transcript_raw.txt
```

### Docker build fails on fairseq2

Ensure the CUDA version in the base image matches the fairseq2 wheel index. The current setup uses CUDA 12.8 throughout.

### GPU not detected in container

Run `nvidia-smi` inside the container to verify:
```bash
docker compose run transcribe nvidia-smi
```

If it fails, check Docker Desktop GPU settings and driver version.
