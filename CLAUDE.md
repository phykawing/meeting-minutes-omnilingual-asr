# Cantonese Meeting Transcriber (OmniLingual-ASR)

## Overview
Transcribe Cantonese meeting recordings (MP3) to Traditional Chinese text using Meta's OmniLingual-ASR, then consolidate into formal HK-style meeting minutes via Claude.

## Project Structure
- `Dockerfile` / `docker-compose.yml` — Docker container with CUDA 12.8 + GPU passthrough
- `pyproject.toml` — Python dependencies (managed by uv)
- `transcribe.py` — ASR transcription (runs inside Docker)
- `clean_transcript.py` — Remove hallucinated repetitions from ASR output
- `format_minutes.py` — Post-processing: raw transcript to formal minutes (runs in Docker)
- `Agenda.txt` — Meeting agenda input
- `minutes.mp3` — Meeting audio input (~78 MB)
- `output/` — Generated transcripts and minutes

## Tech Stack
- **ASR**: Meta OmniLingual-ASR (`omniASR_LLM_Unlimited_300M_v2`)
- **Language**: `yue_Hant` (Cantonese, Traditional Chinese script)
- **Runtime**: Docker with NVIDIA GPU (RTX 2070 Super, 8GB VRAM)
- **Dependencies**: fairseq2 0.6, PyTorch 2.8.0, CUDA 12.8
- **Python**: 3.10 (via uv inside container)

## Commands

```bash
# Build
docker compose build

# Transcribe (default: 300M model, 20-min chunks)
docker compose run transcribe

# Clean hallucinated repetitions from transcript
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  omnilingual-transcribe python /app/data/clean_transcript.py \
  /app/data/output/transcript_raw.txt /app/data/output/transcript.txt

# Generate prompt for Claude WebUI
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  omnilingual-transcribe python /app/data/format_minutes.py \
  /app/data/output/transcript.txt --agenda /app/data/Agenda.txt \
  --mode prompt --output /app/data/output/prompt_for_webui.txt

# Format via Claude API (needs ANTHROPIC_API_KEY)
MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd)":/app/data \
  -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY \
  omnilingual-transcribe python /app/data/format_minutes.py \
  /app/data/output/transcript.txt --agenda /app/data/Agenda.txt --mode api
```

## Key Constraints
- fairseq2 requires Linux — Docker is mandatory on Windows
- fairseq2 wheels must come from Meta's custom index matching exact PyTorch + CUDA version
- Transcription runs at ~1x real-time speed
- Model weights are cached in `.cache/` directory (bind-mounted into container)
- **Do NOT use 1B model** — it hallucinates completely on Cantonese despite fitting in VRAM
- `uv run` fails on Windows (fairseq2 Linux-only) — run all scripts via Docker
- Git Bash: all docker commands need `MSYS_NO_PATHCONV=1` prefix
