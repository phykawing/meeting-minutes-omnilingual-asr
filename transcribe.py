"""
Transcribe Cantonese meeting audio using Meta's OmniLingual-ASR.

Usage:
    python transcribe.py --input minutes.mp3 --output output/transcript_raw.txt --lang yue_Hant
    python transcribe.py --model omniASR_LLM_Unlimited_300M_v2 --chunk-minutes 20
    python transcribe.py --model omniASR_LLM_Unlimited_1B_v2 --chunk-minutes 10 --overlap-seconds 60
"""

import argparse
import glob
import os
import subprocess
import sys
import time


def check_gpu():
    """Print GPU info and verify availability."""
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. Falling back to CPU (will be very slow).")
        return

    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    vram_free = torch.cuda.mem_get_info(0)[0] / (1024**3)
    print(f"GPU: {gpu_name}")
    print(f"VRAM: {vram_free:.1f} GB free / {vram_total:.1f} GB total")


def vram_report(label: str = ""):
    """Print current VRAM usage."""
    import torch

    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated(0) / (1024**3)
    reserved = torch.cuda.memory_reserved(0) / (1024**3)
    free = torch.cuda.mem_get_info(0)[0] / (1024**3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    prefix = f"[{label}] " if label else ""
    print(f"  {prefix}VRAM: {allocated:.1f} GB allocated, {reserved:.1f} GB reserved, {free:.1f} GB free / {total:.1f} GB total")


def ensure_wav(input_path: str) -> str:
    """Convert audio to WAV if needed (libsndfile doesn't support MP3)."""
    if input_path.lower().endswith(".wav"):
        return input_path

    wav_path = os.path.splitext(input_path)[0] + ".wav"
    print(f"\nConverting to WAV: {input_path} -> {wav_path}")
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", wav_path],
        check=True,
    )
    print(f"Conversion complete: {os.path.getsize(wav_path) / (1024**2):.1f} MB")
    return wav_path


def get_audio_duration(path: str) -> float:
    """Get audio duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def fmt_time(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def split_audio(wav_path: str, chunk_seconds: int, overlap_seconds: int,
                output_dir: str) -> list:
    """Split WAV file into overlapping chunks using ffmpeg.

    Returns list of (chunk_path, start_sec, end_sec) tuples.
    """
    os.makedirs(output_dir, exist_ok=True)
    duration = get_audio_duration(wav_path)
    step = chunk_seconds - overlap_seconds  # effective advance per chunk

    chunks = []
    start = 0.0
    i = 0
    while start < duration:
        end = min(start + chunk_seconds, duration)
        length = end - start
        chunk_path = os.path.join(output_dir, f"chunk_{i:03d}.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path,
             "-ss", str(start), "-t", str(length),
             "-ar", "16000", "-ac", "1", chunk_path],
            check=True, capture_output=True,
        )
        chunk_dur = get_audio_duration(chunk_path)
        chunks.append((chunk_path, start, end))
        overlap_note = ""
        if i > 0 and overlap_seconds > 0:
            overlap_note = f" (overlap: {overlap_seconds}s)"
        print(f"  Chunk {i+1}: {fmt_time(start)}-{fmt_time(end)} ({chunk_dur:.0f}s){overlap_note}")
        start += step
        i += 1

    return chunks


def transcribe(input_path: str, output_path: str, lang: str, model_card: str,
               chunk_minutes: int = 10, overlap_seconds: int = 60,
               dtype_str: str = "bfloat16"):
    """Run ASR transcription with overlapping chunks."""
    import torch
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    # Parse dtype
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map.get(dtype_str, torch.bfloat16)

    audio_path = ensure_wav(input_path)

    print(f"\nLoading model: {model_card} (dtype={dtype_str})")
    start_load = time.time()

    try:
        pipeline = ASRInferencePipeline(model_card=model_card, dtype=dtype)
    except torch.cuda.OutOfMemoryError:
        print(f"\nERROR: Out of GPU memory loading model '{model_card}'.")
        print("Try a smaller model or float16 dtype:")
        print("  python transcribe.py --model omniASR_LLM_Unlimited_300M_v2 ...")
        print("  python transcribe.py --dtype float16 ...")
        sys.exit(1)

    print(f"Model loaded in {time.time() - start_load:.1f}s")
    vram_report("after model load")

    # Determine audio files to process
    if chunk_minutes > 0:
        duration = get_audio_duration(audio_path)
        print(f"\nAudio duration: {duration/60:.1f} minutes")
        print(f"Splitting into {chunk_minutes}-minute chunks with {overlap_seconds}s overlap...")
        chunk_dir = os.path.join(os.path.dirname(audio_path) or ".", "chunks")
        chunk_info = split_audio(audio_path, chunk_minutes * 60, overlap_seconds, chunk_dir)
        print(f"Created {len(chunk_info)} chunks")
    else:
        duration = get_audio_duration(audio_path)
        chunk_info = [(audio_path, 0.0, duration)]

    print(f"\nTranscribing: {len(chunk_info)} file(s)")
    print(f"Language: {lang}")
    print("This may take a while (roughly real-time speed for LLM models)...")

    start_transcribe = time.time()
    all_results = []  # list of (text, start_sec, end_sec)

    for idx, (af, start_sec, end_sec) in enumerate(chunk_info):
        chunk_start = time.time()
        n = len(chunk_info)
        label = f"[{idx+1}/{n}]" if n > 1 else ""
        print(f"\n{label} Transcribing: {fmt_time(start_sec)}-{fmt_time(end_sec)}")

        try:
            transcriptions = pipeline.transcribe(
                [af],
                lang=[lang],
                batch_size=1,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"\nERROR: Out of GPU memory during transcription with model '{model_card}'.")
            print("Try a smaller model, smaller chunks, or float16:")
            print("  python transcribe.py --model omniASR_LLM_Unlimited_300M_v2 ...")
            print("  python transcribe.py --chunk-minutes 5 ...")
            print("  python transcribe.py --dtype float16 ...")
            sys.exit(1)

        chunk_elapsed = time.time() - chunk_start
        text = str(transcriptions[0]) if isinstance(transcriptions, list) else str(transcriptions)
        all_results.append((text, start_sec, end_sec))
        print(f"{label} Done in {chunk_elapsed/60:.1f}m, {len(text)} chars")
        vram_report(f"after chunk {idx+1}")

    elapsed = time.time() - start_transcribe
    print(f"\nAll transcription completed in {elapsed / 60:.1f} minutes")

    # Write output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# OmniLingual-ASR Transcription\n")
        f.write(f"# Model: {model_card}\n")
        f.write(f"# Audio: {os.path.basename(input_path)}\n")
        f.write(f"# Language: {lang}\n")
        f.write(f"# Dtype: {dtype_str}\n")
        f.write(f"# Processing time: {elapsed / 60:.1f} minutes\n")
        if chunk_minutes > 0:
            f.write(f"# Chunks: {len(chunk_info)} x {chunk_minutes} min, {overlap_seconds}s overlap\n")
        f.write(f"#\n\n")

        for i, (text, start_sec, end_sec) in enumerate(all_results):
            if len(chunk_info) > 1:
                f.write(f"\n--- [{fmt_time(start_sec)} - {fmt_time(end_sec)}] ---\n\n")
            f.write(text)
            f.write("\n")

    print(f"Output saved to: {output_path}")
    print(f"Output size: {os.path.getsize(output_path):,} bytes")

    # Clean up chunk files
    if chunk_minutes > 0:
        chunk_dir = os.path.join(os.path.dirname(audio_path) or ".", "chunks")
        for cf in glob.glob(os.path.join(chunk_dir, "chunk_*.wav")):
            os.remove(cf)
        try:
            os.rmdir(chunk_dir)
        except OSError:
            pass
        print("Cleaned up chunk files")


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio with OmniLingual-ASR")
    parser.add_argument("--input", default="/app/data/minutes.mp3",
                        help="Input audio file path")
    parser.add_argument("--output", default="/app/data/output/transcript_raw.txt",
                        help="Output transcript file path")
    parser.add_argument("--lang", default="yue_Hant",
                        help="Language code (default: yue_Hant for Cantonese Traditional)")
    parser.add_argument("--model", default="omniASR_LLM_Unlimited_300M_v2",
                        help="Model card name (default: omniASR_LLM_Unlimited_300M_v2)")
    parser.add_argument("--chunk-minutes", type=int, default=20,
                        help="Split audio into chunks of this many minutes (0=no chunking, default=20)")
    parser.add_argument("--overlap-seconds", type=int, default=60,
                        help="Overlap between consecutive chunks in seconds (default=60)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"],
                        help="Model precision (default: bfloat16)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    check_gpu()
    transcribe(args.input, args.output, args.lang, args.model,
               args.chunk_minutes, args.overlap_seconds, args.dtype)


if __name__ == "__main__":
    main()
