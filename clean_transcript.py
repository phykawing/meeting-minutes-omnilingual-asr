"""
Clean repetitive hallucination from ASR transcript.

The LLM-based model sometimes degenerates into repetitive token patterns
(e.g., "then then then...", "去去去去...", "thì thì thì...") at the end
of long segments. This script detects and removes those patterns.
"""

import re
import sys


def detect_repetition_start(text: str) -> int:
    """Find the position where repetitive hallucination begins.

    Only targets known hallucination patterns from the LLM decoder.
    Returns the position to truncate at, or len(text) if no repetition found.
    """
    # Known hallucination patterns — match 8+ consecutive repeats
    patterns = [
        r'(?:then\s*){8,}',
        r'(?:th[eì]\s+){8,}',
        r'(?:thì\s*){8,}',
        r'去{15,}',
        r'(?:you chia\s*){8,}',
        r'(?:sim\s+){8,}',
        r'(?:toto\s+){5,}',
        r'(?:chia\s+){8,}',
        # Romanized repetition patterns
        r'(?:aihiel\s+){5,}',
    ]

    earliest = len(text)
    for pattern in patterns:
        m = re.search(pattern, text)
        if m and m.start() < earliest:
            earliest = m.start()

    return earliest


def clean_transcript(input_path: str, output_path: str):
    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split by chunk markers — supports both formats:
    #   --- [0m - 20m] ---       (old format)
    #   --- [0:00 - 10:00] ---   (new format with H:MM:SS or M:SS)
    chunk_pattern = r'(--- \[[\d:mh]+ - [\d:mh]+\] ---)'
    parts = re.split(chunk_pattern, content)

    cleaned_parts = []
    total_removed = 0

    for i, part in enumerate(parts):
        if re.match(chunk_pattern, part):
            cleaned_parts.append(part)
        elif i == 0:
            cleaned_parts.append(part)
        else:
            trunc_pos = detect_repetition_start(part)
            if trunc_pos < len(part):
                cleaned = part[:trunc_pos].rstrip()
                removed = len(part) - len(cleaned)
                total_removed += removed
                marker = parts[i-1] if i > 0 and re.match(chunk_pattern, parts[i-1]) else "?"
                print(f"  {marker}: removed {removed} chars of repetition")
                cleaned_parts.append(cleaned + "\n")
            else:
                cleaned_parts.append(part)

    cleaned_content = "".join(cleaned_parts)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned_content)

    print(f"\nOriginal size: {len(content):,} chars")
    print(f"Cleaned size:  {len(cleaned_content):,} chars")
    print(f"Removed:       {total_removed:,} chars ({total_removed*100/len(content):.1f}%)")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "/app/data/output/transcript_raw.txt"
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace("_raw.txt", ".txt")
    clean_transcript(input_path, output_path)
