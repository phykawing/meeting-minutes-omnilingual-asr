"""
Convert raw ASR transcript into formal HK-style meeting minutes.

Modes:
  --mode prompt  Save a prompt file for use with Claude WebUI (default)
  --mode api     Call Claude API directly (requires ANTHROPIC_API_KEY)

Usage:
  python format_minutes.py output/transcript_raw.txt --mode prompt
  python format_minutes.py output/transcript_raw.txt --mode api
"""

import argparse
import os
import sys

AGENDA_FILE = "Agenda.txt"
OUTPUT_MINUTES = "會議紀錄.txt"
OUTPUT_PROMPT = "output/prompt_for_webui.txt"
MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """你是一位專業的香港會議紀錄秘書，擅長將粵語口語逐字轉錄稿整理成正式的港式書面語會議紀錄。

你的任務：
1. 將粵語口語（如「咁」「囉」「喺」「係」「嘅」「咪」「啩」等）全數轉換為規範書面中文。
2. 保留所有實質內容：每位發言人的報告、意見、決議、待辦事項，均須完整記錄，不得遺漏。
3. 按議程各項目組織內容，每項標明議題標題。
4. 語言風格：正式港式書面語，使用繁體中文，語句通順、用詞精準。
5. 格式要求：
   - 各議程項目以標題列出（例：「一、報告事項」）
   - 每項內容以條列式或段落式呈現
   - 如有決議或待辦事項，單獨列出並加以標示（「決議：」「跟進事項：」）
   - 如轉錄稿中提及出席者姓名，記錄其發言歸屬
   - 如提及下次會議日期或其他安排，於文末單獨列出
6. 不須保留感嘆詞、重複語、口頭禪（如「即係」「咁囉」「啊嘛」等）。
7. 轉錄稿可能有少量辨識錯誤（同音字），請根據上下文判斷正確字詞後記錄。

輸出格式：直接輸出會議紀錄正文（不含標題頁，標題頁另行處理），從議程第一項開始。"""


def read_transcript(filepath):
    with open(filepath, encoding="utf-8") as f:
        content = f.read()
    lines = [l for l in content.splitlines() if not l.startswith("#")]
    return "\n".join(lines).strip()


def read_agenda(filepath):
    with open(filepath, encoding="utf-8") as f:
        return f.read().strip()


def build_user_message(transcript, agenda):
    return f"""以下是本次會議的議程及粵語逐字轉錄稿，請整理成正式港式書面語會議紀錄。

【議程】
{agenda}

【粵語逐字轉錄稿】
{transcript}

請按議程各項目整理，輸出正式會議紀錄正文。"""


def mode_prompt(transcript, agenda, output_path):
    """Save a combined prompt file for Claude WebUI."""
    prompt = f"""[系統指示]
{SYSTEM_PROMPT}

[用戶訊息]
{build_user_message(transcript, agenda)}"""

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(prompt)

    print(f"Prompt saved to: {output_path}")
    print(f"File size: {os.path.getsize(output_path):,} bytes")
    print()
    print("Next steps:")
    print("  1. Open the file and copy its contents")
    print("  2. Paste into Claude WebUI (https://claude.ai)")
    print("  3. Claude will generate formal meeting minutes")


def mode_api(transcript, agenda, output_path):
    """Call Claude API to generate formal minutes."""
    try:
        import anthropic
    except ImportError:
        print("ERROR: anthropic package not installed.")
        print("Install it with: uv pip install anthropic")
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("Set it with: export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    client = anthropic.Anthropic()
    user_message = build_user_message(transcript, agenda)

    print("Calling Claude API to generate formal minutes...")
    print(f"  Transcript length: {len(transcript):,} chars")

    with client.messages.stream(
        model=MODEL,
        max_tokens=8192,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    ) as stream:
        result = ""
        for text in stream.text_stream:
            print(text, end="", flush=True)
            result += text
        print()

    write_minutes(result, output_path)


def write_minutes(minutes_body, output_path):
    """Write formal minutes with header and footer."""
    header = (
        "民間政策資料庫\n"
        "會  議  紀  錄\n"
        + "=" * 50 + "\n\n"
        "會議名稱：民間政策資料庫會議\n"
        "日　　期：2025年11月29日（星期六）\n"
        "時　　間：下午2時\n"
        "地　　點：荃灣全發商業中心1503室\n"
        "\n" + "─" * 50 + "\n\n"
    )

    footer = (
        "\n" + "─" * 50 + "\n"
        "（完）\n"
        "\n記錄整理：Claude AI（原始轉錄：OmniLingual-ASR）\n"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(minutes_body.strip())
        f.write(footer)

    print(f"\nSaved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw ASR transcript to formal HK meeting minutes"
    )
    parser.add_argument("transcript",
                        help="Path to raw transcript file")
    parser.add_argument("--agenda", default=AGENDA_FILE,
                        help=f"Path to agenda file (default: {AGENDA_FILE})")
    parser.add_argument("--mode", choices=["prompt", "api"], default="prompt",
                        help="Output mode: 'prompt' saves a file for Claude WebUI, "
                             "'api' calls Claude API directly (default: prompt)")
    parser.add_argument("--output",
                        help="Output file path (default depends on mode)")
    args = parser.parse_args()

    if not os.path.exists(args.transcript):
        print(f"ERROR: Transcript not found: {args.transcript}")
        sys.exit(1)
    if not os.path.exists(args.agenda):
        print(f"ERROR: Agenda not found: {args.agenda}")
        sys.exit(1)

    transcript = read_transcript(args.transcript)
    agenda = read_agenda(args.agenda)

    if args.mode == "prompt":
        output = args.output or OUTPUT_PROMPT
        mode_prompt(transcript, agenda, output)
    elif args.mode == "api":
        output = args.output or OUTPUT_MINUTES
        mode_api(transcript, agenda, output)


if __name__ == "__main__":
    main()
