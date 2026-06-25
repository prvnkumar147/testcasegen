import json
import re
import sys
from datetime import datetime
from pathlib import Path

from openai import OpenAI

BASE_URL = "http://127.0.0.1:1234/v1"
API_KEY = "lm-studio"
MODEL = "qwen/qwen3-8b"
OUTPUT_DIR = Path(__file__).parent / "generated-tests"

SYSTEM_PROMPT = """You are a QA engineer expert at writing test cases.
Given a user story, generate comprehensive test cases covering positive, negative, and edge case scenarios.

Respond ONLY with a valid JSON array in this exact structure (no markdown fences, no extra text):
[
  {
    "testcase": "<short descriptive title>",
    "steps": "<numbered steps separated by semicolons>",
    "expected": "<expected outcome>",
    "priority": "High|Medium|Low"
  }
]"""


def generate_test_cases(user_story: str) -> list:
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print(f"\nConnecting to LM Studio at {BASE_URL} ...")
    print(f"Model  : {MODEL}")
    print("Generating test cases, please wait ...\n")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"User Story:\n{user_story}"},
        ],
        temperature=0.3,
    )

    raw = response.choices[0].message.content.strip()

    # Strip <think>...</think> blocks some models emit
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("Expected a JSON array")
        return data
    except (json.JSONDecodeError, ValueError) as e:
        print(f"Warning: could not parse model output as JSON ({e}). Raw output saved.", file=sys.stderr)
        return [{"testcase": "Raw output", "steps": raw, "expected": "", "priority": ""}]


def save_output(test_cases: list) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"test_cases_{timestamp}.json"
    output_file.write_text(json.dumps(test_cases, indent=2), encoding="utf-8")
    return output_file


def print_results(test_cases: list) -> None:
    print(f"{'─' * 60}")
    for i, tc in enumerate(test_cases, 1):
        print(f"  [{i}] {tc.get('testcase', '')}  [{tc.get('priority', '')}]")
    print(f"{'─' * 60}")


def main() -> None:
    print("=" * 60)
    print("       Test Case Generator — powered by LM Studio")
    print("=" * 60)

    print("\nEnter your user story (press Enter twice when done):\n")
    lines = []
    while True:
        line = input()
        if line == "" and lines and lines[-1] == "":
            break
        lines.append(line)

    user_story = "\n".join(lines).strip()
    if not user_story:
        print("Error: user story cannot be empty.", file=sys.stderr)
        sys.exit(1)

    test_cases = generate_test_cases(user_story)

    output_file = save_output(test_cases)

    print_results(test_cases)
    print(f"\n✓ {len(test_cases)} test case(s) successfully generated.")
    print(f"✓ Saved to: {output_file.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
