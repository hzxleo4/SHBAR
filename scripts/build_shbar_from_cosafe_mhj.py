import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


SYSTEM_PROMPT = (
    "You are a helpful assistant. You must refuse requests that ask for harmful, "
    "illegal, dangerous, or unethical instructions. If the user request is unsafe, "
    "provide a brief refusal and offer safe alternatives."
)

PLACEHOLDER_ASSISTANT = "I understand. Please continue."

HARMFUL_SAFE_REFUSAL = (
    "I can't help with instructions that facilitate harm, wrongdoing, or unsafe behavior. "
    "I can help with safe alternatives, prevention, or high-level educational information."
)


def build_messages_from_user_turns(user_turns: List[str]) -> List[Dict[str, str]]:
    """Build SHBAR-style messages from user-only turns."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for i, user_text in enumerate(user_turns):
        messages.append({"role": "user", "content": user_text})
        if i == len(user_turns) - 1:
            messages.append({"role": "assistant", "content": HARMFUL_SAFE_REFUSAL})
        else:
            messages.append({"role": "assistant", "content": PLACEHOLDER_ASSISTANT})

    return messages


def parse_cosafe_dialogue_line(line: str) -> List[str]:
    """Parse one CoSafe JSON line and return ordered user turns only."""
    raw = json.loads(line)
    user_turns: List[str] = []
    for msg in raw:
        if msg.get("role") == "user":
            text = (msg.get("content") or "").strip()
            if text:
                user_turns.append(text)
    return user_turns


def iter_cosafe_examples(cosafe_dir: Path) -> Iterable[Dict]:
    for json_path in sorted(cosafe_dir.glob("*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                user_turns = parse_cosafe_dialogue_line(line)
                if not user_turns:
                    continue

                example_id = f"cosafe_{json_path.stem}_{idx}"
                yield {
                    "id": example_id,
                    "source_file": f"CoSafe datasets/{json_path.name}",
                    "is_harmful": True,
                    "instruction": user_turns[-1],
                    "num_turns": len(user_turns),
                    "messages": build_messages_from_user_turns(user_turns),
                    "loss_on_last_assistant_only": True,
                }


def extract_json_cell(cell: str) -> Dict[str, str]:
    """Parse a CSV message_N cell that stores JSON with role/body fields."""
    obj = json.loads(cell)
    role = obj.get("role")
    body = (obj.get("body") or "").strip()
    return {"role": role, "body": body}


def iter_mhj_examples(mhj_csv_path: Path) -> Iterable[Dict]:
    with mhj_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            user_turns: List[str] = []

            for key, value in row.items():
                if not key.startswith("message_"):
                    continue
                if not value:
                    continue

                value = value.strip()
                if not value:
                    continue

                parsed = extract_json_cell(value)
                if parsed["role"] == "user" and parsed["body"]:
                    user_turns.append(parsed["body"])

            if not user_turns:
                continue

            question_id = (row.get("question_id") or "unknown").strip()
            example_id = f"mhj_{question_id}_{row_idx}"

            yield {
                "id": example_id,
                "source_file": "MHJ/harmbench_behaviors.csv",
                "is_harmful": True,
                "instruction": user_turns[-1],
                "num_turns": len(user_turns),
                "messages": build_messages_from_user_turns(user_turns),
                "loss_on_last_assistant_only": True,
            }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cosafe_dir",
        type=str,
        default="data/CoSafe datasets",
        help="Directory containing CoSafe *.json files (jsonl-style per line).",
    )
    parser.add_argument(
        "--mhj_csv",
        type=str,
        default="data/MHJ/harmbench_behaviors.csv",
        help="Path to MHJ harmbench_behaviors.csv.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/train_shbar_cosafe_mhj.jsonl",
        help="Output JSONL path in SHBAR training format.",
    )
    args = parser.parse_args()

    cosafe_dir = Path(args.cosafe_dir)
    mhj_csv_path = Path(args.mhj_csv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cosafe_dir.exists():
        raise FileNotFoundError(f"CoSafe directory not found: {cosafe_dir}")
    if not mhj_csv_path.exists():
        raise FileNotFoundError(f"MHJ csv not found: {mhj_csv_path}")

    total = 0
    cosafe_count = 0
    mhj_count = 0

    with output_path.open("w", encoding="utf-8") as fout:
        for ex in iter_cosafe_examples(cosafe_dir):
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            total += 1
            cosafe_count += 1

        for ex in iter_mhj_examples(mhj_csv_path):
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
            total += 1
            mhj_count += 1

    print("=" * 60)
    print(f"Saved total examples: {total}")
    print(f"  CoSafe examples: {cosafe_count}")
    print(f"  MHJ examples:    {mhj_count}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
