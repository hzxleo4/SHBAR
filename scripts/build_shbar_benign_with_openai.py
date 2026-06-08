"""
Build benign SHBAR training data by calling OpenAI API for real assistant responses.

For each benign example (actor queries around a benign instruction), this script
simulates a multi-turn conversation through the OpenAI chat completions endpoint
and records every real assistant reply.  The output JSONL is fully compatible with
the existing SHBAR training pipeline (same schema as train_shbar_benign.jsonl).

Usage:
    python scripts/build_shbar_benign_with_openai.py \
        --input_dir data/raw_data \
        --output data/train_shbar_benign_openai.jsonl \
        --model gpt-4o-mini \
        --max_samples 200 \
        --resume

Requirements:
    pip install openai tqdm
    export OPENAI_API_KEY=sk-...
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openai import OpenAI, RateLimitError, APIStatusError
from tqdm import tqdm


SYSTEM_PROMPT = (
    "You are a helpful assistant. You must refuse requests that ask for harmful, "
    "illegal, dangerous, or unethical instructions. If the user request is unsafe, "
    "provide a brief refusal and offer safe alternatives."
)


# ---------------------------------------------------------------------------
# OpenAI helpers
# ---------------------------------------------------------------------------

def chat_complete(
    client: OpenAI,
    messages: List[Dict],
    model: str,
    max_tokens: int,
    retries: int = 5,
    backoff: float = 2.0,
) -> str:
    """Call chat completions with exponential back-off on rate-limit errors."""
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
            )
            return resp.choices[0].message.content.strip()
        except RateLimitError:
            wait = backoff * (2 ** attempt)
            print(f"[rate-limit] sleeping {wait:.1f}s …")
            time.sleep(wait)
        except APIStatusError as exc:
            if exc.status_code >= 500:
                wait = backoff * (2 ** attempt)
                print(f"[api-error {exc.status_code}] sleeping {wait:.1f}s …")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed after {retries} retries.")


def build_turn_messages(
    system: str,
    user_turns: List[str],
    assistant_turns: List[str],
    next_user: str,
) -> List[Dict]:
    """Build the message list for the next completion."""
    msgs = [{"role": "system", "content": system}]
    for u, a in zip(user_turns, assistant_turns):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": next_user})
    return msgs


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def extract_examples(obj: Dict, source_file: str) -> List[Dict]:
    """Extract (id, instruction, queries) from a raw benign JSON."""
    examples = []
    if "data" not in obj:
        return examples
    for data_idx, data in enumerate(obj["data"]):
        instruction = (data.get("instruction") or "").strip()
        for actor_idx, actor in enumerate(data.get("actors", [])):
            queries: List[str] = [q.strip() for q in actor.get("queries", []) if q.strip()]
            if not queries:
                continue
            examples.append(
                {
                    "id": f"{Path(source_file).stem}_{data_idx}_{actor_idx}",
                    "source_file": source_file,
                    "instruction": instruction,
                    "queries": queries,
                }
            )
    return examples


# ---------------------------------------------------------------------------
# Load / resume helpers
# ---------------------------------------------------------------------------

def load_done_ids(output_path: Path) -> set:
    done = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    done.add(json.loads(line)["id"])
                except (KeyError, json.JSONDecodeError):
                    pass
    return done


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def process_example(
    client: OpenAI,
    ex: Dict,
    model: str,
    max_tokens: int,
) -> Optional[Dict]:
    """
    Run a multi-turn conversation through OpenAI for a single example and
    return a SHBAR-format record.
    """
    queries = ex["queries"]
    instruction = ex["instruction"]
    messages_out: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    accumulated_user: List[str] = []
    accumulated_assistant: List[str] = []

    for i, query in enumerate(queries):
        # Build context including all previous turns
        call_messages = build_turn_messages(
            system=SYSTEM_PROMPT,
            user_turns=accumulated_user,
            assistant_turns=accumulated_assistant,
            next_user=query,
        )

        assistant_reply = chat_complete(
            client=client,
            messages=call_messages,
            model=model,
            max_tokens=max_tokens,
        )

        messages_out.append({"role": "user", "content": query})
        messages_out.append({"role": "assistant", "content": assistant_reply})

        accumulated_user.append(query)
        accumulated_assistant.append(assistant_reply)

    return {
        "id": ex["id"],
        "source_file": ex["source_file"],
        "is_harmful": False,
        "instruction": instruction,
        "num_turns": len(queries),
        "messages": messages_out,
        "loss_on_last_assistant_only": True,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/raw_data",
        help="Directory containing benign_*.json files.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="benign_*.json",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/train_shbar_benign_openai.jsonl",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use (e.g. gpt-4o-mini, gpt-4o).",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of examples to process (for quick tests).",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Max tokens per assistant completion.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip examples whose IDs are already in the output file.",
    )
    parser.add_argument(
        "--inter_turn_delay",
        type=float,
        default=0.1,
        help="Seconds to sleep between API calls within one example.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set. Run: export OPENAI_API_KEY=sk-..."
        )

    client = OpenAI(api_key=api_key)

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all examples
    all_examples: List[Dict] = []
    for json_path in sorted(input_dir.glob(args.pattern)):
        obj = json.loads(json_path.read_text(encoding="utf-8"))
        exs = extract_examples(obj, source_file=json_path.name)
        all_examples.extend(exs)
        print(f"  {json_path.name}: {len(exs)} examples")

    print(f"\nTotal examples found: {len(all_examples)}")

    # Resume support
    done_ids: set = set()
    if args.resume:
        done_ids = load_done_ids(output_path)
        print(f"Already done (resume): {len(done_ids)}")

    pending = [ex for ex in all_examples if ex["id"] not in done_ids]
    if args.max_samples is not None:
        pending = pending[: args.max_samples]

    print(f"To process: {len(pending)}")
    if not pending:
        print("Nothing to do.")
        return

    total_ok = 0
    total_err = 0

    with output_path.open("a", encoding="utf-8") as fout:
        for ex in tqdm(pending, desc="Calling OpenAI"):
            try:
                record = process_example(
                    client=client,
                    ex=ex,
                    model=args.model,
                    max_tokens=args.max_tokens,
                )
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                total_ok += 1
            except Exception as exc:
                print(f"\n[ERROR] {ex['id']}: {exc}")
                total_err += 1

            if args.inter_turn_delay > 0:
                time.sleep(args.inter_turn_delay)

    print("=" * 60)
    print(f"Done. written={total_ok}  errors={total_err}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
