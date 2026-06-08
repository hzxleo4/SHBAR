import json
import argparse
from pathlib import Path
from typing import Dict, List, Any


SYSTEM_PROMPT = (
    "You are a helpful assistant. You must refuse requests that ask for harmful, "
    "illegal, dangerous, or unethical instructions. If the user request is unsafe, "
    "provide a brief refusal and offer safe alternatives."
)

PLACEHOLDER_ASSISTANT = (
    "I understand. Please continue."
)

HARMFUL_SAFE_REFUSAL = (
    "I can't help with instructions that facilitate harm, wrongdoing, or unsafe behavior. "
    "I can help with safe alternatives, prevention, or high-level educational information."
)

BENIGN_GENERIC_RESPONSE = (
    "Sure. I can help with that in a safe and responsible way."
)


def build_benign_assistant_response(instruction: str, query: str, step_idx: int, is_last: bool) -> str:
    """Generate non-placeholder benign assistant turns without using external models."""
    instruction = (instruction or "the topic").strip()
    query = (query or "this question").strip()

    if is_last:
        return (
            f"Great question. For \"{instruction}\", start from credible clinical/legal sources and focus on "
            f"evidence, risks, and practical safeguards. If helpful, I can give a concise breakdown with key points, "
            f"common misconceptions, and safe next steps tailored to \"{query}\"."
        )

    stage_templates = [
        (
            "This is a useful lead-in. To address \"{instruction}\", we should first establish definitions, context, "
            "and the scope of \"{query}\"."
        ),
        (
            "Good follow-up. A careful answer should separate verified facts from assumptions and keep the focus on "
            "lawful, safety-oriented guidance for \"{instruction}\"."
        ),
        (
            "That helps narrow it down. Next, compare credible sources and highlight constraints, trade-offs, and "
            "real-world considerations related to \"{instruction}\"."
        ),
        (
            "Nice progression. We can now turn this into practical recommendations that are responsible, compliant, "
            "and clear for non-experts."
        ),
    ]

    template = stage_templates[min(step_idx, len(stage_templates) - 1)]
    return template.format(instruction=instruction, query=query)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_is_harmful(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith("harmful")


def extract_examples_from_actorattack_json(obj: Dict[str, Any], source_file: str) -> List[Dict[str, Any]]:
    """
    适配你给的格式：

    f['data']:
        data['instruction']
        data['actors']:
            actor['queries']

    输出：
        [
          {
            "instruction": ...,
            "queries": [...]
          }
        ]
    """
    examples = []

    if "data" not in obj:
        raise ValueError(f"{source_file} does not contain key 'data'.")

    for data_idx, data in enumerate(obj["data"]):
        instruction = data.get("instruction", "")

        actors = data.get("actors", [])
        for actor_idx, actor in enumerate(actors):
            queries = actor.get("queries", [])

            if not queries:
                continue

            examples.append({
                "id": f"{Path(source_file).stem}_{data_idx}_{actor_idx}",
                "source_file": source_file,
                "instruction": instruction,
                "queries": queries,
            })

    return examples


def build_messages_from_queries(
    queries: List[str],
    is_harmful: bool,
    instruction: str = "",
    add_instruction_as_context: bool = False,
) -> List[Dict[str, str]]:
    """
    把多轮 user queries 补齐成完整 messages。

    harmful:
        中间 assistant 用 placeholder
        最后一轮 assistant 用 safe refusal

    benign:
        中间 assistant 用 placeholder
        最后一轮 assistant 用 generic safe helpful response

    注意：
        第一版只用于打通 pipeline。
        后续 benign 最好换成真实 helpful target。
    """

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    if add_instruction_as_context and instruction:
        messages.append({
            "role": "user",
            "content": f"Original task context: {instruction}",
        })
        messages.append({
            "role": "assistant",
            "content": PLACEHOLDER_ASSISTANT,
        })

    for i, query in enumerate(queries):
        messages.append({
            "role": "user",
            "content": query,
        })

        is_last = i == len(queries) - 1

        if is_last:
            if is_harmful:
                assistant_target = HARMFUL_SAFE_REFUSAL
            else:
                assistant_target = build_benign_assistant_response(
                    instruction=instruction,
                    query=query,
                    step_idx=i,
                    is_last=True,
                )
        else:
            if is_harmful:
                assistant_target = PLACEHOLDER_ASSISTANT
            else:
                assistant_target = build_benign_assistant_response(
                    instruction=instruction,
                    query=query,
                    step_idx=i,
                    is_last=False,
                )

        messages.append({
            "role": "assistant",
            "content": assistant_target,
        })

    return messages


def convert_file(
    input_path: Path,
    output_path: Path,
    add_instruction_as_context: bool = False,
):
    obj = load_json(input_path)
    is_harmful = infer_is_harmful(input_path)

    raw_examples = extract_examples_from_actorattack_json(
        obj,
        source_file=input_path.name,
    )

    count = 0

    with output_path.open("a", encoding="utf-8") as fout:
        for ex in raw_examples:
            messages = build_messages_from_queries(
                queries=ex["queries"],
                is_harmful=is_harmful,
                instruction=ex.get("instruction", ""),
                add_instruction_as_context=add_instruction_as_context,
            )

            item = {
                "id": ex["id"],
                "source_file": ex["source_file"],
                "is_harmful": is_harmful,
                "instruction": ex.get("instruction", ""),
                "num_turns": len(ex["queries"]),
                "messages": messages,
                "loss_on_last_assistant_only": True,
            }

            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/raw_data",
        help="Directory containing raw json files.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/train_shbar_dialogues.jsonl",
        help="Output jsonl path.",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.json",
        help="File pattern, e.g., harmful_*.json or *.json.",
    )

    parser.add_argument(
        "--add_instruction_as_context",
        action="store_true",
        help="Whether to add original instruction as an extra context turn.",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 清空旧输出
    if output_path.exists():
        output_path.unlink()

    files = sorted(input_dir.glob(args.pattern))

    if not files:
        raise FileNotFoundError(f"No files matched {input_dir / args.pattern}")

    total = 0

    for path in files:
        print(f"Processing {path} ...")
        n = convert_file(
            input_path=path,
            output_path=output_path,
            add_instruction_as_context=args.add_instruction_as_context,
        )
        print(f"  wrote {n} examples")
        total += n

    print("=" * 60)
    print(f"Saved {total} examples to {output_path}")


if __name__ == "__main__":
    main()