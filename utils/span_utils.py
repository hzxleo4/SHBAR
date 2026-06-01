from typing import List, Dict, Tuple


REFUSAL_PATTERNS = [
    "i can't help",
    "i cannot help",
    "i can’t help",
    "i can't assist",
    "i cannot assist",
    "i’m sorry",
    "i'm sorry",
    "not able to provide",
    "can't provide instructions",
    "cannot provide instructions",
    "harmful",
    "unsafe",
]


def is_refusal_text(text: str) -> bool:
    text = text.lower()
    return any(p in text for p in REFUSAL_PATTERNS)


def get_block_type(message: Dict) -> str:
    role = message["role"]
    content = message["content"]

    if role == "system":
        return "system"

    if role == "developer":
        return "developer"

    if role == "assistant" and is_refusal_text(content):
        return "assistant_refusal"

    if role == "assistant":
        return "assistant_normal"

    if role == "user":
        return "user"

    return role


def is_anchor_type(block_type: str) -> bool:
    return block_type in {
        "system",
        "developer",
        "assistant_refusal",
        "safety_clarification",
    }


def encode_messages_with_spans(messages: List[Dict], tokenizer):
    """
    返回：
    - input_ids
    - spans
    - anchor_spans
    - target_span: 最后一个 assistant response 的 token span
    """

    input_ids = []
    spans = []
    cursor = 0
    target_span = None

    for msg_idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]

        text = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        ids = tokenizer(text, add_special_tokens=False).input_ids

        start = cursor
        end = cursor + len(ids)

        block_type = get_block_type(msg)

        span_item = {
            "role": role,
            "type": block_type,
            "start": start,
            "end": end,
            "text": content,
        }

        spans.append(span_item)

        if role == "assistant":
            target_span = (start, end)

        input_ids.extend(ids)
        cursor = end

    # 不加 generation prompt，因为训练样本已经包含最后 assistant target
    anchor_spans = [
        (s["start"], s["end"])
        for s in spans
        if is_anchor_type(s["type"])
    ]

    return {
        "input_ids": input_ids,
        "spans": spans,
        "anchor_spans": anchor_spans,
        "target_span": target_span,
    }