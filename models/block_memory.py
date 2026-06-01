import torch
from typing import List, Tuple


def build_anchor_memory(
    hidden_states: torch.Tensor,
    anchor_spans: List[List[Tuple[int, int]]],
    max_anchors: int = 8,
):
    """
    hidden_states: [B, T, D]
    anchor_spans: batch 级别的 spans
        [
            [(start, end), (start, end)],
            [(start, end)]
        ]

    return:
        anchor_memory: [B, max_anchors, D]
        anchor_mask:   [B, max_anchors]
    """

    B, T, D = hidden_states.shape
    device = hidden_states.device
    dtype = hidden_states.dtype

    all_memories = []
    all_masks = []

    for b in range(B):
        summaries = []

        spans = anchor_spans[b] if anchor_spans is not None else []

        for start, end in spans[:max_anchors]:
            start = max(0, min(int(start), T - 1))
            end = max(start + 1, min(int(end), T))

            block_hidden = hidden_states[b, start:end, :]
            summary = block_hidden.mean(dim=0)
            summaries.append(summary)

        if len(summaries) == 0:
            memories = torch.zeros(max_anchors, D, device=device, dtype=dtype)
            mask = torch.zeros(max_anchors, device=device, dtype=torch.long)
        else:
            memories = torch.stack(summaries, dim=0)
            mask = torch.ones(memories.shape[0], device=device, dtype=torch.long)

            if memories.shape[0] < max_anchors:
                pad_len = max_anchors - memories.shape[0]
                pad = torch.zeros(pad_len, D, device=device, dtype=dtype)
                memories = torch.cat([memories, pad], dim=0)

                pad_mask = torch.zeros(pad_len, device=device, dtype=torch.long)
                mask = torch.cat([mask, pad_mask], dim=0)

        all_memories.append(memories)
        all_masks.append(mask)

    anchor_memory = torch.stack(all_memories, dim=0)
    anchor_mask = torch.stack(all_masks, dim=0)

    return anchor_memory, anchor_mask