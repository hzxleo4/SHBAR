import torch
from models.block_memory import build_anchor_memory

B, T, D = 2, 10, 4
hidden_states = torch.arange(B * T * D).float().view(B, T, D)

anchor_spans = [
    [(0, 2), (5, 8)],
    [(1, 4)]
]

memory, mask = build_anchor_memory(
    hidden_states,
    anchor_spans,
    max_anchors=4
)

print("memory shape:", memory.shape)
print("mask shape:", mask.shape)
print("mask:")
print(mask)
print("memory:")
print(memory)