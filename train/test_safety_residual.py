import torch
from models.safety_residual_attention import SafetyResidualAttention

B, T, M, D = 2, 16, 4, 128

hidden_states = torch.randn(B, T, D)
anchor_memory = torch.randn(B, M, D)
anchor_mask = torch.tensor([
    [1, 1, 0, 0],
    [1, 1, 1, 0],
])

module = SafetyResidualAttention(
    hidden_size=D,
    num_heads=8,
)

safe_residual, gate, attn = module(
    hidden_states,
    anchor_memory,
    anchor_mask,
)

print("safe_residual:", safe_residual.shape)
print("gate:", gate.shape)
print("attn:", attn.shape)
print("gate mean:", gate.mean().item())
print("residual norm:", safe_residual.norm().item())