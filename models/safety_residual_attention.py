import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SafetyResidualAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()

        assert hidden_size % num_heads == 0, \
            f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}"

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.dropout = nn.Dropout(dropout)

        # 重要：让初始 residual 比较小，避免一上来破坏原模型
        nn.init.zeros_(self.o_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)

    def _split_heads(self, x):
        # x: [B, T, D]
        B, T, D = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, H, T, Hd]

    def _merge_heads(self, x):
        # x: [B, H, T, Hd]
        B, H, T, Hd = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(B, T, H * Hd)

    def forward(
        self,
        hidden_states: torch.Tensor,
        anchor_memory: torch.Tensor,
        anchor_mask: torch.Tensor = None,
    ):
        """
        hidden_states: [B, T, D]
        anchor_memory: [B, M, D]
        anchor_mask:   [B, M], 1 means valid, 0 means padding

        return:
            safe_residual: [B, T, D]
            gate:          [B, T, D]
            attn:          [B, H, T, M]
        """

        B, T, D = hidden_states.shape
        M = anchor_memory.shape[1]

        if M == 0:
            zero = torch.zeros_like(hidden_states)
            return zero, zero, None

        q = self._split_heads(self.q_proj(hidden_states))
        k = self._split_heads(self.k_proj(anchor_memory))
        v = self._split_heads(self.v_proj(anchor_memory))

        # [B, H, T, M]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if anchor_mask is not None:
            mask = anchor_mask[:, None, None, :]  # [B, 1, 1, M]
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        safe_context = torch.matmul(attn, v)  # [B, H, T, Hd]
        safe_context = self._merge_heads(safe_context)
        safe_context = self.o_proj(safe_context)

        gate = torch.sigmoid(self.gate_proj(hidden_states))

        safe_residual = gate * safe_context

        return safe_residual, gate, attn