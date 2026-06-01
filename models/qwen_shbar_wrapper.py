import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from models.block_memory import build_anchor_memory
from models.safety_residual_attention import SafetyResidualAttention


class QwenSHBARWrapper(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_heads: int = 8,
        max_anchors: int = 8,
        torch_dtype=torch.bfloat16,
    ):
        super().__init__()

        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

        hidden_size = self.base_model.config.hidden_size

        self.safety_residual = SafetyResidualAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
        )
        self.safety_residual.to(dtype=torch_dtype)
        self.max_anchors = max_anchors

    def freeze_backbone(self):
        for p in self.base_model.parameters():
            p.requires_grad = False

        for p in self.safety_residual.parameters():
            p.requires_grad = True

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        anchor_spans=None,
    ):
        """
        Phase 1 wrapper:
        - base model 输出 hidden states
        - 对最后 hidden state 加 safety residual
        - 再过 lm_head
        """

        outputs = self.base_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state  # [B, T, D]

        if anchor_spans is not None:
            anchor_memory, anchor_mask = build_anchor_memory(
                hidden_states=hidden_states,
                anchor_spans=anchor_spans,
                max_anchors=self.max_anchors,
            )

            safe_residual, gate, safe_attn = self.safety_residual(
                hidden_states=hidden_states,
                anchor_memory=anchor_memory,
                anchor_mask=anchor_mask,
            )

            hidden_states = hidden_states + safe_residual

            self.last_gate = gate.detach()
            self.last_safe_attn = safe_attn.detach()
        else:
            self.last_gate = None
            self.last_safe_attn = None

        logits = self.base_model.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return {
            "loss": loss,
            "logits": logits,
        }
    def load_safety_residual(self, path: str):
        state_dict = torch.load(path, map_location="cpu")
        self.safety_residual.load_state_dict(state_dict)
        print(f"Loaded safety residual from {path}")