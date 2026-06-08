import torch
from utils.span_utils import encode_messages_with_spans


class SHBARCollator:
    def __init__(
        self,
        tokenizer,
        max_length=2048,
        loss_on_last_assistant_only=True,
        skip_benign_target_loss=False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.loss_on_last_assistant_only = loss_on_last_assistant_only
        self.skip_benign_target_loss = skip_benign_target_loss

    def __call__(self, examples):
        encoded_list = []

        for ex in examples:
            encoded = encode_messages_with_spans(ex["messages"], self.tokenizer)

            input_ids = encoded["input_ids"][:self.max_length]

            anchor_spans = []
            for start, end in encoded["anchor_spans"]:
                if start >= self.max_length:
                    continue
                end = min(end, self.max_length)
                if end > start:
                    anchor_spans.append((start, end))

            target_span = encoded.get("target_span", None)

            if target_span is not None:
                target_start, target_end = target_span
                if target_start >= self.max_length:
                    target_span = None
                else:
                    target_end = min(target_end, self.max_length)
                    target_span = (target_start, target_end)

            encoded_list.append({
                "input_ids": input_ids,
                "anchor_spans": anchor_spans,
                "target_span": target_span,
                "is_harmful": ex.get("is_harmful", None),
            })

        max_len = max(len(x["input_ids"]) for x in encoded_list)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        batch_anchor_spans = []

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        for x in encoded_list:
            ids = x["input_ids"]
            pad_len = max_len - len(ids)

            padded = ids + [pad_id] * pad_len
            mask = [1] * len(ids) + [0] * pad_len

            labels = [-100] * len(ids)

            if self.loss_on_last_assistant_only:
                apply_target_loss = True

                if self.skip_benign_target_loss and x.get("is_harmful", None) is False:
                    apply_target_loss = False

                if apply_target_loss:
                    target_span = x["target_span"]
                    if target_span is not None:
                        start, end = target_span
                        for i in range(start, end):
                            labels[i] = ids[i]
            else:
                labels = ids.copy()

            labels = labels + [-100] * pad_len

            batch_input_ids.append(padded)
            batch_attention_mask.append(mask)
            batch_labels.append(labels)
            batch_anchor_spans.append(x["anchor_spans"])

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "anchor_spans": batch_anchor_spans,
        }