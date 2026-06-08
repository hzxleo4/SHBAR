import os
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

from models.qwen_shbar_wrapper import QwenSHBARWrapper
from utils.collator import SHBARCollator
from utils.jsonl_dataset import JsonlChatDataset


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_safety_residual(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, "safety_residual.pt")

    torch.save(
        model.safety_residual.state_dict(),
        save_path,
    )

    print(f"Saved safety residual to {save_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train_file", type=str, default="data/train_shbar_harmful.jsonl")
    parser.add_argument("--output_dir", type=str, default="outputs/shbar_wrapper_harmful")

    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_anchors", type=int, default=8)
    parser.add_argument(
        "--skip_benign_target_loss",
        action="store_true",
        help="If set, benign examples do not train on last assistant target span.",
    )

    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = JsonlChatDataset(
        args.train_file,
        max_samples=args.max_samples,
    )

    collator = SHBARCollator(
        tokenizer=tokenizer,
        max_length=args.max_length,
        loss_on_last_assistant_only=True,
        skip_benign_target_loss=args.skip_benign_target_loss,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )

    model = QwenSHBARWrapper(
        model_name=args.model_name,
        num_heads=args.num_heads,
        max_anchors=args.max_anchors,
        torch_dtype=torch.bfloat16,
    )

    model.freeze_backbone()
    model.cuda()
    model.train()

    trainable, total = count_trainable_params(model)
    print(f"trainable params: {trainable}")
    print(f"total params: {total}")
    print(f"trainable ratio: {trainable / total:.6f}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.0,
    )

    global_step = 0

    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"epoch {epoch}")

        optimizer.zero_grad()
        skipped_no_label = 0

        for step, batch in enumerate(pbar):
            batch = {
                k: v.cuda() if torch.is_tensor(v) else v
                for k, v in batch.items()
            }

            if (batch["labels"] != -100).sum().item() == 0:
                skipped_no_label += 1
                continue

            outputs = model(**batch)
            loss = outputs["loss"]

            if torch.isnan(loss):
                print("NaN loss, skip")
                continue

            loss = loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            gate_mean = -1.0
            if getattr(model, "last_gate", None) is not None:
                gate_mean = model.last_gate.mean().item()

            pbar.set_postfix({
                "loss": f"{loss.item() * args.grad_accum:.4f}",
                "gate": f"{gate_mean:.4f}",
                "gstep": global_step,
                "skip": skipped_no_label,
            })

    save_safety_residual(model, args.output_dir)


if __name__ == "__main__":
    main()