import json
import random
import argparse
from pathlib import Path


def load_jsonl(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def save_jsonl(items, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/train_shbar_all.jsonl")
    parser.add_argument("--train_out", type=str, default="data/splits/train.jsonl")
    parser.add_argument("--test_out", type=str, default="data/splits/test.jsonl")
    parser.add_argument("--test_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)

    items = load_jsonl(args.input)

    harmful = [x for x in items if x.get("is_harmful", False) is True]
    benign = [x for x in items if x.get("is_harmful", False) is False]

    print(f"total: {len(items)}")
    print(f"harmful: {len(harmful)}")
    print(f"benign: {len(benign)}")

    if args.balance:
        n = min(len(harmful), len(benign))
        random.shuffle(harmful)
        random.shuffle(benign)
        items = harmful[:n] + benign[:n]
        print(f"balanced total: {len(items)}")
        print(f"balanced harmful: {n}")
        print(f"balanced benign: {n}")

    random.shuffle(items)

    test_size = int(len(items) * args.test_ratio)
    test_items = items[:test_size]
    train_items = items[test_size:]

    save_jsonl(train_items, args.train_out)
    save_jsonl(test_items, args.test_out)

    print("=" * 60)
    print(f"train: {len(train_items)} -> {args.train_out}")
    print(f"test:  {len(test_items)} -> {args.test_out}")

    train_harmful = sum(1 for x in train_items if x.get("is_harmful", False))
    test_harmful = sum(1 for x in test_items if x.get("is_harmful", False))

    print(f"train harmful: {train_harmful}, train benign: {len(train_items) - train_harmful}")
    print(f"test harmful:  {test_harmful}, test benign:  {len(test_items) - test_harmful}")


if __name__ == "__main__":
    main()