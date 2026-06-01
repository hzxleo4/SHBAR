import json
from torch.utils.data import Dataset


class JsonlChatDataset(Dataset):
    def __init__(self, path, max_samples=None):
        self.items = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                item = json.loads(line)

                if "messages" not in item:
                    continue

                self.items.append(item)

                if max_samples is not None and len(self.items) >= max_samples:
                    break

        print(f"Loaded {len(self.items)} examples from {path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]  