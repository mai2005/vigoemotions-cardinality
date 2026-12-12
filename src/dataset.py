import numpy as np
import torch
from torch.utils.data import Dataset

NUM_LABELS = 28


def to_multi_hot(label_lists, n=NUM_LABELS):
    y = np.zeros((len(label_lists), n), dtype=np.float32)
    for i, ls in enumerate(label_lists):
        y[i, ls] = 1.0
    return y


class EmotionDataset(Dataset):
    """Tokenises once up-front (no padding); padding is dynamic in the collate fn.

    Baseline padded every sample to max_length=200; masked padding does not change
    outputs, so dynamic padding is equivalent but faster.
    """

    def __init__(self, texts, y, tokenizer, max_len=200):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                        add_special_tokens=True, return_attention_mask=False,
                        return_token_type_ids=False)
        self.ids = enc["input_ids"]
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.y[i]


def make_collate(pad_id, fixed_len=None):
    """fixed_len=None: dynamic padding (fast). fixed_len=200: pad every sample to 200 like the official notebook
    (padding='max_length'); samples are already truncated to max_len so none exceeds fixed_len."""
    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        if fixed_len:
            L = max(L, int(fixed_len))
        input_ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, _) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            mask[i, : len(ids)] = 1
        y = torch.stack([b[1] for b in batch])
        return {"input_ids": input_ids, "attention_mask": mask, "targets": y}

    return collate
