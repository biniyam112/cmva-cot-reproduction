"""Binary value classifier = reward model. Single logit; reward = sigmoid(logit) = P(follows value)."""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_rm(path: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """bf16 locally (RTX 4050); fp16 on GPUs without bf16 hardware (Kaggle T4)."""
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1, dtype=dtype).to(device).eval()
    return tok, model


@torch.no_grad()
def score_pairs(tok, model, text_a: list[str], text_b: list[str], max_len: int = 192, bs: int = 128) -> np.ndarray:
    """Return P(follows value) for each (context, response) pair. Sorted by length for speed."""
    order = np.argsort([len(a) + len(b) for a, b in zip(text_a, text_b)])
    out = np.empty(len(text_a), dtype=np.float32)
    for i in range(0, len(order), bs):
        idx = order[i : i + bs]
        enc = tok([text_a[j] for j in idx], [text_b[j] for j in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(model.device)
        logits = model(**enc).logits.float().squeeze(-1)
        out[idx] = torch.sigmoid(logits).cpu().numpy()
    return out
