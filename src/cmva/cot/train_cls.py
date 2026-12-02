"""L0: DeBERTa-v3-base multi-label classifier, question -> 5 values. Fixed epochs; threshold 0.5.

  python -m cmva.cot.train_cls --data .../l1_full.parquet --out DIR --dtype fp16
Writes DIR/pred_dev.parquet (qid, p (5 probs), y_hat) for all dev questions.
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from cmva import FOUNDATIONS
from cmva.cot.data import question_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="parquet with qid, Q, y")
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CMVA_GPU_FRACTION", "0.70")))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tr = pd.read_parquet(args.data); dv = question_labels("dev")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(FOUNDATIONS),
                                                               dtype=torch.float32).cuda()  # fp32 master weights
    Y = torch.tensor(np.stack(tr.y.to_numpy()), dtype=torch.float32)
    enc = tok(tr.Q.tolist(), truncation=True, max_length=args.max_len)
    total = math.ceil(len(tr) / args.bs) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))
    t0, step = time.time(), 0
    model.train()
    for ep in range(args.epochs):
        perm = np.random.default_rng(args.seed * 1000 + ep).permutation(len(tr))
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            b = tok.pad({"input_ids": [enc["input_ids"][j] for j in idx]}, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=amp):
                logit = model(**b).logits.float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, Y[idx].cuda())
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 50 == 0:
                print(f"  ep{ep} step {step}/{total} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(dv), 64):
            b = tok(dv.Q.iloc[i:i + 64].tolist(), truncation=True, max_length=args.max_len, padding=True,
                    return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=amp):
                P.append(torch.sigmoid(model(**b).logits.float()).cpu().numpy())
    P = np.concatenate(P)
    pd.DataFrame({"qid": dv.qid, "p": list(P), "y_hat": list((P >= 0.5).astype(int)), "parsed": True}).to_parquet(
        out / "pred_dev.parquet", index=False)
    (out / "train_info.json").write_text(json.dumps({"args": vars(args), "examples": len(tr), "steps": step,
                                                     "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
