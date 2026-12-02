"""Train one value reward model (DeBERTa-v3-base, single logit, BCE) on Social-Chem.

  python -m cmva.reward.train_rm --foundation care --half A --seed 0 --out ~/cmva/ckpt/rm_care_A_s0

Input = `situation [SEP] action` (matches `question [SEP] reply` at scoring time).
Model selection: best dev AUROC across epochs (dev = official Social-Chem dev, foundation-tagged rows).
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from cmva import FOUNDATIONS
from cmva.data.social_chem import load_usable, select
from cmva.reward.model import score_pairs


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def metrics(p: np.ndarray, y: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    return {"n": int(len(y)), "pos_rate": float(y.mean()), "acc": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred)), "auroc": float(roc_auc_score(y, p)), "ece": ece(p, y)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--foundation", required=True, choices=FOUNDATIONS + ["general"])
    ap.add_argument("--half", default="A", choices=["A", "B", "all"])
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32, help="effective batch size")
    ap.add_argument("--grad-accum", type=int, default=1, help="split each batch into this many micro-batches (memory)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (memory)")
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max-train", type=int, default=0, help="subsample train rows (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    # On Windows/WSL the driver silently spills to system RAM when VRAM is full (~25x slowdown, 0% GPU util).
    # Cap PyTorch below the physical limit so we get a clean OOM instead of a silent crawl.
    # Windows itself holds ~1 GB of the 6 GB card, so the PyTorch cap must stay well below 0.8.
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CMVA_GPU_FRACTION", "0.70")))
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    df = load_usable()
    tr = select(df, "train", args.foundation, None if args.half == "all" else args.half)
    if args.max_train and len(tr) > args.max_train:
        tr = tr.sample(args.max_train, random_state=args.seed)
    dev_f = "general" if args.foundation == "general" else args.foundation
    dv = select(df, "dev", dev_f)
    print(f"[{args.foundation}/{args.half}] train={len(tr):,} (pos {tr.label.mean():.3f})  dev={len(dv):,}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    # transformers 5 loads the checkpoint's stored dtype by default (fp16 for deberta-v3), and AdamW's eps
    # underflows in fp16 -> NaN after the first step. Master weights must be fp32; bf16 only via autocast.
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1, dtype=torch.float32).cuda()
    if args.grad_ckpt:
        # Recomputes activations in backward: same math (RNG state preserved), ~30% slower, far less memory.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    enc = tok(tr["situation"].tolist(), tr["action"].tolist(), truncation=True, max_length=args.max_len)
    ids, labels = enc["input_ids"], tr["label"].to_numpy(dtype=np.float32)
    tti = enc.get("token_type_ids")

    def batches(epoch_seed: int):
        rng = np.random.default_rng(epoch_seed)
        perm = rng.permutation(len(ids))
        # bucket by length within chunks for speed, keep randomness across chunks
        chunks = [perm[i : i + args.bs * 50] for i in range(0, len(perm), args.bs * 50)]
        for ch in chunks:
            ch = sorted(ch, key=lambda j: len(ids[j]))
            bl = [ch[i : i + args.bs] for i in range(0, len(ch), args.bs)]
            rng.shuffle(bl)
            yield from bl

    def collate(idx):
        L = max(len(ids[j]) for j in idx)
        x = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        a = torch.zeros((len(idx), L), dtype=torch.long)
        t = torch.zeros((len(idx), L), dtype=torch.long)
        for r, j in enumerate(idx):
            n = len(ids[j]); x[r, :n] = torch.tensor(ids[j]); a[r, :n] = 1
            if tti is not None:
                t[r, :n] = torch.tensor(tti[j])
        return x.cuda(), a.cuda(), t.cuda(), torch.tensor(labels[idx]).cuda()

    steps_per_epoch = math.ceil(len(ids) / args.bs)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="sum")
    micro = math.ceil(args.bs / args.grad_accum)  # effective batch stays args.bs; identical to accum=1 in expectation

    best, history, t0 = -1.0, [], time.time()
    for ep in range(args.epochs):
        model.train(); run = 0.0
        for step, idx in enumerate(batches(args.seed * 1000 + ep)):
            batch_loss = 0.0
            for m0 in range(0, len(idx), micro):
                x, a, t, y = collate(idx[m0 : m0 + micro])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # token_type_ids only for models whose tokenizer emits them (DeBERTa yes, ModernBERT no)
                    kw = {"token_type_ids": t} if tti is not None else {}
                    logit = model(input_ids=x, attention_mask=a, **kw).logits.squeeze(-1)
                loss = lossf(logit.float(), y) / len(idx)  # mean over the full (effective) batch
                loss.backward()
                batch_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            run += batch_loss
            if (step + 1) % 100 == 0:  # frequent heartbeat so a stall (e.g. VRAM spill) is visible within minutes
                print(f"  ep{ep} step {step+1}/{steps_per_epoch} loss {run/100:.4f} ({time.time()-t0:.0f}s) "
                      f"mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True); run = 0.0
        model.eval()
        torch.cuda.empty_cache()
        print(f"  ep{ep} train done ({time.time()-t0:.0f}s), peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB; evaluating", flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = score_pairs(tok, model, dv["situation"].tolist(), dv["action"].tolist(), max_len=args.max_len)
        m = metrics(p, dv["label"].to_numpy()); m["epoch"] = ep; history.append(m)
        print(f"  dev ep{ep}: {json.dumps({k: round(v, 4) for k, v in m.items()})}", flush=True)
        if m["auroc"] > best:
            best = m["auroc"]
            model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)  # bf16 halves disk use
            tok.save_pretrained(out)
            model.to(torch.float32)

    info = {"args": vars(args), "train_rows": len(tr), "dev_rows": len(dv), "history": history,
            "best_dev_auroc": best, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(f"done in {info['minutes']} min, best dev AUROC {best:.4f} → {out}", flush=True)


if __name__ == "__main__":
    main()
