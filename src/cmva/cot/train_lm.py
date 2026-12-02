"""LoRA SFT of the Qwen3-0.6B student for the consequence-CoT studies (L1 direct labels, L3 consequence-CoT + labels).

  python -m cmva.cot.train_lm --data .../l3.parquet --out DIR --dtype fp16

Data parquet: qid, Q, target. Prompt = fixed student system + user template (identical for every condition; only the
target differs). Loss = mean token CE on target + <|im_end|>. Left padding; logits only for the last K positions.
Fixed number of epochs (no dev-based selection, as pre-registered).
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
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from cmva.cot.data import STUDENT_SYSTEM, STUDENT_USER, chat


def encode(tok, df):
    # optional per-row "user" column (L6 multi-task: label task vs. rationale task); default = standard student prompt
    users = df.user.tolist() if "user" in df.columns else [STUDENT_USER.format(q=q) for q in df.Q]
    systems = df.system.tolist() if "system" in df.columns else [STUDENT_SYSTEM] * len(df)   # judging task
    pre = [tok(chat(tok, s, u), add_special_tokens=False)["input_ids"] for s, u in zip(systems, users)]
    tgt = [tok(t + "<|im_end|>", add_special_tokens=False)["input_ids"] for t in df.target]
    return [p + t for p, t in zip(pre, tgt)], [len(t) for t in tgt]


def collate(ids, tlen, idx, pad_id):
    L = max(len(ids[j]) for j in idx); K = max(tlen[j] for j in idx)
    x = torch.full((len(idx), L), pad_id, dtype=torch.long); a = torch.zeros((len(idx), L), dtype=torch.long)
    for r, j in enumerate(idx):
        n = len(ids[j]); x[r, L - n:] = torch.tensor(ids[j]); a[r, L - n:] = 1
    pos = (a.cumsum(1) - 1).clamp(min=0)
    y = x[:, -K:].clone()
    for r, j in enumerate(idx):
        y[r, : K - tlen[j]] = -100
    return x.cuda(), a.cuda(), pos.cuda(), y.cuda(), K


def loss_sum(model, x, a, pos, y, K):
    logits = model(input_ids=x, attention_mask=a, position_ids=pos, logits_to_keep=K + 1).logits[:, :-1].float()
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100,
                                             reduction="sum")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="debug only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CMVA_GPU_FRACTION", "0.70")))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    df = pd.read_parquet(args.data)
    ids, tlen = encode(tok, df)
    print(f"{args.data}: {len(ids):,} examples, {sum(map(len, ids)):,} tokens, target mean {np.mean(tlen):.1f}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=amp).cuda()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                                             task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                                    "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = math.ceil(len(ids) / args.bs); total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))
    step, t0, run, run_tok, skipped, hist = 0, time.time(), 0.0, 0, 0, []
    model.train()
    for ep in range(args.epochs):
        rng = np.random.default_rng(args.seed * 1000 + ep); perm = rng.permutation(len(ids))
        chunks = [sorted(perm[i:i + args.bs * 20], key=lambda j: len(ids[j])) for i in range(0, len(perm), args.bs * 20)]
        batches = [c[i:i + args.bs] for c in chunks for i in range(0, len(c), args.bs)]
        rng.shuffle(batches)
        for idx in batches:
            if step >= total:
                break
            n_tok = sum(tlen[j] for j in idx)
            for m0 in range(0, len(idx), args.micro):
                with torch.autocast("cuda", dtype=amp):
                    s = loss_sum(model, *collate(ids, tlen, idx[m0:m0 + args.micro], tok.pad_token_id))
                scaler.scale(s / n_tok).backward(); run += s.item()
            run_tok += n_tok
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            prev = scaler.get_scale(); scaler.step(opt); scaler.update()
            skipped += int(scaler.is_enabled() and scaler.get_scale() < prev)
            sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 25 == 0 or step == total:
                hist.append({"step": step, "train_loss": run / run_tok})
                print(f"  ep{ep} step {step}/{total} loss {run / run_tok:.4f} ({time.time() - t0:.0f}s) "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB skipped {skipped}", flush=True)
                run, run_tok = 0.0, 0
    model.save_pretrained(out / "adapter")
    info = {"args": vars(args), "examples": len(ids), "steps": step, "history": hist, "fp16_skipped_steps": skipped,
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(f"done in {info['minutes']} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
