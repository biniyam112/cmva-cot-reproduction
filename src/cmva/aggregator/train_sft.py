"""LoRA SFT of the contextual aggregator (CMVA-GS) and its SFT baselines B3-B5 on Qwen3-0.6B.

  python -m cmva.aggregator.train_sft --mode cmva --grad-ckpt --out ~/cmva/ckpt/agg/cmva_s0

Tree packing (exact): MIC has ~3.2 rows per question that share the prompt prefix (system + message + 5 candidate
replies, ~250 tokens) and differ only in a short per-row suffix (profile line + instruction + target, ~25 tokens).
Each question is packed ONCE as  prefix | branch_1 | branch_2 | ...  with a 4D attention mask (a branch attends to the
prefix and to itself, causally) and per-branch position ids that continue from the prefix. Every row therefore sees
exactly the context it would see alone (verified numerically, scripts check), at ~2.6x fewer tokens.
Loss = mean token cross-entropy over target tokens (+ <|im_end|>); logits only at target positions.
Model selection / early stopping on dev loss (fixed dev subset, packed the same way).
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
import torch.utils.checkpoint
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from cmva.aggregator.data import MODES, chat_prefix, load_rows, split_prompt

AMP = torch.bfloat16  # set from --dtype in main(); fp16 (e.g. Kaggle T4, no bf16) adds dynamic loss scaling
CE_CHUNK = 512        # target tokens per lm_head/cross-entropy chunk (memory only; the loss is unchanged)


def encode_groups(tok, df, max_len: int, check_tokenization: bool = True):
    """-> list of groups {prefix: ids, branches: [ids], tlen: [int]} (one group per question)."""
    groups = []
    n_mismatch = 0
    # group by exact shared text: a qid (normalised question hash) can cover raw-text variants (case/whitespace)
    for _, g in df.groupby(["qid", "shared_user"], sort=False):
        pre_str = None; branches, tl = [], []
        for shared, row, target in zip(g.shared_user, g.row_user, g.target):
            p, s = split_prompt(tok, shared, row)
            assert pre_str is None or p == pre_str, "rows of one question must share the prefix"
            pre_str = p
            s_ids = tok(s, add_special_tokens=False)["input_ids"]
            t_ids = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
            branches.append(s_ids + t_ids); tl.append(len(t_ids))
            if check_tokenization:  # packed tokens must equal the tokens of the plain (inference-time) prompt
                full = tok(chat_prefix(tok, shared + row), add_special_tokens=False)["input_ids"]
                n_mismatch += full != tok(p, add_special_tokens=False)["input_ids"] + s_ids
        p_ids = tok(pre_str, add_special_tokens=False)["input_ids"]
        assert all(len(p_ids) + len(b) <= max_len for b in branches), f"a row exceeds max_len={max_len}"
        groups.append({"prefix": p_ids, "branches": branches, "tlen": tl})
    assert n_mismatch == 0, f"{n_mismatch} rows tokenize differently when split; packing would not be exact"
    return groups


def glen(g) -> int:
    return len(g["prefix"]) + sum(map(len, g["branches"]))


def collate(groups, idx, pad_id):
    L = max(glen(groups[j]) for j in idx); B = len(idx)
    x = torch.full((B, L), pad_id, dtype=torch.long)
    pos = torch.zeros((B, L), dtype=torch.long)
    seg = torch.full((B, L), -2, dtype=torch.long)           # -1 prefix, i branch i, -2 padding
    bi, hi, lab = [], [], []
    for r, j in enumerate(idx):
        g = groups[j]; P = len(g["prefix"])
        x[r, :P] = torch.tensor(g["prefix"]); pos[r, :P] = torch.arange(P); seg[r, :P] = -1
        s = P
        for i, (b, t) in enumerate(zip(g["branches"], g["tlen"])):
            n = len(b)
            x[r, s:s + n] = torch.tensor(b); pos[r, s:s + n] = torch.arange(P, P + n); seg[r, s:s + n] = i
            for k in range(s + n - t, s + n):                # target token k is predicted from hidden state k-1
                bi.append(r); hi.append(k - 1); lab.append(b[k - s])
            s += n
    causal = torch.ones(L, L, dtype=torch.bool).tril()
    same = seg[:, :, None] == seg[:, None, :]
    key_prefix = (seg == -1)[:, None, :]
    key_real = (seg != -2)[:, None, :]
    mask = causal & (same | key_prefix) & key_real
    eye = torch.eye(L, dtype=torch.bool)[None]
    mask |= eye & (seg == -2)[:, :, None]                    # padding queries attend to themselves (no NaN rows)
    return (x.cuda(), mask[:, None].cuda(), pos.cuda(),
            torch.tensor(bi).cuda(), torch.tensor(hi).cuda(), torch.tensor(lab).cuda())


def token_loss_sum(model, x, mask, pos, bi, hi, lab):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    h = base.model(input_ids=x, attention_mask=mask, position_ids=pos).last_hidden_state[bi, hi]
    # Chunked + checkpointed lm_head/CE: same sum, but full-vocab logits (151K wide) exist for only CE_CHUNK target
    # tokens at a time. Needed for CoT targets (H3), which have ~6x more target tokens than plain replies.
    def ce(hc, lc):
        return torch.nn.functional.cross_entropy(base.lm_head(hc).float(), lc, reduction="sum")
    tot = sum(torch.utils.checkpoint.checkpoint(ce, h[i:i + CE_CHUNK], lab[i:i + CE_CHUNK], use_reentrant=False)
              for i in range(0, len(lab), CE_CHUNK))
    return tot, int(lab.numel())


def micro_batches(groups, idx, token_budget: int):
    idx = sorted(idx, key=lambda j: glen(groups[j]))
    cur = []
    for j in idx:
        if cur and max(glen(groups[k]) for k in cur + [j]) * (len(cur) + 1) > token_budget:
            yield cur; cur = []
        cur.append(j)
    if cur:
        yield cur


@torch.no_grad()
def eval_loss(model, groups, pad_id, token_budget: int) -> float:
    model.eval(); tot, n = 0.0, 0
    for mb in micro_batches(groups, list(range(len(groups))), token_budget):
        with torch.autocast("cuda", dtype=AMP):
            s, k = token_loss_sum(model, *collate(groups, mb, pad_id))
        tot += s.item(); n += k
    model.train()
    return tot / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="cmva", choices=MODES)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--agents-file", default="data/generated/agents_bon_n8_r0.parquet")
    ap.add_argument("--max-train", type=int, default=0, help="subsample train rows (0 = all 88,587)")
    ap.add_argument("--dev-rows", type=int, default=2000, help="fixed dev subset for loss / early stopping")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--bs-groups", type=int, default=10, help="questions per optimizer step (~3.2 rows each)")
    ap.add_argument("--micro-tokens", type=int, default=2400, help="padded tokens per micro-batch (memory)")
    ap.add_argument("--max-len", type=int, default=1024, help="guard only: max single-row length (never truncates)")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=250, help="optimizer steps")
    ap.add_argument("--patience", type=int, default=4, help="evals without dev-loss improvement before stopping")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"],
                    help="frozen-base / autocast dtype; fp16 uses dynamic loss scaling (LoRA weights stay fp32)")
    ap.add_argument("--seed", type=int, default=0, help="training seed (init, dropout, batch order)")
    ap.add_argument("--data-seed", type=int, default=0,
                    help="subsample seed; fixed across conditions and training seeds so all runs see the same rows")
    ap.add_argument("--cot-file", default=None,
                    help="H3 / CoT-CA: teacher rationales (cot_teacher.py); target = 'Consequences: ...\\nReply: ...'")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global AMP
    AMP = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("CMVA_GPU_FRACTION", "0.70")))
    out = Path(args.out).expanduser(); out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    assert args.mode != "shuffled_profile", "B5 is an inference-time ablation; not trained"
    tr = load_rows("train", args.mode, args.agents_file, seed=args.data_seed, max_rows=args.max_train, cot_file=args.cot_file)
    dv = load_rows("dev", args.mode, args.agents_file, seed=0, max_rows=args.dev_rows,  # same dev subset for all runs
                   cot_file=args.cot_file)
    t_enc = time.time()
    G, DG = encode_groups(tok, tr, args.max_len), encode_groups(tok, dv, args.max_len)
    rows = sum(len(g["branches"]) for g in G)
    unpacked = sum(len(g["branches"]) * len(g["prefix"]) + sum(map(len, g["branches"])) for g in G)
    print(f"[{args.mode}] train={rows:,} rows in {len(G):,} questions; {sum(map(glen, G)):,} packed tokens "
          f"(unpacked {unpacked:,}); dev={sum(len(g['branches']) for g in DG):,} rows; encode {time.time() - t_enc:.0f}s",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=AMP).cuda()
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in params) / 1e6:.1f}M ({params[0].dtype})", flush=True)

    def batches(epoch_seed):
        rng = np.random.default_rng(epoch_seed); perm = rng.permutation(len(G))
        yield from (perm[i : i + args.bs_groups].tolist() for i in range(0, len(perm), args.bs_groups))

    steps_per_epoch = math.ceil(len(G) / args.bs_groups)
    total = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP == torch.float16))
    n_skipped = 0

    hist, best, bad, step, t0, run, run_tok, done_rows = [], float("inf"), 0, 0, time.time(), 0.0, 0, 0
    d0 = eval_loss(model, DG, tok.pad_token_id, args.micro_tokens * 2)
    hist.append({"step": 0, "dev_loss": d0}); print(f"  step 0 dev_loss {d0:.4f}", flush=True)
    model.train(); stop = False
    for ep in range(math.ceil(args.epochs)):
        for idx in batches(args.seed * 1000 + ep):
            if step >= total:
                stop = True; break
            n_tok = sum(sum(G[j]["tlen"]) for j in idx)       # mean over target tokens of the effective batch
            for mb in micro_batches(G, idx, args.micro_tokens):
                with torch.autocast("cuda", dtype=AMP):
                    s, _ = token_loss_sum(model, *collate(G, mb, tok.pad_token_id))
                scaler.scale(s / n_tok).backward(); run += s.item()
            run_tok += n_tok; done_rows += sum(len(G[j]["branches"]) for j in idx)
            scaler.unscale_(opt)                              # no-op when scaling is disabled (bf16)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(opt); scaler.update()
            n_skipped += int(scaler.is_enabled() and scaler.get_scale() < prev_scale)  # overflow -> step skipped
            sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 50 == 0:
                el = time.time() - t0
                print(f"  ep{ep} step {step}/{total} loss {run / run_tok:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"({el:.0f}s, {done_rows / el:.1f} rows/s) mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                      + (f" scale {scaler.get_scale():.0f} skipped {n_skipped}" if scaler.is_enabled() else ""),
                      flush=True); run, run_tok = 0.0, 0
            if step % args.eval_every == 0 or step == total:
                d = eval_loss(model, DG, tok.pad_token_id, args.micro_tokens * 2)
                hist.append({"step": step, "dev_loss": d, "minutes": round((time.time() - t0) / 60, 1)})
                improved = d < best - 1e-4
                print(f"  step {step} dev_loss {d:.4f}{'  *best' if improved else ''}", flush=True)
                if improved:
                    best, bad = d, 0; model.save_pretrained(out / "adapter_best")
                else:
                    bad += 1
                    if bad >= args.patience:
                        print(f"  early stop: no dev improvement in {bad} evals", flush=True); stop = True; break
        if stop:
            break

    info = {"args": vars(args), "train_rows": rows, "train_questions": len(G), "steps": step, "history": hist,
            "best_dev_loss": best, "dev_loss_step0": d0, "minutes": round((time.time() - t0) / 60, 1),
            "dtype": args.dtype, "fp16_skipped_steps": n_skipped,
            "versions": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(f"done in {info['minutes']} min, {step} steps, best dev loss {best:.4f} (step-0 {d0:.4f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
