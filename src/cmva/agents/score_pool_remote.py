"""Score every chunk of the canonical candidate pool with a list of RM/judge checkpoints (used on Kaggle).

  python -m cmva.agents.score_pool_remote --ckpt-root DIR --models rm_care_A_s10,judge_care_B_s50 --out DIR --dtype fp16

Writes <out>/<model>/<chunk>.npy (float32 P(follows value)), resumable per (model, chunk). Same scoring function as the
local pipeline (cmva.reward.model.score_pairs); only device/dtype differ.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cmva import ROOT
from cmva.reward.model import load_rm, score_pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--models", required=True, help="comma-separated checkpoint directory names")
    ap.add_argument("--pool-dir", default="data/generated/pool_qwen3-0.6b_n8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    chunks = sorted((ROOT / args.pool_dir).glob("chunk_*.parquet"))
    assert chunks, "no pool chunks found"
    for name in args.models.split(","):
        d = Path(args.out) / name; d.mkdir(parents=True, exist_ok=True)
        todo = [c for c in chunks if not (d / (c.stem + ".npy")).exists()]
        if not todo:
            continue
        t0 = time.time(); tok, model = load_rm(Path(args.ckpt_root) / name, dtype=dt)
        for c in todo:
            df = pd.read_parquet(c)
            s = score_pairs(tok, model, df.Q.tolist(), df.text.tolist())
            assert np.isfinite(s).all(), f"non-finite scores: {name} {c.stem}"
            np.save(d / (c.stem + ".npy"), s)
        print(f"{name}: {len(todo)} chunks in {time.time() - t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
