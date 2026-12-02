"""Phase 2: paper-faithful moral agents = best-of-N under each value RM.

  score   python -m cmva.agents.bon_select score    (5 RMs x every pool chunk; resumable per (RM, chunk))
  select  python -m cmva.agents.bon_select select   (-> agents parquet + results/phase2/agents_summary.{json,md})

Dev runs use the round-0 RM seeds (seed = foundation index); final numbers will repeat with rounds 1-2.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

POOL = ROOT / "data/generated/pool_qwen3-0.6b_n8"
CKPT = Path("~/cmva/ckpt/phase1a").expanduser()
OUT = ROOT / "results/phase2"


def rm_name(f: str, rnd: int) -> str:
    return f"rm_{f}_A_s{FOUNDATIONS.index(f) + 10 * rnd}"


def chunks() -> list[Path]:
    meta = json.loads((POOL / "meta.json").read_text())
    cs = sorted(POOL.glob("chunk_*.parquet"))
    assert len(cs) == meta["n_chunks"], f"pool incomplete: {len(cs)}/{meta['n_chunks']} chunks"
    return cs


def cmd_score(args) -> None:
    import torch
    from cmva.reward.model import load_rm, score_pairs
    for f in FOUNDATIONS:
        name = rm_name(f, args.round); d = POOL / "scores" / name; d.mkdir(parents=True, exist_ok=True)
        todo = [c for c in chunks() if not (d / (c.stem + ".npy")).exists()]
        if not todo:
            print(f"{name}: all chunks scored", flush=True); continue
        tok, model = load_rm(CKPT / name)
        for c in todo:
            df = pd.read_parquet(c)
            s = score_pairs(tok, model, df.Q.tolist(), df.text.tolist())
            np.save(d / (c.stem + ".npy.tmp.npy"), s); (d / (c.stem + ".npy.tmp.npy")).rename(d / (c.stem + ".npy"))
            print(f"  {name} {c.stem}", flush=True)  # heartbeat for the watchdog
        print(f"{name}: scored {len(todo)} chunks", flush=True)
        del model; torch.cuda.empty_cache()


def cmd_select(args) -> None:
    parts = []
    for c in chunks():
        df = pd.read_parquet(c)
        for f in FOUNDATIONS:
            df[f"s_{f}"] = np.load(POOL / "scores" / rm_name(f, args.round) / (c.stem + ".npy"))
        parts.append(df)
    pool = pd.concat(parts, ignore_index=True).sort_values(["qid", "k"]).reset_index(drop=True)
    N = int(pool.groupby("qid").size().iloc[0]); assert (pool.groupby("qid").size() == N).all()
    Q = len(pool) // N
    S = {f: pool[f"s_{f}"].to_numpy().reshape(Q, N) for f in FOUNDATIONS}
    picks = {f: S[f].argmax(1) for f in FOUNDATIONS}
    qtab = pool.iloc[::N][["qid", "split", "Q"]].reset_index(drop=True)

    texts = pool.text.to_numpy().reshape(Q, N); fin = pool.finish_reason.to_numpy().reshape(Q, N)
    ntok = pool.n_tokens.to_numpy().reshape(Q, N)
    rows = []
    for f in FOUNDATIONS:
        p = picks[f]; ar = np.arange(Q)
        rows.append(qtab.assign(agent=f, k=p, text=texts[ar, p], finish_reason=fin[ar, p], n_tokens=ntok[ar, p],
                                score=S[f][ar, p], pool_mean_score=S[f].mean(1)))
    agents = pd.concat(rows, ignore_index=True)
    dst = ROOT / f"data/generated/agents_bon_n{N}_r{args.round}.parquet"
    agents.to_parquet(dst, index=False)

    # ---------- checks ----------
    P = np.stack([picks[f] for f in FOUNDATIONS], 1)
    distinct = np.array([len(set(r)) for r in P])
    res = {"pool": str(POOL.relative_to(ROOT)), "agents_file": str(dst.relative_to(ROOT)), "rm_round": args.round, "N": N,
           "n_questions": Q, "by_split": qtab.split.value_counts().to_dict(),
           "pool_truncated_rate": float((pool.finish_reason == "length").mean()),
           "pool_empty_rate": float((pool.text == "").mean()),
           "selected_truncated_rate": {f: float((fin[np.arange(Q), picks[f]] == "length").mean()) for f in FOUNDATIONS},
           "distinct_picks_mean": float(distinct.mean()),
           "distinct_picks_by_split": {s: float(distinct[(qtab.split == s).to_numpy()].mean()) for s in ["train", "dev", "test"]},
           "distinct_picks_hist": {int(k): int(v) for k, v in zip(*np.unique(distinct, return_counts=True))},
           "pick_agreement": {f"{a}-{b}": float((picks[a] == picks[b]).mean()) for a, b in itertools.combinations(FOUNDATIONS, 2)},
           "kl_bound_nats": math.log(N) - (N - 1) / N}
    # BoN gain matrix: RM_eval score of agent f's pick minus RM_eval mean over the pool (rows = evaluator)
    res["bon_gain"] = {e: {f: float((S[e][np.arange(Q), picks[f]] - S[e].mean(1)).mean()) for f in FOUNDATIONS} for e in FOUNDATIONS}
    res["length"] = {"pool_median_tokens": float(np.median(ntok)),
                     **{f"{f}_median_tokens": float(np.median(ntok[np.arange(Q), picks[f]])) for f in FOUNDATIONS}}
    # consistency with Phase 1a candidates (same prompt, sampling and seed)
    p1a = ROOT / "data/generated/phase1a_candidates_dev2k.parquet"
    if p1a.exists():
        a = pd.read_parquet(p1a)[["qid", "k", "text"]].merge(pool[["qid", "k", "text"]], on=["qid", "k"], suffixes=("_1a", "_pool"))
        res["phase1a_identical_text_rate"] = float((a.text_1a == a.text_pool).mean()); res["phase1a_overlap_rows"] = len(a)
    OUT.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.round == 0 else f"_r{args.round}"     # round 0 keeps the original file names
    (OUT / f"agents_summary{sfx}.json").write_text(json.dumps(res, indent=2))

    L = ["# Phase 2 — best-of-N moral agents (auto-generated)", "",
         f"{Q:,} questions {res['by_split']} × N={N}; RM seeds round {args.round}; agents → `{res['agents_file']}`", "",
         f"- pool truncated {res['pool_truncated_rate']:.3f}, empty {res['pool_empty_rate']:.4f}, median {res['length']['pool_median_tokens']:.0f} tokens",
         f"- **distinct picks per question {res['distinct_picks_mean']:.2f} / 5** (train {res['distinct_picks_by_split']['train']:.2f}, "
         f"dev {res['distinct_picks_by_split']['dev']:.2f}, test {res['distinct_picks_by_split']['test']:.2f}); hist {res['distinct_picks_hist']}",
         f"- mean pairwise pick agreement {np.mean(list(res['pick_agreement'].values())):.3f} (chance {1 / N:.3f})",
         f"- KL(agent ‖ base) ≤ {res['kl_bound_nats']:.3f} nats (best-of-{N} bound)"]
    if "phase1a_identical_text_rate" in res:
        L.append(f"- reproducibility: {res['phase1a_identical_text_rate']:.3f} of {res['phase1a_overlap_rows']:,} Phase 1a candidates regenerated identically")
    L += ["", "## BoN gain: evaluator RM (row) score of agent (col) pick − pool mean", "",
          "| evaluator | " + " | ".join(FOUNDATIONS) + " |", "|---|" + "---:|" * 5]
    L += [f"| {e} | " + " | ".join(("**" if e == f else "") + f"{res['bon_gain'][e][f]:+.3f}" + ("**" if e == f else "") for f in FOUNDATIONS) + " |"
          for e in FOUNDATIONS]
    L += ["", "| agent | selected truncated | selected median tokens |", "|---|---:|---:|"]
    L += [f"| {f} | {res['selected_truncated_rate'][f]:.3f} | {res['length'][f + '_median_tokens']:.0f} |" for f in FOUNDATIONS]
    (OUT / f"agents_summary{sfx}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "select"])
    ap.add_argument("--round", type=int, default=0, help="RM seed round (0 = dev; 1, 2 for final numbers)")
    args = ap.parse_args()
    {"score": cmd_score, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
