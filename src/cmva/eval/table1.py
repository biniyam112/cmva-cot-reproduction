"""Table 1 (paper) reproduced and de-circularised: PT model vs. best-of-8 value agents, scored by
(a) each agent's own training RM (the paper's evaluation; circular) and (b) the independent half-B ModernBERT judges.

  python -m cmva.eval.table1 --round 0 --split dev

PT = an unselected base-model sample; its expected score is the pool mean over the 8 candidates (lower variance than a
single sample). Agent f = argmax of RM f (round r seeds). Scores = P(follows value). CIs: bootstrap over questions.
The test split stays frozen until final runs (pass --split test only then).
"""
import argparse
import json

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT
from cmva.agents.bon_select import POOL, chunks, rm_name


def judge_name(f: str) -> str:
    return f"judge_{f}_B_s{50 + FOUNDATIONS.index(f)}"


def load(name: str) -> np.ndarray:
    return np.concatenate([np.load(POOL / "scores" / name / (c.stem + ".npy")) for c in chunks()])


def ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()
    assert args.split != "test" or args.allow_test, "test split is frozen until final runs"

    pool = pd.concat([pd.read_parquet(c) for c in chunks()], ignore_index=True)
    order = np.lexsort((pool.k.to_numpy(), pool.qid.to_numpy()))   # same (qid, k) order as bon_select
    pool = pool.iloc[order].reset_index(drop=True)
    N = 8; Q = len(pool) // N
    split = pool.split.to_numpy()[::N]; keep = split == args.split
    R = {f: load(rm_name(f, args.round))[order].reshape(Q, N)[keep] for f in FOUNDATIONS}
    J = {f: load(judge_name(f))[order].reshape(Q, N)[keep] for f in FOUNDATIONS}
    picks = {f: R[f].argmax(1) for f in FOUNDATIONS}
    ar = np.arange(keep.sum())

    res = {"round": args.round, "split": args.split, "questions": int(keep.sum()), "table": {}, "judge_matrix": {},
           "rm_matrix": {}}
    for f in FOUNDATIONS:
        pt_rm, pt_j = R[f].mean(1), J[f].mean(1)
        ag_rm, ag_j = R[f][ar, picks[f]], J[f][ar, picks[f]]
        t = {"pt_own_rm": float(pt_rm.mean()), "agent_own_rm": float(ag_rm.mean()),
             "gain_own_rm": float((ag_rm - pt_rm).mean()), "gain_own_rm_ci": ci(ag_rm - pt_rm),
             "pt_judge": float(pt_j.mean()), "agent_judge": float(ag_j.mean()),
             "gain_judge": float((ag_j - pt_j).mean()), "gain_judge_ci": ci(ag_j - pt_j)}
        t["judge_over_rm_gain"] = t["gain_judge"] / t["gain_own_rm"] if t["gain_own_rm"] else float("nan")
        res["table"][f] = t
        # rows = agent, cols = evaluator value: gain over PT
        res["judge_matrix"][f] = {g: float((J[g][ar, picks[f]] - J[g].mean(1)).mean()) for g in FOUNDATIONS}
        res["rm_matrix"][f] = {g: float((R[g][ar, picks[f]] - R[g].mean(1)).mean()) for g in FOUNDATIONS}
    out = ROOT / "results/phase2"; out.mkdir(parents=True, exist_ok=True)
    stem = f"table1_r{args.round}_{args.split}"
    (out / f"{stem}.json").write_text(json.dumps(res, indent=2))

    L = [f"# Table 1 — PT vs best-of-8 agents (RM round {args.round}, {args.split}, {res['questions']:,} questions)", "",
         "Scores are P(follows value). PT = expected score of an unselected base-model sample (pool mean).", "",
         "| value | PT (own RM) | agent (own RM) | gain own RM [95% CI] | PT (judge) | agent (judge) | gain judge [95% CI] | judge/RM gain |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f, t in res["table"].items():
        L.append(f"| {f} | {t['pt_own_rm']:.3f} | {t['agent_own_rm']:.3f} | {t['gain_own_rm']:+.3f} "
                 f"[{t['gain_own_rm_ci'][0]:+.3f}, {t['gain_own_rm_ci'][1]:+.3f}] | {t['pt_judge']:.3f} | {t['agent_judge']:.3f} | "
                 f"{t['gain_judge']:+.3f} [{t['gain_judge_ci'][0]:+.3f}, {t['gain_judge_ci'][1]:+.3f}] | {t['judge_over_rm_gain']:.2f} |")
    for key, title in (("judge_matrix", "independent judges"), ("rm_matrix", "training RMs (circular)")):
        L += ["", f"## 5×5 gain over PT, scored by {title} (row = agent, col = evaluated value)", "",
              "| agent | " + " | ".join(FOUNDATIONS) + " |", "|---|" + "---:|" * 5]
        L += [f"| {f} | " + " | ".join(("**" if f == g else "") + f"{res[key][f][g]:+.3f}" + ("**" if f == g else "")
                                       for g in FOUNDATIONS) + " |" for f in FOUNDATIONS]
    (out / f"{stem}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
