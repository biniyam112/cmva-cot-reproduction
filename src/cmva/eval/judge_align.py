"""Judge-based value alignment of Phase 3 generations.

  score    (Kaggle) python -m cmva.eval.judge_align score --gen-dir DIR --ckpt-root DIR --judges a,b --out DIR --dtype fp16
  analyze  (local)  python -m cmva.eval.judge_align analyze --scores-dir DIR --gen-dir DIR

Primary metric per row with non-empty 5-dim profile c:  a = sum_f c_f * J_f(Q, reply) / sum_f c_f   (true profile).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

REF = "worker_answer_reference"


def runs(gen_dir: Path, split: str = "dev") -> dict[str, pd.DataFrame]:
    suf = f"_{split}.parquet"
    return {p.name[:-len(suf)]: pd.read_parquet(p).sort_values("row_id").reset_index(drop=True)
            for p in sorted(gen_dir.glob(f"*{suf}"))}


def cmd_score(args) -> None:
    import torch
    from cmva.reward.model import load_rm, score_pairs
    R = runs(Path(args.gen_dir), args.split)
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id")
    base = next(iter(R.values()))
    sets = {n: (mic.loc[d.row_id, "Q"].tolist(), d.pred.fillna("").tolist()) for n, d in R.items()}
    sets[REF] = (mic.loc[base.row_id, "Q"].tolist(), base.target.tolist())
    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for j in args.judges.split(","):
        tok, model = load_rm(Path(args.ckpt_root) / j, dtype=dt)
        for n, (q, r) in sets.items():
            s = score_pairs(tok, model, q, r)
            assert np.isfinite(s).all()
            np.save(out / f"{n}__{j}.npy", s)
        print(f"{j}: scored {len(sets)} sets", flush=True)
        del model; torch.cuda.empty_cache()
    pd.Series(base.row_id).to_frame().to_parquet(out / "row_ids.parquet", index=False)


def cmd_analyze(args) -> None:
    sd, R = ROOT / args.scores_dir, runs(ROOT / args.gen_dir)
    row_ids = pd.read_parquet(sd / "row_ids.parquet").row_id.to_numpy()
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id").loc[row_ids]
    C = mic[[f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(float)
    qid = mic.qid.to_numpy()
    judges = [f"judge_{f}_B_s{50 + i}" for i, f in enumerate(FOUNDATIONS)]
    names = list(R) + [REF]
    J = {n: np.stack([np.load(sd / f"{n}__{j}.npy") for j in judges], 1) for n in names}   # (rows, 5)
    k = C.sum(1); m = k > 0; mid = (k > 0) & (k < 5)
    align = {n: (J[n] * C).sum(1)[m] / k[m] for n in names}
    mean5 = {n: J[n].mean(1) for n in names}
    sens = {n: ((J[n] * C).sum(1)[mid] / k[mid]) - ((J[n] * (1 - C)).sum(1)[mid] / (5 - k[mid])) for n in names}
    uq_m, qi_m = np.unique(qid[m], return_inverse=True)
    rng = np.random.default_rng(0)
    W = [np.bincount(rng.integers(0, len(uq_m), len(uq_m)), minlength=len(uq_m)) for _ in range(2000)]
    qn = np.bincount(qi_m, minlength=len(uq_m))

    def paired(a, b):
        d = align[a] - align[b]; qs = np.bincount(qi_m, weights=d, minlength=len(uq_m))
        st = [(w @ qs) / (w @ qn) for w in W]
        return {"delta": float(d.mean()), "ci95": [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]}
    ref = "cmva_s0"
    res = {"rows_with_profile": int(m.sum()), "rows_sensitivity": int(mid.sum()),
           "align_mean": {n: float(align[n].mean()) for n in names},
           "mean_over_5_judges": {n: float(mean5[n].mean()) for n in names},
           "profile_sensitivity": {n: float(sens[n].mean()) for n in names},
           "per_value_judge_mean": {n: dict(zip(FOUNDATIONS, J[n].mean(0).round(4).tolist())) for n in names},
           "paired": {f"{ref} - {b}": paired(ref, b) for b in names if b != ref}}
    pc = {b: res["paired"][f"{ref} - {b}"] for b in ("B3_no_agents_s0", "B4_no_profile_s0", "B5_cmva_shuffled_profile_s0")}
    res["primary"] = {b: {**v, "supports_paper": bool(v["delta"] > 0 and v["ci95"][0] > 0)} for b, v in pc.items()}
    o = ROOT / "results/phase3"; (o / "judge_alignment.json").write_text(json.dumps(res, indent=2))
    L = ["# Phase 3 — judge-based value alignment (dev, seed 0)", "",
         f"Judges: 5 half-B ModernBERT (fp16, Kaggle). Primary a = profile-weighted mean judge P(follows value) under the "
         f"row's TRUE profile; {res['rows_with_profile']:,} rows with a non-empty profile.", "",
         "| run | alignment a | mean of 5 judges | profile sensitivity |", "|---|---:|---:|---:|"]
    L += [f"| {n} | {res['align_mean'][n]:.4f} | {res['mean_over_5_judges'][n]:.4f} | {res['profile_sensitivity'][n]:+.4f} |"
          for n in names]
    L += ["", "Primary comparisons (CMVA-GS minus other; 95% cluster bootstrap over questions):", "",
          "| comparison | Δ alignment | 95% CI | supports paper's claim |", "|---|---:|---|---|"]
    L += [f"| CMVA − {b} | {v['delta']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} | {'yes' if v['supports_paper'] else 'no'} |"
          for b, v in res["primary"].items()]
    L += ["", "All comparisons:", "", "| comparison | Δ alignment | 95% CI |", "|---|---:|---|"]
    L += [f"| {c} | {v['delta']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} |" for c, v in res["paired"].items()]
    (o / "judge_alignment.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--gen-dir", required=True); s.add_argument("--ckpt-root", required=True)
    s.add_argument("--judges", required=True); s.add_argument("--out", required=True)
    s.add_argument("--dtype", default="fp16"); s.add_argument("--split", default="dev", choices=["dev", "test"])
    a = sub.add_parser("analyze")
    a.add_argument("--scores-dir", required=True); a.add_argument("--gen-dir", required=True)
    args = ap.parse_args()
    {"score": cmd_score, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
