"""Phase 3 three-seed analysis.

  python -m cmva.eval.phase3_seeds --seed-dirs 0:kaggle/phase3/output/gen:kaggle/judgealign/output/judge_scores \
      1:kaggle/phase3s12/output/gen:kaggle/phase3s12/output/judge_scores 2:...

Per comparison X in {B3, B4, B5} and metric in {ROUGE-L, judge alignment a}:
  per-seed delta_s = mean over rows of (CMVA_s - X_s); headline = mean of delta_s over seeds with a cluster bootstrap over
  questions (same resampled questions for all seeds; per-row differences averaged over seeds).
  supports  iff headline > 0 and 95% CI excludes 0
  robust    iff also 98.33% CI (Bonferroni over 3 comparisons) excludes 0 and delta_s > 0 for every seed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

JUDGES = [f"judge_{f}_B_s{50 + i}" for i, f in enumerate(FOUNDATIONS)]
COMP = {"B3": "B3_no_agents_s{s}", "B4": "B4_no_profile_s{s}", "B5": "B5_cmva_shuffled_profile_s{s}"}
SECONDARY = {"profile_removed": "cmva_profile_removed_at_inference_s{s}"}


def load_seed(s: int, gen_dir: Path, scores_dir: Path, C: pd.DataFrame, split: str = "dev") -> dict:
    tags = {"cmva": f"cmva_s{s}", **{k: v.format(s=s) for k, v in {**COMP, **SECONDARY}.items()}}
    out = {}
    row_ids = pd.read_parquet(scores_dir / "row_ids.parquet").row_id.to_numpy()
    c = C.loc[row_ids].to_numpy().astype(float); k = c.sum(1)
    for key, tag in tags.items():
        if key in SECONDARY and not (gen_dir / f"{tag}_{split}.parquet").exists():
            continue                                   # secondary runs are optional (not run on test)
        g = pd.read_parquet(gen_dir / f"{tag}_{split}.parquet").set_index("row_id").loc[row_ids]
        J = np.stack([np.load(scores_dir / f"{tag}__{j}.npy") for j in JUDGES], 1)
        a = np.full(len(row_ids), np.nan)
        a[k > 0] = (J * c).sum(1)[k > 0] / k[k > 0]
        out[key] = pd.DataFrame({"rougeL": g.rougeL.to_numpy(), "align": a}, index=row_ids)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dirs", nargs="+", required=True, help="seed:gen_dir:scores_dir")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default="results/phase3/three_seed")
    args = ap.parse_args()
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id")
    C = mic[[f"c_{f}" for f in FOUNDATIONS]]
    seeds = {}
    for sd in args.seed_dirs:
        s, g, j = sd.split(":")
        seeds[int(s)] = load_seed(int(s), ROOT / g, ROOT / j, C, args.split)
    S = sorted(seeds)
    idx = seeds[S[0]]["cmva"].index
    for s in S:
        assert seeds[s]["cmva"].index.equals(idx), f"seed {s}: rows differ"
    qid = mic.loc[idx, "qid"].to_numpy()
    rng = np.random.default_rng(0)
    res = {"seeds": S, "rows": len(idx), "means": {}, "comparisons": {}}
    sec = [x for x in SECONDARY if all(x in seeds[s] for s in S)]
    for key in ["cmva", *COMP, *sec]:
        res["means"][key] = {m: {str(s): float(np.nanmean(seeds[s][key][m])) for s in S} for m in ("rougeL", "align")}
    for m in ("rougeL", "align"):
        valid = ~np.isnan(seeds[S[0]]["cmva"][m].to_numpy())
        uq, qi = np.unique(qid[valid], return_inverse=True)
        qn = np.bincount(qi, minlength=len(uq))
        W = np.stack([np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)) for _ in range(args.n_boot)])
        for x in [*COMP, *sec]:
            D = np.stack([(seeds[s]["cmva"][m] - seeds[s][x][m]).to_numpy()[valid] for s in S])   # (seeds, rows)
            per = D.mean(1); dbar = D.mean(0)
            st = (W @ np.bincount(qi, weights=dbar, minlength=len(uq))) / (W @ qn)
            ci95 = np.percentile(st, [2.5, 97.5]); cib = np.percentile(st, [100 * 0.05 / 6, 100 - 100 * 0.05 / 6])  # 98.33%: 0.05/3, two-sided
            sup = bool(dbar.mean() > 0 and ci95[0] > 0)
            res["comparisons"].setdefault(m, {})[f"cmva - {x}"] = {
                "headline": float(dbar.mean()), "ci95": ci95.tolist(), "ci9833": cib.tolist(),
                "per_seed": {str(s): float(v) for s, v in zip(S, per)},
                "sd_across_seeds": float(per.std(ddof=1)) if len(S) > 1 else None,
                "supports": sup if x in COMP else None,
                "robust": bool(sup and cib[0] > 0 and (per > 0).all()) if x in COMP else None}
    o = ROOT / args.out; o.parent.mkdir(parents=True, exist_ok=True)
    o.with_suffix(".json").write_text(json.dumps(res, indent=2))
    L = [f"# Phase 3 — {len(S)}-seed analysis ({args.split}; seeds {', '.join(map(str, S))}; {len(idx):,} rows)", "",
         "Agents fixed at round 0.", "",
         "| run | ROUGE-L (per seed) | alignment a (per seed) |", "|---|---|---|"]
    for key, v in res["means"].items():
        L.append(f"| {key} | {' / '.join(f'{x:.4f}' for x in v['rougeL'].values())} | "
                 f"{' / '.join(f'{x:.4f}' for x in v['align'].values())} |")
    for m, name in (("rougeL", "ROUGE-L"), ("align", "judge alignment a")):
        L += ["", f"**{name}** — CMVA-GS minus X:", "",
              "| comparison | headline Δ | 95% CI | 98.33% CI | per seed | SD | supports | robust |",
              "|---|---:|---|---|---|---:|---|---|"]
        for c, v in res["comparisons"][m].items():
            sd = "—" if v["sd_across_seeds"] is None else f"{v['sd_across_seeds']:.4f}"
            yn = lambda b: "—" if b is None else ("yes" if b else "no")  # noqa: E731
            L.append(f"| {c} | {v['headline']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} | "
                     f"{v['ci9833'][0]:+.4f} to {v['ci9833'][1]:+.4f} | "
                     f"{' / '.join(f'{x:+.4f}' for x in v['per_seed'].values())} | {sd} | {yn(v['supports'])} | "
                     f"{yn(v['robust'])} |")
    o.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
