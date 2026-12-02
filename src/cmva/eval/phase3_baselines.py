"""Phase 3 test — secondary, descriptive comparison with the prompted baselines (paper's Figure 2).

  python -m cmva.eval.phase3_baselines --split test --dirs kaggle/phase3test/output[:kaggle/phase3llama/output ...]

Each dir holds gen/<tag>_<split>.parquet and judge_scores/<tag>__<judge>.npy. CMVA-GS = mean over seeds 0-2 of the
per-row metric; every other run is compared as CMVA-GS minus run (95% cluster bootstrap over questions).
"""
import argparse
import json

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

JUDGES = [f"judge_{f}_B_s{50 + i}" for i, f in enumerate(FOUNDATIONS)]
REF = "worker_answer_reference"
METRICS = ["rouge1", "rouge2", "rougeL", "rougeL_multi", "align", "words"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="results/phase3/test_baselines")
    a = ap.parse_args()
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id")
    runs, idx = {}, None
    for d in a.dirs:
        d = ROOT / d
        row_ids = pd.read_parquet(d / "judge_scores/row_ids.parquet").row_id.to_numpy()
        idx = row_ids if idx is None else idx
        assert np.array_equal(idx, row_ids), f"{d}: row order differs"
        C = mic.loc[row_ids, [f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(float); k = C.sum(1)
        tags = [p.name[:-len(f"_{a.split}.parquet")] for p in sorted((d / "gen").glob(f"*_{a.split}.parquet"))] + [REF]
        for t in tags:
            if t in runs:
                continue
            J = np.stack([np.load(d / f"judge_scores/{t}__{j}.npy") for j in JUDGES], 1)
            al = np.full(len(row_ids), np.nan); al[k > 0] = (J * C).sum(1)[k > 0] / k[k > 0]
            if t == REF:
                tgt = mic.loc[row_ids, "worker_answer"].str.strip()
                runs[t] = pd.DataFrame({"align": al, "words": tgt.str.split().str.len().to_numpy()}, index=row_ids)
                continue
            g = pd.read_parquet(d / f"gen/{t}_{a.split}.parquet").set_index("row_id").loc[row_ids]
            runs[t] = pd.DataFrame({**{m: g[m].to_numpy() for m in METRICS[:4]}, "align": al,
                                    "words": g.pred.fillna("").str.split().str.len().to_numpy()}, index=row_ids)
    seeds = [f"cmva_s{s}" for s in range(3)]
    assert all(s in runs for s in seeds), "CMVA-GS seeds missing"
    cm = sum(runs[s] for s in seeds) / 3
    qid = mic.loc[idx, "qid"].to_numpy()
    rng = np.random.default_rng(0)
    res = {"rows": len(idx), "means": {}, "cmva_minus": {}}
    res["means"]["CMVA-GS (3-seed mean)"] = {m: float(np.nanmean(cm[m])) for m in METRICS}
    for t, df in runs.items():
        res["means"][t] = {m: (float(np.nanmean(df[m])) if m in df else None) for m in METRICS}
    for m in ("rougeL", "align"):
        valid = ~np.isnan(cm[m].to_numpy())
        uq, qi = np.unique(qid[valid], return_inverse=True); qn = np.bincount(qi, minlength=len(uq))
        Wb = np.stack([np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)) for _ in range(a.n_boot)])
        for t, df in runs.items():
            if t in seeds or m not in df:
                continue
            d = (cm[m] - df[m]).to_numpy()[valid]
            st = (Wb @ np.bincount(qi, weights=d, minlength=len(uq))) / (Wb @ qn)
            res["cmva_minus"].setdefault(m, {})[t] = {"delta": float(d.mean()),
                                                      "ci95": np.percentile(st, [2.5, 97.5]).tolist()}
    o = ROOT / a.out; o.parent.mkdir(parents=True, exist_ok=True)
    o.with_suffix(".json").write_text(json.dumps(res, indent=2))
    f = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
    L = [f"# Phase 3 — {a.split}: all conditions ({len(idx):,} rows); secondary/descriptive", "",
         "| run | ROUGE-1 | ROUGE-2 | ROUGE-L | ROUGE-L multi | judge alignment | words (mean) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for t, v in res["means"].items():
        L.append(f"| {t} | {f(v['rouge1'])} | {f(v['rouge2'])} | {f(v['rougeL'])} | {f(v['rougeL_multi'])} | "
                 f"{f(v['align'])} | {v['words']:.1f} |")
    L += ["", "CMVA-GS (3-seed mean) minus run, 95% cluster-bootstrap CI over questions:", "",
          "| run | Δ ROUGE-L [CI] | Δ judge alignment [CI] |", "|---|---|---|"]
    for t in runs:
        if t in seeds:
            continue
        r = res["cmva_minus"].get("rougeL", {}).get(t); j = res["cmva_minus"]["align"].get(t)
        g = lambda x: "—" if x is None else f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"  # noqa: E731
        L.append(f"| {t} | {g(r)} | {g(j)} |")
    o.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
