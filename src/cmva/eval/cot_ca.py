"""H3 / CoT-CA analysis. Dev split, seed 0, paired by row, cluster bootstrap over
questions.

  python -m cmva.eval.cot_ca

Primary   Δ1 = CoT-CA − cmva_s0 (ROUGE-L): 'CoT helps' iff Δ1 >= +0.010 and CI excludes 0; 'CoT hurts' iff
          Δ1 <= −0.010 and CI excludes 0; else 'no meaningful effect'.
Attrib.   Δ2 = CoT-CA − CoT-B3: 'aggregation matters once CoT is added' iff Δ2 >= +0.005 and CI excludes 0.
Reported  Δ3 = CoT-B3 − B3_s0 (CoT without agents); judge alignment for all; reply length; marker-missing rate.
"""
import json

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

NEW, OLD = ROOT / "kaggle/cotca/output", ROOT / "kaggle/phase3/output"
SRC = {"cmva_s0": (OLD / "gen", ROOT / "kaggle/judgealign/output/judge_scores"),
       "B3_no_agents_s0": (OLD / "gen", ROOT / "kaggle/judgealign/output/judge_scores"),
       "cotca_s0": (NEW / "gen", NEW / "judge_scores"),
       "cotB3_no_agents_s0": (NEW / "gen", NEW / "judge_scores")}
KEYS = ["rougeL", "rouge1", "rouge2", "rougeL_multi"]
COMPS = {"Δ1 CoT-CA − CMVA-GS": ("cotca_s0", "cmva_s0"), "Δ2 CoT-CA − CoT-B3": ("cotca_s0", "cotB3_no_agents_s0"),
         "Δ3 CoT-B3 − B3": ("cotB3_no_agents_s0", "B3_no_agents_s0"), "ref: CMVA-GS − B3": ("cmva_s0", "B3_no_agents_s0")}
JUDGES = [f"judge_{f}_B_s{50 + i}" for i, f in enumerate(FOUNDATIONS)]


def boot_delta(d: np.ndarray, qid: np.ndarray, n: int = 2000) -> dict:
    uq, qi = np.unique(qid, return_inverse=True)
    qs, qn = np.bincount(qi, weights=d, minlength=len(uq)), np.bincount(qi, minlength=len(uq))
    rng = np.random.default_rng(0)
    st = [(w @ qs) / (w @ qn) for w in (np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)) for _ in range(n))]
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]}


def main() -> None:
    G = {n: pd.read_parquet(g / f"{n}_dev.parquet").sort_values("row_id").reset_index(drop=True) for n, (g, _) in SRC.items()}
    ids = G["cmva_s0"].row_id.to_numpy()
    assert all((d.row_id.to_numpy() == ids).all() for d in G.values()), "runs cover different rows"
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id").loc[ids]
    qid = mic.qid.to_numpy()
    C = mic[[f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(float); k = C.sum(1); m = k > 0
    A = {}
    for n, (_, sd) in SRC.items():
        rid = pd.read_parquet(sd / "row_ids.parquet").row_id.to_numpy()
        assert (rid == ids).all(), f"judge row order differs for {n}"
        J = np.stack([np.load(sd / f"{n}__{j}.npy") for j in JUDGES], 1)
        A[n] = (J * C).sum(1)[m] / k[m]
    info = {}
    for n, (g, _) in SRC.items():
        meta = json.loads((g / f"{n}_dev.json").read_text())
        info[n] = {**{x: float(G[n][x].mean()) for x in KEYS}, "alignment": float(A[n].mean()),
                   "reply_words_median": float(G[n].pred.fillna("").str.split().str.len().median()),
                   "empty_reply_rate": float((G[n].pred.fillna("").str.strip() == "").mean()),
                   "reply_marker_missing_rate": meta.get("reply_marker_missing_rate"),
                   "output_words_median": meta.get("raw_words_median"), "truncated_rate": meta.get("truncated_rate")}
    paired = {}
    for c, (a, b) in COMPS.items():
        paired[c] = {x: boot_delta((G[a][x] - G[b][x]).to_numpy(), qid) for x in KEYS}
        paired[c]["alignment"] = boot_delta(A[a] - A[b], qid[m])
    d1, d2 = paired["Δ1 CoT-CA − CMVA-GS"]["rougeL"], paired["Δ2 CoT-CA − CoT-B3"]["rougeL"]
    excl0 = lambda r: r["ci95"][0] > 0 or r["ci95"][1] < 0  # noqa: E731
    v1 = ("CoT helps" if d1["delta"] >= 0.010 and excl0(d1) else
          "CoT hurts" if d1["delta"] <= -0.010 and excl0(d1) else "no meaningful effect")
    v2 = "aggregation matters once CoT is added" if d2["delta"] >= 0.005 and d2["ci95"][0] > 0 else "aggregation adds nothing"
    ex = G["cotca_s0"].merge(mic[["Q"]].reset_index(), on="row_id").sample(6, random_state=0)
    res = {"rows": len(ids), "questions": int(len(np.unique(qid))), "rows_with_profile": int(m.sum()), "runs": info,
           "paired": paired, "verdict_primary": v1, "verdict_attribution": v2,
           "examples": ex[["Q", "raw", "pred", "target"]].to_dict("records")}
    o = ROOT / "results/cot_ca"; o.mkdir(parents=True, exist_ok=True)
    (o / "cot_ca.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    f = lambda r: f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"  # noqa: E731
    L = [f"# H3 — consequence-CoT aggregator (dev, seed 0; {res['rows']:,} rows, {res['questions']:,} questions)", "",
         f"**Pre-registered verdicts: primary — {v1}; attribution — {v2}.**", "",
         "| run | ROUGE-L | ROUGE-1 | ROUGE-2 | ROUGE-L multi | judge alignment | reply words | empty reply | output words |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, r in info.items():
        L.append(f"| {n} | {r['rougeL']:.4f} | {r['rouge1']:.4f} | {r['rouge2']:.4f} | {r['rougeL_multi']:.4f} | "
                 f"{r['alignment']:.4f} | {r['reply_words_median']:.0f} | {r['empty_reply_rate']:.3f} | "
                 f"{r['output_words_median'] if r['output_words_median'] is not None else '—'} |")
    L += ["", "Paired differences (95% cluster bootstrap over questions):", "",
          "| comparison | Δ ROUGE-L | Δ ROUGE-L multi | Δ ROUGE-1 | Δ judge alignment |", "|---|---|---|---|---|"]
    L += [f"| {c} | {f(p['rougeL'])} | {f(p['rougeL_multi'])} | {f(p['rouge1'])} | {f(p['alignment'])} |"
          for c, p in paired.items()]
    (o / "cot_ca.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
