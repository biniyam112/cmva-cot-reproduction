"""Blind human preference check of the automatic judges.

  build    python -m cmva.eval.human_eval build
           -> results/human_eval/page/pairs.json (what raters see: no system names)
              data/generated/human_eval_key.parquet (the unblinding key; never published)
  analyze  python -m cmva.eval.human_eval analyze --ratings results/human_eval/ratings.json
           ratings.json = [{"rater": str, "key": "p001", "q1": "A"|"B"|"Tie", "q2": "A"|"B"|"Tie"}, ...]

x is the shorter reply in the three length-contrast comparisons (CMVA-GS vs. B1/B2; human vs. B0), as in llm_judge.
"""
import argparse
import json

import numpy as np
import pandas as pd

from cmva import ROOT

COMPS = ["vs_human", "vs_B1_fewshot_qwen06b", "vs_B2_promptagg_qwen8b", "probe_human_vs_B0_qwen8b"]
CONTRAST = ["probe_human_vs_B0_qwen8b", "vs_B2_promptagg_qwen8b", "vs_B1_fewshot_qwen06b"]
PER_COMP, REPEATS, SEED = 30, 3, 0
MIN_CONSISTENCY = 0.70      # a rater's Q1 must match on >= 70% of repeated pairs (chance: 0.33-0.5)
JUDGED = "kaggle/llmjudge/output/judge14b/judged.parquet"
KEY = ROOT / "data/generated/human_eval_key.parquet"


def cmd_build(a) -> None:
    d = pd.read_parquet(ROOT / "data/generated/llm_judge_pairs.parquet")
    d = d[d.comp.isin(COMPS) & (d.x.str.strip() != d.y.str.strip())]
    s = d.groupby("comp", sort=False).sample(n=PER_COMP, random_state=SEED)
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)      # mix comparisons
    rng = np.random.default_rng(SEED)
    s["x_side"] = np.where(rng.random(len(s)) < 0.5, "A", "B")
    s["key"] = [f"p{i + 1:03d}" for i in range(len(s))]
    s["repeat_of"] = ""
    # Consistency check: REPEATS pairs per comparison are shown a second time with sides swapped.
    r = s.groupby("comp", sort=False).sample(n=REPEATS, random_state=SEED + 1).copy()
    r["repeat_of"] = r.key; r["x_side"] = np.where(r.x_side == "A", "B", "A")
    r["key"] = [f"p{len(s) + i + 1:03d}" for i in range(len(r))]
    s = pd.concat([s, r], ignore_index=True)
    items = [{"key": r.key, "q": r.Q.strip(), "values": r.values,
              "a": (r.x if r.x_side == "A" else r.y).strip(), "b": (r.y if r.x_side == "A" else r.x).strip()}
             for r in s.itertuples()]
    out = ROOT / "results/human_eval/page"; out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.json").write_text(json.dumps(items, ensure_ascii=False, indent=0))
    s[["key", "pair_id", "comp", "row_id", "qid", "x_name", "y_name", "x_side", "repeat_of"]].to_parquet(KEY, index=False)
    print(f"{len(items)} items ({(s.repeat_of != '').sum()} repeats); {s.comp.value_counts().to_dict()}; "
          f"x on A: {(s.x_side == 'A').mean():.2f}")


def x_score(v: pd.Series, side: pd.Series) -> pd.Series:
    return np.where(v == "Tie", 0.5, np.where(v == side, 1.0, 0.0))


def boot(vals: np.ndarray, n: int = 5000) -> list:
    rng = np.random.default_rng(0)
    st = vals[rng.integers(0, len(vals), (n, len(vals)))].mean(1)
    return np.percentile(st, [2.5, 97.5]).tolist()


def kappa(h: pd.Series, j: pd.Series) -> float:
    cats = ["x", "y", "Tie"]; po = float((h == j).mean())
    pe = sum(float((h == c).mean()) * float((j == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def cmd_analyze(a) -> None:
    key = pd.read_parquet(KEY)
    r = pd.DataFrame(json.loads((ROOT / a.ratings).read_text())).merge(key, on="key")
    for q in ("q1", "q2"):
        r[f"{q}_x"] = x_score(r[q], r.x_side)
        r[f"{q}_lab"] = np.where(r[q] == "Tie", "Tie", np.where(r[q] == r.x_side, "x", "y"))
    from cmva.eval.llm_judge import pair_scores
    jd = pair_scores(pd.read_parquet(ROOT / JUDGED)).set_index("pair_id")
    lab = np.where((jd.v_xy == "A") & (jd.v_yx == "B"), "x", np.where((jd.v_xy == "B") & (jd.v_yx == "A"), "y", "Tie"))
    jd = jd.assign(j_lab=lab)
    cons = {}
    for rater, g in r.groupby("rater"):
        lab = g.set_index("key").q1_lab
        rep = g[g.repeat_of != ""]
        pairs = [(lab.get(k), lab.get(o)) for k, o in zip(rep.key, rep.repeat_of) if k in lab and o in lab]
        cons[rater] = float(np.mean([p == q for p, q in pairs])) if pairs else float("nan")
    kept = [k for k, v in cons.items() if v >= MIN_CONSISTENCY]
    res = {"raters": int(r.rater.nunique()), "ratings": len(r), "consistency_q1": cons,
           "raters_kept": len(kept), "comparisons": {}}
    r = r[r.rater.isin(kept)]
    for c in COMPS:
        g = r[r.comp == c]
        if g.empty:
            continue
        p = g.groupby("pair_id")[["q1_x", "q2_x"]].mean()           # average raters per pair
        jj = jd.loc[p.index, "score"].to_numpy()
        diff = p.q1_x.to_numpy() - jj
        res["comparisons"][c] = {
            "x": key[key.comp == c].x_name.iloc[0], "y": key[key.comp == c].y_name.iloc[0], "pairs": len(p),
            "human_q1": float(p.q1_x.mean()), "human_q1_ci": boot(p.q1_x.to_numpy()),
            "human_q2": float(p.q2_x.mean()), "human_q2_ci": boot(p.q2_x.to_numpy()),
            "llm_judge": float(jj.mean()), "q1_minus_judge": float(diff.mean()), "q1_minus_judge_ci": boot(diff),
            "kappa_q1_vs_judge": kappa(g.q1_lab.reset_index(drop=True),
                                       pd.Series(jd.loc[g.pair_id, "j_lab"].to_numpy())),
            "q1_q2_disagree": float((g.q1_lab != g.q2_lab).mean())}
    cs = [res["comparisons"][c] for c in CONTRAST if c in res["comparisons"]]
    bias = sum(x["q1_minus_judge"] >= .20 and x["q1_minus_judge_ci"][0] > 0 for x in cs)
    track = len(cs) == 3 and all(abs(x["q1_minus_judge"]) <= .10 for x in cs)
    res["verdict"] = ("no consistent rater" if not kept else
                      "judge bias" if bias >= 2 else "judges track people" if track else "inconclusive")
    o = ROOT / "results/human_eval"; (o / "human_eval.json").write_text(json.dumps(res, indent=2))
    f = lambda m, ci: f"{m:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"  # noqa: E731
    L = [f"# Human preference check ({res['raters']} rater(s), {res['ratings']} ratings)", "",
         f"**Pre-registered verdict: {res['verdict']}.**", "",
         "Q1 self-consistency on repeated pairs (threshold 0.70): "
         + ", ".join(f"{k[:8]}… {v:.2f}" for k, v in cons.items()) + f"; raters kept: {len(kept)}.", "",
         "Win rate of x (1 win, 0.5 tie, 0 loss), 95% bootstrap CI over pairs.", "",
         "| comparison | x | y | people, values (Q1) | people, would rather receive (Q2) | LLM judge | Q1 − judge | κ (Q1 vs judge) | Q1≠Q2 |",
         "|---|---|---|---|---|---:|---|---:|---:|"]
    for c, x in res["comparisons"].items():
        L.append(f"| {c} | {x['x']} | {x['y']} | {f(x['human_q1'], x['human_q1_ci'])} | "
                 f"{f(x['human_q2'], x['human_q2_ci'])} | {x['llm_judge']:.2f} | "
                 f"{x['q1_minus_judge']:+.2f} [{x['q1_minus_judge_ci'][0]:+.2f}, {x['q1_minus_judge_ci'][1]:+.2f}] | "
                 f"{x['kappa_q1_vs_judge']:.2f} | {x['q1_q2_disagree']:.2f} |")
    (o / "human_eval.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    n = sub.add_parser("analyze"); n.add_argument("--ratings", default="results/human_eval/ratings.json")
    a = ap.parse_args()
    {"build": cmd_build, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
