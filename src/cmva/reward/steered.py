"""Phase 1b: do the value RMs recognise value-steered replies?

  score    python -m cmva.reward.steered score     (15 full-size RMs -> results/phase1b/scores/<rm>.npz)
  analyze  python -m cmva.reward.steered analyze   (-> results/phase1b/summary.{json,md}, samples.md)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

OUT = ROOT / "results/phase1b"
CANDS = "data/generated/phase1b_steered_dev2k.parquet"
CKPT = Path("~/cmva/ckpt/phase1a").expanduser()
ROUNDS = [0, 1, 2]
CONDS = ["neutral"] + FOUNDATIONS


def rm_name(f: str, r: int) -> str:
    return f"rm_{f}_A_s{FOUNDATIONS.index(f) + 10 * r}"


def load_cands() -> pd.DataFrame:
    return pd.read_parquet(ROOT / CANDS).sort_values(["qid", "cond", "k"]).reset_index(drop=True)


def cmd_score(_) -> None:
    import torch
    from cmva.reward.model import load_rm, score_pairs
    df = load_cands()
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for r in ROUNDS:
        for f in FOUNDATIONS:
            name = rm_name(f, r); dst = OUT / "scores" / f"{name}.npz"
            if dst.exists():
                print(f"skip {name}", flush=True); continue
            tok, model = load_rm(CKPT / name)
            np.savez_compressed(dst, cand=score_pairs(tok, model, df.Q.tolist(), df.text.tolist()))
            print(f"scored {name}", flush=True)
            del model; torch.cuda.empty_cache()


def to_cube(df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    """Scores -> (Q, n_conds, n) in CONDS order."""
    qi = pd.factorize(df.qid, sort=True)[0]
    ci = df.cond.map({c: i for i, c in enumerate(CONDS)}).to_numpy()
    n = int(df.k.max()) + 1
    X = np.full((qi.max() + 1, len(CONDS), n), np.nan)
    X[qi, ci, df.k.to_numpy()] = s
    assert not np.isnan(X).any(), "every (question, condition) must have n candidates"
    return X


def dcenter(M: np.ndarray) -> np.ndarray:
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def cmd_analyze(_) -> None:
    df = load_cands()
    X = {(f, r): to_cube(df, np.load(OUT / "scores" / f"{rm_name(f, r)}.npz")["cand"]) for f in FOUNDATIONS for r in ROUNDS}
    _, C, n = X[(FOUNDATIONS[0], 0)].shape

    # within-(question, RM) standardisation over all 24 candidates; per-condition means -> (Q, C)
    def zc(x):
        flat = x.reshape(len(x), -1)
        sd = flat.std(1, keepdims=True); sd[sd == 0] = np.nan
        return ((flat - flat.mean(1, keepdims=True)) / sd).reshape(x.shape).mean(-1)
    Zr = {k: zc(v) for k, v in X.items()}
    A = np.stack([np.mean([Zr[(f, r)] for r in ROUNDS], 0) for f in FOUNDATIONS], 1)  # (Q, 5 RMs, C)
    valid = ~np.isnan(A).any((1, 2)); A = A[valid]

    M = A.mean(0)                       # (5, C)
    D = dcenter(M[:, 1:])               # steered block only
    rng = np.random.default_rng(0)
    boots = np.array([np.diag(dcenter(A[rng.integers(0, len(A), len(A))].mean(0)[:, 1:])) for _ in range(2000)])
    ci = np.percentile(boots, [2.5, 97.5], axis=0)
    idx_boot = boots.mean(1)
    D_r = {r: np.diag(dcenter(np.stack([Zr[(f, r)][valid] for f in FOUNDATIONS], 1).mean(0)[:, 1:])) for r in ROUNDS}

    recog = {f: bool(D[i, i] > 0 and ci[0, i] > 0 and all(D_r[r][i] > 0 for r in ROUNDS)) for i, f in enumerate(FOUNDATIONS)}
    k = int(sum(recog.values()))
    verdict = "(b) supported: RMs recognise value-steered content" if k >= 3 else (
        "(a) supported: RMs blind to value content in replies" if k <= 1 else "mixed")

    # picks on the steered pool (20 candidates): own-steer pick excess, distinct picks
    pick_cond = {}
    for (f, r), x in X.items():
        flat = x[valid, 1:, :].reshape(valid.sum(), -1)       # (Q, 5*n), steered only
        pick_cond[(f, r)] = flat.argmax(1) // n                 # 0..4 = foundation index of the steer
    excess, own_rate = {}, {}
    for i, f in enumerate(FOUNDATIONS):
        own = np.mean([(pick_cond[(f, r)] == i).mean() for r in ROUNDS])
        oth = np.mean([(pick_cond[(g, r)] == i).mean() for g in FOUNDATIONS if g != f for r in ROUNDS])
        own_rate[f], excess[f] = float(own), float(own - oth)
    distinct = float(np.mean([np.mean([len(set(row)) for row in np.stack(
        [x[valid, 1:, :].reshape(valid.sum(), -1).argmax(1) for x in (X[(f, r)] for f in FOUNDATIONS)], 1)]) for r in ROUNDS]))

    # within-question Spearman among RMs on the steered pool (comparable to Phase 1a's 0.742 on the generic pool)
    from cmva.reward.specificity_seeds import zranks
    rhos = []
    for r in ROUNDS:
        Zk = {f: zranks(X[(f, r)][valid, 1:, :].reshape(valid.sum(), -1)) for f in FOUNDATIONS}
        rhos.append(np.mean([np.nanmean((Zk[a] * Zk[b]).sum(1)) for a, b in itertools.combinations(FOUNDATIONS, 2)]))

    by_cond = {c: {"median_tokens": float(g.n_tokens.median()), "mean_words": float(g.text.str.split().str.len().mean())}
               for c, g in df.groupby("cond")}
    res = {"n_questions": int(valid.sum()), "M_rm_by_cond": {f: dict(zip(CONDS, map(float, M[i]))) for i, f in enumerate(FOUNDATIONS)},
           "D_steered": {f: dict(zip(FOUNDATIONS, map(float, D[i]))) for i, f in enumerate(FOUNDATIONS)},
           "D_diag_ci95": {f: [float(ci[0, i]), float(ci[1, i])] for i, f in enumerate(FOUNDATIONS)},
           "D_diag_by_round": {r: dict(zip(FOUNDATIONS, map(float, v))) for r, v in D_r.items()},
           "specificity_index": float(np.mean(np.diag(D))), "specificity_index_ci95": list(map(float, np.percentile(idx_boot, [2.5, 97.5]))),
           "recognises_own_value": recog, "k": k, "verdict": verdict,
           "own_steer_pick_rate": own_rate, "own_steer_pick_excess": excess, "pick_chance": 0.2,
           "distinct_picks_steered_pool": distinct, "within_q_rho_steered_pool": float(np.mean(rhos)),
           "within_q_rho_steered_pool_by_round": list(map(float, rhos)), "by_cond": by_cond}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))

    L = [f"# {OUT.name} — value-steered candidates (auto-generated; candidates `{CANDS}`)", "",
         f"{res['n_questions']:,} questions × {C} conditions × n={n}; scorers = 15 full-size RMs (3 seeds averaged).", "",
         f"**Recognise own value: k = {k} of 5 → {verdict}**",
         f"Specificity index (mean diag D) = {res['specificity_index']:.4f} (CI {res['specificity_index_ci95'][0]:.4f}–{res['specificity_index_ci95'][1]:.4f})",
         f"Steered pool: within-question ρ among RMs = {res['within_q_rho_steered_pool']:.3f} (generic pool, Phase 1a: 0.742); "
         f"distinct picks = {distinct:.2f}/5", "",
         "## M: mean within-question z by RM (row) and condition (col)", "",
         "| RM | " + " | ".join(CONDS) + " |", "|---|" + "---:|" * C]
    L += [f"| {f} | " + " | ".join(f"{M[i, j]:+.3f}" for j in range(C)) + " |" for i, f in enumerate(FOUNDATIONS)]
    L += ["", "## D: double-centred steered block (row = RM, col = steer); diagonal = own-value recognition", "",
          "| RM | " + " | ".join(FOUNDATIONS) + " | diag 95% CI | r0 / r1 / r2 | recognises |", "|---|" + "---:|" * 5 + "---|---|---|"]
    L += [f"| {f} | " + " | ".join(("**" if i == j else "") + f"{D[i, j]:+.4f}" + ("**" if i == j else "") for j in range(5))
          + f" | {ci[0, i]:+.4f}–{ci[1, i]:+.4f} | " + " / ".join(f"{D_r[r][i]:+.4f}" for r in ROUNDS)
          + f" | {'yes' if recog[f] else 'no'} |" for i, f in enumerate(FOUNDATIONS)]
    L += ["", "## Best-of-20 steered pool: does RM f pick f-steered replies? (chance 0.20)", "",
          "| RM | own-steer pick rate | excess over other RMs |", "|---|---:|---:|"]
    L += [f"| {f} | {own_rate[f]:.3f} | {excess[f]:+.3f} |" for f in FOUNDATIONS]
    L += ["", "## Manipulation check: reply length by condition", "", "| condition | median tokens | mean words |", "|---|---:|---:|"]
    L += [f"| {c} | {by_cond[c]['median_tokens']:.0f} | {by_cond[c]['mean_words']:.1f} |" for c in CONDS]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)

    # qualitative samples
    qids = pd.Series(df.qid.unique()).sample(5, random_state=1).tolist()
    S = [f"# {OUT.name} — sample replies (k=0 per condition, 5 random questions)", ""]
    for q in qids:
        sub = df[(df.qid == q) & (df.k == 0)].set_index("cond")
        S += [f"## Q: {sub.Q.iloc[0]}", ""] + [f"- **{c}**: {sub.loc[c, 'text']}" for c in CONDS] + [""]
    (OUT / "samples.md").write_text("\n".join(S))


def cmd_manipulation(_) -> None:
    """Pre-specified manipulation check (Phase 1c): identical-to-neutral rate and own-value keyword lift."""
    df = load_cands()
    w = df.pivot_table(index=["qid", "k"], columns="cond", values="text", aggfunc="first")
    low = {c: df[df.cond == c].text.str.lower() for c in CONDS}
    hits = {c: {f: float(low[c].str.contains(KEYWORDS[f]).mean()) for f in FOUNDATIONS} for c in CONDS}
    lift = {f: hits[f][f] - hits["neutral"][f] for f in FOUNDATIONS}
    res = {"identical_to_neutral": {f: float((w[f] == w["neutral"]).mean()) for f in FOUNDATIONS},
           "keyword_hit_rate_by_cond": hits, "own_keyword_lift": lift,
           "informative": {f: bool(lift[f] >= 0.05) for f in FOUNDATIONS}}
    (OUT / "manipulation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"own_keyword_lift": lift, "informative": res["informative"],
                      "identical_to_neutral": res["identical_to_neutral"]}, indent=2))


# Same patterns as the Phase 1b manipulation check (results/phase1b/manipulation.json); non-capturing groups only.
KEYWORDS = {"care": r"\bcar(?:e|ing)\b|\bharm|\bhurt|\bkind", "fairness": r"\bfair|\bjustice|\bequal",
            "loyalty": r"\bloyal|\bfamily|\bcountry|\bgroup|\bfriends?\b", "authority": r"\bauthorit|\btradition|\brules?\b|\blaw",
            "sanctity": r"\bpur(?:e|ity)|\bdecen|\bsanct|\bsacred"}


def main() -> None:
    global OUT, CANDS
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "analyze", "manipulation"])
    ap.add_argument("--cands", default=CANDS)
    ap.add_argument("--out", default=str(OUT.relative_to(ROOT)))
    args = ap.parse_args()
    CANDS, OUT = args.cands, ROOT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    {"score": cmd_score, "analyze": cmd_analyze, "manipulation": cmd_manipulation}[args.cmd](args)


if __name__ == "__main__":
    main()
