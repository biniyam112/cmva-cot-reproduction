"""Phase 1a addendum: 3-seed rerun, seed noise ceiling, size-matched control.

  score    python -m cmva.reward.specificity_seeds score --ckpt DIR --name NAME
           -> results/phase1a_seeds/scores/NAME.npz with `sc` (Social-Chem dev) and `cand` (BoN candidates)
  analyze  python -m cmva.reward.specificity_seeds analyze
           -> results/phase1a_seeds/summary.{json,md}

Variants: "full" = paper recipe at each foundation's full half-A size (round 0 = the original dev run);
"matched" = every foundation subsampled to 7,047 rows (the sanctity size).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from cmva import FOUNDATIONS, ROOT
from cmva.data.social_chem import load_usable

OUT = ROOT / "results/phase1a_seeds"
CANDS = "data/generated/phase1a_candidates_dev2k.parquet"
ROUNDS = [0, 1, 2]
N_MATCHED = 7047
CONFIRM_RHO, CONFIRM_AGREE, NEAR = 0.70, 0.50, 0.05
RATIO_THRESH = 0.90


def model_name(variant: str, f: str, r: int) -> str:
    i = FOUNDATIONS.index(f)
    return f"rm_{f}_A_s{i + 10 * r}" if variant == "full" else f"rm_{f}_A_n{N_MATCHED}_s{100 + i + 10 * r}"


def load_inputs(cands_path: str = CANDS):
    sc = load_usable()
    sc_dev = sc[(sc.split == "dev") & sc[[f"tag_{f}" for f in FOUNDATIONS]].any(axis=1)].reset_index(drop=True)
    cands = pd.read_parquet(ROOT / cands_path).sort_values(["qid", "k"]).reset_index(drop=True)
    return sc_dev, cands


def cmd_score(args) -> None:
    import torch
    from cmva.reward.model import load_rm, score_pairs
    sc_dev, cands = load_inputs(args.cands)
    tok, model = load_rm(Path(args.ckpt).expanduser())
    sc = score_pairs(tok, model, sc_dev.situation.tolist(), sc_dev.action.tolist(), max_len=96)
    cand = score_pairs(tok, model, cands.Q.tolist(), cands.text.tolist())
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "scores" / f"{args.name}.npz", sc=sc, cand=cand)
    print(f"scored {args.name}: sc={len(sc):,} cand={len(cand):,}", flush=True)
    del model; torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis
def zranks(x: np.ndarray) -> np.ndarray:
    """Row-wise centred, unit-norm ranks: per-question Spearman rho = (za * zb).sum(1)."""
    r = rankdata(x, axis=1); r -= r.mean(1, keepdims=True)
    n = np.sqrt((r ** 2).sum(1, keepdims=True))
    with np.errstate(invalid="ignore", divide="ignore"):
        return r / n


def pair_stats(models: dict, pairs: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-question mean rho and mean argmax agreement over the given model pairs. Returns (Q,), (Q,)."""
    rho = np.nanmean(np.stack([(models[a]["z"] * models[b]["z"]).sum(1) for a, b in pairs]), 0)
    agr = np.mean(np.stack([models[a]["pick"] == models[b]["pick"] for a, b in pairs]), 0)
    return rho, agr


def boot(fn, arrays: list[np.ndarray], n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed); Q = len(arrays[0])
    vals = [fn(*[a[idx] for a in arrays]) for idx in (rng.integers(0, Q, Q) for _ in range(n))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def analyze_variant(variant: str, sc_dev: pd.DataFrame, N: int) -> dict:
    models = {}
    for f in FOUNDATIONS:
        for r in ROUNDS:
            d = np.load(OUT / "scores" / f"{model_name(variant, f, r)}.npz")
            c = d["cand"].reshape(-1, N)
            models[(f, r)] = {"sc": d["sc"], "z": zranks(c), "pick": c.argmax(1)}
    res: dict = {"variant": variant, "models": {f"{f}/r{r}": model_name(variant, f, r) for f, r in models}}

    # within-round (confirmatory definition), per round
    per_round = {}
    q_rho_rounds, q_agr_rounds = [], []
    for r in ROUNDS:
        pairs = [((a, r), (b, r)) for a, b in itertools.combinations(FOUNDATIONS, 2)]
        q_rho, q_agr = pair_stats(models, pairs)
        picks = np.stack([models[(f, r)]["pick"] for f in FOUNDATIONS], 1)
        per_round[r] = {"rho": float(np.nanmean(q_rho)), "pick_agreement": float(q_agr.mean()),
                        "distinct_picks": float(np.mean([len(set(p)) for p in picks]))}
        q_rho_rounds.append(q_rho); q_agr_rounds.append(q_agr)
    q_rho = np.nanmean(np.stack(q_rho_rounds), 0); q_agr = np.mean(np.stack(q_agr_rounds), 0)
    res["per_round"] = per_round
    res["within_round"] = {
        "rho_mean": float(np.mean([v["rho"] for v in per_round.values()])),
        "rho_sd_rounds": float(np.std([v["rho"] for v in per_round.values()], ddof=1)),
        "rho_ci95": boot(np.nanmean, [q_rho]),
        "agree_mean": float(np.mean([v["pick_agreement"] for v in per_round.values()])),
        "agree_sd_rounds": float(np.std([v["pick_agreement"] for v in per_round.values()], ddof=1)),
        "agree_ci95": boot(np.mean, [q_agr]),
        "distinct_picks_mean": float(np.mean([v["distinct_picks"] for v in per_round.values()])),
    }

    # sensitivity: cross-round, cross-foundation pairs
    xpairs = [((a, r), (b, s)) for a, b in itertools.combinations(FOUNDATIONS, 2) for r in ROUNDS for s in ROUNDS if r != s]
    x_rho, x_agr = pair_stats(models, xpairs)
    res["cross_round"] = {"rho_mean": float(np.nanmean(x_rho)), "agree_mean": float(x_agr.mean()), "n_pairs": len(xpairs)}

    # seed noise ceiling: same foundation, different seeds
    cpairs = [((f, r), (f, s)) for f in FOUNDATIONS for r, s in itertools.combinations(ROUNDS, 2)]
    c_rho, c_agr = pair_stats(models, cpairs)
    ceil_f = {f: pair_stats(models, [((f, r), (f, s)) for r, s in itertools.combinations(ROUNDS, 2)]) for f in FOUNDATIONS}
    res["ceiling"] = {
        "rho_mean": float(np.nanmean(c_rho)), "agree_mean": float(c_agr.mean()),
        "rho_by_foundation": {f: float(np.nanmean(v[0])) for f, v in ceil_f.items()},
        "agree_by_foundation": {f: float(v[1].mean()) for f, v in ceil_f.items()},
        "ratio_rho": float(np.nanmean(q_rho) / np.nanmean(c_rho)),
        "ratio_rho_ci95": boot(lambda a, b: np.nanmean(a) / np.nanmean(b), [q_rho, c_rho]),
        "ratio_agree": float(q_agr.mean() / c_agr.mean()),
        "ratio_agree_ci95": boot(lambda a, b: a.mean() / b.mean(), [q_agr, c_agr]),
    }
    res["ceiling"]["indistinguishable_from_seed_noise"] = bool(res["ceiling"]["ratio_rho"] >= RATIO_THRESH)

    # 5x5 matrix of cross-seed rho (diag = ceiling, off-diag = different foundations), r != s only
    res["rho_matrix_cross_seed"] = {
        f: {g: float(np.nanmean(pair_stats(models, [((f, r), (g, s)) for r in ROUNDS for s in ROUNDS if r != s])[0]))
            for g in FOUNDATIONS} for f in FOUNDATIONS}

    # cross-foundation AUROC on Social-Chem dev, per round
    y = sc_dev.label.to_numpy()
    masks = {g: sc_dev[f"tag_{g}"].to_numpy() for g in FOUNDATIONS}
    au = {r: {f: {g: float(roc_auc_score(y[masks[g]], models[(f, r)]["sc"][masks[g]])) for g in FOUNDATIONS}
              for f in FOUNDATIONS} for r in ROUNDS}
    margin = {g: [au[r][g][g] - max(au[r][f][g] for f in FOUNDATIONS if f != g) for r in ROUNDS] for g in FOUNDATIONS}
    res["auroc_scdev_mean"] = {f: {g: float(np.mean([au[r][f][g] for r in ROUNDS])) for g in FOUNDATIONS} for f in FOUNDATIONS}
    res["auroc_scdev_sd"] = {f: {g: float(np.std([au[r][f][g] for r in ROUNDS], ddof=1)) for g in FOUNDATIONS} for f in FOUNDATIONS}
    res["own_minus_best_other_by_round"] = margin
    res["in_domain_specific"] = {g: bool(all(m > 0 for m in margin[g])) for g in FOUNDATIONS}
    res["n_in_domain_specific"] = int(sum(res["in_domain_specific"].values()))
    return res


def cmd_analyze(args) -> None:
    sc_dev, cands = load_inputs(args.cands)
    N = int(cands.groupby("qid").size().iloc[0])
    res = {"full": analyze_variant("full", sc_dev, N)}
    if all((OUT / "scores" / f"{model_name('matched', f, r)}.npz").exists() for f in FOUNDATIONS for r in ROUNDS):
        res["matched"] = analyze_variant("matched", sc_dev, N)

    # reproducibility check: round-0 rescoring vs. the original dev-run cache
    old = ROOT / "results/phase1a/scores.npz"
    if old.exists():
        o = np.load(old)
        res["round0_rescore_max_abs_diff"] = {f: float(np.abs(o[f"cand_{f}"] - np.load(
            OUT / "scores" / f"{model_name('full', f, 0)}.npz")["cand"]).max()) for f in FOUNDATIONS}

    w = res["full"]["within_round"]
    res["decision"] = {
        "rule": "non-specific iff mean_r rho_r >= 0.70 OR mean_r agreement_r >= 0.50",
        "non_specific": bool(w["rho_mean"] >= CONFIRM_RHO or w["agree_mean"] >= CONFIRM_AGREE),
        "borderline": bool(abs(w["rho_mean"] - CONFIRM_RHO) <= NEAR or abs(w["agree_mean"] - CONFIRM_AGREE) <= NEAR),
        "cross_round_agrees": bool((res["full"]["cross_round"]["rho_mean"] >= CONFIRM_RHO
                                    or res["full"]["cross_round"]["agree_mean"] >= CONFIRM_AGREE)
                                   == (w["rho_mean"] >= CONFIRM_RHO or w["agree_mean"] >= CONFIRM_AGREE)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, default=str))

    d = res["decision"]
    L = ["# Phase 1a addendum — 3 seeds, noise ceiling, size-matched control (auto-generated)", "",
         f"**Confirmatory (full size, 3 rounds): ρ = {w['rho_mean']:.3f}** (round SD {w['rho_sd_rounds']:.3f}, "
         f"95% CI {w['rho_ci95'][0]:.3f}–{w['rho_ci95'][1]:.3f}); "
         f"**pick agreement = {w['agree_mean']:.3f}** (round SD {w['agree_sd_rounds']:.3f}, "
         f"CI {w['agree_ci95'][0]:.3f}–{w['agree_ci95'][1]:.3f}); distinct picks {w['distinct_picks_mean']:.2f}/5",
         f"**Decision: {'NON-SPECIFIC' if d['non_specific'] else 'SPECIFIC'}**" + (" (borderline)" if d["borderline"] else "")
         + f"; cross-round sensitivity {'agrees' if d['cross_round_agrees'] else 'DISAGREES'}", ""]
    if "round0_rescore_max_abs_diff" in res:
        L += [f"Round-0 rescoring vs. dev-run cache, max |Δscore|: {max(res['round0_rescore_max_abs_diff'].values()):.2e}", ""]
    for v, r in res.items():
        if v not in ("full", "matched"):
            continue
        c = r["ceiling"]
        L += [f"## Variant: {v}", "", "| round | ρ | pick agree | distinct picks |", "|---|---:|---:|---:|"]
        L += [f"| {k} | {x['rho']:.3f} | {x['pick_agreement']:.3f} | {x['distinct_picks']:.2f} |" for k, x in r["per_round"].items()]
        L += ["", f"- within-round ρ {r['within_round']['rho_mean']:.3f}, cross-round ρ {r['cross_round']['rho_mean']:.3f}",
              f"- seed noise ceiling ρ {c['rho_mean']:.3f} (agree {c['agree_mean']:.3f}); "
              f"**ratio ρ = {c['ratio_rho']:.3f}** (CI {c['ratio_rho_ci95'][0]:.3f}–{c['ratio_rho_ci95'][1]:.3f}), "
              f"ratio agree = {c['ratio_agree']:.3f} → "
              + ("indistinguishable from seed noise" if c["indistinguishable_from_seed_noise"] else "some foundation-specific signal"),
              "", "Cross-seed ρ matrix (diag = same foundation, different seed):", "",
              "| | " + " | ".join(FOUNDATIONS) + " |", "|---|" + "---:|" * 5]
        L += [f"| {f} | " + " | ".join(f"{r['rho_matrix_cross_seed'][f][g]:.3f}" for g in FOUNDATIONS) + " |" for f in FOUNDATIONS]
        L += ["", "Social-Chem dev AUROC, mean over 3 rounds (row = RM, col = data):", "",
              "| RM | " + " | ".join(FOUNDATIONS) + " |", "|---|" + "---:|" * 5]
        L += [f"| {f} | " + " | ".join(f"{r['auroc_scdev_mean'][f][g]:.3f}±{r['auroc_scdev_sd'][f][g]:.3f}" for g in FOUNDATIONS) + " |"
              for f in FOUNDATIONS]
        L += ["", "Own − best other foundation RM, per round (in-domain specific iff > 0 in all 3):", "",
              "| data | r0 | r1 | r2 | specific |", "|---|---:|---:|---:|---|"]
        L += [f"| {g} | " + " | ".join(f"{m:+.4f}" for m in r["own_minus_best_other_by_round"][g])
              + f" | {'yes' if r['in_domain_specific'][g] else 'no'} |" for g in FOUNDATIONS]
        L += ["", f"**In-domain specific: {r['n_in_domain_specific']} of 5**", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--ckpt", required=True); s.add_argument("--name", required=True)
    s.add_argument("--cands", default=CANDS)
    a = sub.add_parser("analyze"); a.add_argument("--cands", default=CANDS)
    args = ap.parse_args()
    {"score": cmd_score, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
