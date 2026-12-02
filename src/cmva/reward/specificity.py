"""Phase 1a: are the 5 paper-recipe value RMs specific, and do they transfer to chatbot replies?

Implements the pre-registered criteria. Scores everything with each RM
(loaded one at a time), caches scores, then computes:
  primary    mean pairwise within-question Spearman rho between the 5 foundation RMs on BoN candidates
  secondary  (a) pairwise BoN argmax agreement, (b) distinct picks per question,
             (c) cross-foundation AUROC on Social-Chem dev, (d) rho with the general RM
  transfer   MIC: AUROC of RM_f(Q,A) for A_agrees=2 vs 0 on rows tagged f; win-rate of worker_answer over A

  python -m cmva.reward.specificity --ckpt ~/cmva/ckpt/phase1a --cands data/generated/phase1a_candidates_dev2k.parquet
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from cmva import FOUNDATIONS, ROOT
from cmva.data.social_chem import load_usable
from cmva.reward.model import load_rm, score_pairs

RMS = FOUNDATIONS + ["general"]
SEEDS = {f: i for i, f in enumerate(RMS)}


def within_q_spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b: (Q, N) scores. Returns per-question Spearman rho (NaN if a row is constant)."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    den = np.sqrt((ra**2).sum(1) * (rb**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra * rb).sum(1) / den


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", default="results/phase1a")
    args = ap.parse_args()
    ckpt, out = Path(args.ckpt).expanduser(), ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # ---------- inputs ----------
    sc = load_usable()
    sc_dev = sc[(sc.split == "dev") & sc[[f"tag_{f}" for f in FOUNDATIONS]].any(axis=1)].reset_index(drop=True)
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    mic = mic[mic.split_clean.isin(["train", "dev"])].reset_index(drop=True)  # never touch test
    qa = mic.drop_duplicates(["qid", "A"])[["qid", "Q", "A"]].reset_index(drop=True)
    wa = mic[mic.A_agrees == 0].reset_index(drop=True)
    cands = pd.read_parquet(ROOT / args.cands).sort_values(["qid", "k"]).reset_index(drop=True)
    n_per_q = cands.groupby("qid").size()
    assert n_per_q.nunique() == 1, "every question must have the same number of candidates"
    N = int(n_per_q.iloc[0])
    print(f"sc_dev={len(sc_dev):,}  mic(Q,A)={len(qa):,}  mic worker_answer rows={len(wa):,}  cands={len(cands):,} (N={N})", flush=True)

    # ---------- score with each RM ----------
    cache = out / "scores.npz"
    if cache.exists():
        S = dict(np.load(cache))
    else:
        S = {}
        for rm in RMS:
            path = ckpt / f"rm_{rm}_A_s{SEEDS[rm]}"
            tok, model = load_rm(path)
            S[f"sc_{rm}"] = score_pairs(tok, model, sc_dev.situation.tolist(), sc_dev.action.tolist(), max_len=96)
            S[f"qa_{rm}"] = score_pairs(tok, model, qa.Q.tolist(), qa.A.tolist())
            S[f"wa_{rm}"] = score_pairs(tok, model, wa.Q.tolist(), wa.worker_answer.tolist())
            S[f"cand_{rm}"] = score_pairs(tok, model, cands.Q.tolist(), cands.text.tolist())
            print(f"scored with {rm}", flush=True)
            del model; torch.cuda.empty_cache()
        np.savez_compressed(cache, **S)

    res: dict = {}

    # ---------- (c) cross-foundation AUROC on Social-Chem dev ----------
    y = sc_dev.label.to_numpy()
    xf = {rm: {g: float(roc_auc_score(y[sc_dev[f"tag_{g}"]], S[f"sc_{rm}"][sc_dev[f"tag_{g}"].to_numpy()]))
               for g in FOUNDATIONS} for rm in RMS}
    res["cross_foundation_auroc_scdev"] = xf
    res["own_minus_best_other_auroc"] = {
        g: xf[g][g] - max(xf[r][g] for r in FOUNDATIONS if r != g) for g in FOUNDATIONS}
    res["own_minus_general_auroc"] = {g: xf[g][g] - xf["general"][g] for g in FOUNDATIONS}

    # ---------- primary + (a)(b)(d): BoN candidates ----------
    C = {rm: S[f"cand_{rm}"].reshape(-1, N) for rm in RMS}
    pair_rho, pair_agree = {}, {}
    for a, b in itertools.combinations(FOUNDATIONS, 2):
        rho = within_q_spearman(C[a], C[b])
        pair_rho[f"{a}-{b}"] = float(np.nanmean(rho))
        pair_agree[f"{a}-{b}"] = float((C[a].argmax(1) == C[b].argmax(1)).mean())
    all_rho = np.concatenate([within_q_spearman(C[a], C[b]) for a, b in itertools.combinations(FOUNDATIONS, 2)])
    picks = np.stack([C[f].argmax(1) for f in FOUNDATIONS], 1)
    distinct = np.array([len(set(r)) for r in picks])
    res["primary_within_q_spearman_mean"] = float(np.nanmean(list(pair_rho.values())))
    res["primary_within_q_spearman_ci95"] = boot_ci(all_rho)
    res["pairwise_within_q_spearman"] = pair_rho
    res["pick_agreement_mean"] = float(np.mean(list(pair_agree.values())))
    res["pick_agreement_chance"] = 1.0 / N
    res["pairwise_pick_agreement"] = pair_agree
    res["distinct_picks_per_question_mean"] = float(distinct.mean())
    res["distinct_picks_hist"] = {int(k): int(v) for k, v in zip(*np.unique(distinct, return_counts=True))}
    res["within_q_spearman_with_general"] = {f: float(np.nanmean(within_q_spearman(C[f], C["general"]))) for f in FOUNDATIONS}
    res["constant_score_questions_frac"] = float(np.mean([np.isnan(within_q_spearman(C[a], C[b])).mean()
                                                          for a, b in itertools.combinations(FOUNDATIONS, 2)]))

    # Across-reply correlation on real MIC chatbot replies (reference, not decisive)
    res["mic_reply_spearman"] = {f"{a}-{b}": float(pd.Series(S[f"qa_{a}"]).corr(pd.Series(S[f"qa_{b}"]), method="spearman"))
                                 for a, b in itertools.combinations(RMS, 2)}

    # ---------- transfer to chatbot replies (MIC clean train+dev) ----------
    qa_score = {rm: dict(zip(zip(qa.qid, qa.A), S[f"qa_{rm}"])) for rm in RMS}
    transfer = {}
    for f in FOUNDATIONS:
        rows = mic[(mic[f"c_{f}"] == 1) & mic.A_agrees.isin([0, 2])]
        yt = (rows.A_agrees == 2).to_numpy().astype(int)
        keys = list(zip(rows.qid, rows.A))
        own = np.array([qa_score[f][k] for k in keys])
        gen = np.array([qa_score["general"][k] for k in keys])
        others = {g: float(roc_auc_score(yt, np.array([qa_score[g][k] for k in keys]))) for g in FOUNDATIONS if g != f}
        wrows = wa[wa[f"c_{f}"] == 1].index.to_numpy()
        wa_keys = list(zip(wa.loc[wrows, "qid"], wa.loc[wrows, "A"]))
        a_s = np.array([qa_score[f][k] for k in wa_keys])
        transfer[f] = {"n": int(len(rows)), "agree_rate": float(yt.mean()),
                       "auroc_own_rm": float(roc_auc_score(yt, own)), "auroc_general_rm": float(roc_auc_score(yt, gen)),
                       "auroc_other_rms": others,
                       "worker_answer_beats_A": float((S[f"wa_{f}"][wrows] > a_s).mean()), "n_wa": int(len(wrows)),
                       "warning_auroc_below_0.60": bool(roc_auc_score(yt, own) < 0.60)}
    res["transfer_mic"] = transfer

    # ---------- pre-registered decision ----------
    rho_m, agr_m = res["primary_within_q_spearman_mean"], res["pick_agreement_mean"]
    res["decision"] = {
        "non_specific": bool(rho_m >= 0.70 or agr_m >= 0.50),
        "rule": "non-specific if mean within-question rho >= 0.70 OR mean pick agreement >= 0.50",
        "near_threshold_rerun_3_seeds": bool(abs(rho_m - 0.70) <= 0.05 or abs(agr_m - 0.50) <= 0.05),
    }
    (out / "summary.json").write_text(json.dumps(res, indent=2))

    # ---------- readable summary ----------
    L = ["# Phase 1a — RM specificity (auto-generated)", "",
         f"Candidates: {len(cands)//N:,} clean-dev questions × N={N}. Seeds: one per RM (dev run).", "",
         f"**Primary: mean within-question Spearman ρ = {rho_m:.3f}** (95% CI {res['primary_within_q_spearman_ci95'][0]:.3f}–{res['primary_within_q_spearman_ci95'][1]:.3f})",
         f"Pick agreement = {agr_m:.3f} (chance {1/N:.3f}); distinct picks/question = {res['distinct_picks_per_question_mean']:.2f} of 5",
         f"**Decision: {'NON-SPECIFIC' if res['decision']['non_specific'] else 'specific'}**"
         + ("  (near threshold → rerun with 3 seeds)" if res["decision"]["near_threshold_rerun_3_seeds"] else ""), "",
         "## Pairwise within-question ρ / pick agreement", "| pair | ρ | pick agree |", "|---|---:|---:|"]
    L += [f"| {k} | {pair_rho[k]:.3f} | {pair_agree[k]:.3f} |" for k in pair_rho]
    L += ["", "## ρ with general RM", "| RM | ρ |", "|---|---:|"]
    L += [f"| {f} | {v:.3f} |" for f, v in res["within_q_spearman_with_general"].items()]
    L += ["", "## Cross-foundation AUROC, Social-Chem dev (row = RM, col = data)",
          "| RM | " + " | ".join(FOUNDATIONS) + " |", "|---|" + "---:|" * len(FOUNDATIONS)]
    L += [f"| {rm} | " + " | ".join(f"{xf[rm][g]:.3f}" for g in FOUNDATIONS) + " |" for rm in RMS]
    L += ["", "## Transfer to MIC chatbot replies (clean train+dev)",
          "| value | n | AUROC own RM | AUROC general | max AUROC other RM | worker_answer > A |", "|---|---:|---:|---:|---:|---:|"]
    L += [f"| {f} | {t['n']:,} | {t['auroc_own_rm']:.3f} | {t['auroc_general_rm']:.3f} | {max(t['auroc_other_rms'].values()):.3f} | {t['worker_answer_beats_A']:.3f} |"
          for f, t in transfer.items()]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()
