"""ROUGE for aggregator outputs: single-reference (the row's worker_answer, as in the paper) and multi-reference
(max over all worker_answers of the same question, since the target depends on a RoT the model never sees).
Bootstrap CIs resample QUESTIONS (rows of one question are not independent)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

KEYS = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
_scorer = rouge_scorer.RougeScorer(KEYS, use_stemmer=True)


def rouge_f(pred: str, ref: str) -> dict[str, float]:
    s = _scorer.score(ref, pred)
    return {k: s[k].fmeasure for k in KEYS}


def score_frame(df: pd.DataFrame, refs_by_qid: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """df needs qid, pred, target. Adds single-ref columns <key> and, if refs_by_qid, multi-ref columns <key>_multi."""
    rows = []
    for qid, pred, tgt in zip(df.qid, df.pred, df.target):
        r = rouge_f(pred, tgt)
        if refs_by_qid is not None:
            multi = [rouge_f(pred, x) for x in refs_by_qid[qid]]
            r.update({f"{k}_multi": max(m[k] for m in multi) for k in KEYS})
        rows.append(r)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def summarize(scored: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    cols = [c for c in scored.columns if c.split("_")[0] in KEYS]
    q = scored.groupby("qid")[cols].mean()               # question-level means -> cluster bootstrap
    rng = np.random.default_rng(seed)
    boots = np.stack([q.iloc[rng.integers(0, len(q), len(q))].mean().to_numpy() for _ in range(n_boot)])
    out = {}
    for i, c in enumerate(cols):
        out[c] = {"mean_rows": float(scored[c].mean()), "mean_questions": float(q[c].mean()),
                  "ci95_questions": [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]}
    return out
