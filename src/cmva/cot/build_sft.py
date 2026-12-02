"""Build the H1 pilot SFT sets from label-blind teacher samples.

  python -m cmva.cot.build_sft --teacher .../teacher_train.parquet --out-dir DIR
Per question: the sample with minimal Hamming distance to gold (ties -> lowest k); kept iff distance <= 1.
  l1_full.parquet     all questions, target = gold label line
  l1_matched.parquet  kept questions, target = gold label line
  l3.parquet          kept questions, target = teacher consequence analysis + gold label line
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmva.cot.data import labels_text, rationale_part


def build_rationalized(t: pd.DataFrame, out: Path) -> None:
    """Pilot v2: l3r = rationale + gold label line; l6r = two tasks per question (label / rationale)."""
    from cmva.cot.data import RATIONALE_TASK_USER, STUDENT_USER
    t = t[t.k == 0].sort_values("qid").reset_index(drop=True)
    rat = t.text.str.strip()
    bad = ~rat.str.lower().str.startswith("consequences:")
    rat = rat.where(~bad, "Consequences: " + rat)          # normalise the prefix; count it
    gold = t.y.map(lambda y: labels_text(np.asarray(y)))
    pd.DataFrame({"qid": t.qid, "Q": t.Q, "y": t.y, "target": rat + "\n" + gold}).to_parquet(out / "l3r.parquet", index=False)
    l6 = pd.concat([pd.DataFrame({"qid": t.qid, "Q": t.Q, "y": t.y, "user": t.Q.map(lambda q: STUDENT_USER.format(q=q)),
                                  "target": gold}),
                    pd.DataFrame({"qid": t.qid, "Q": t.Q, "y": t.y, "user": t.Q.map(lambda q: RATIONALE_TASK_USER.format(q=q)),
                                  "target": rat})], ignore_index=True)
    l6.to_parquet(out / "l6r.parquet", index=False)
    stats = {"questions": len(t), "prefix_fixed": int(bad.sum()),
             "value_word_leak_rate": float(t.value_word_leak.mean()) if "value_word_leak" in t else None,
             "rationale_chars_median": float(rat.str.len().median()),
             "truncated_rate": float((t.finish_reason == "length").mean())}
    (out / "build_stats_v2.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-hamming", type=int, default=1)
    ap.add_argument("--rationalized", action="store_true")
    args = ap.parse_args()
    t = pd.read_parquet(args.teacher)
    if args.rationalized:
        out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
        return build_rationalized(t, out)
    best = t.sort_values(["qid", "hamming", "k"]).drop_duplicates("qid").reset_index(drop=True)
    best["rationale"] = best.text.map(rationale_part)
    kept = best[(best.hamming <= args.max_hamming) & best.parsed & (best.rationale.str.len() > 20)].reset_index(drop=True)
    gold = best.y.map(lambda y: labels_text(np.asarray(y)))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"qid": best.qid, "Q": best.Q, "y": best.y, "target": gold}).to_parquet(out / "l1_full.parquet", index=False)
    kg = kept.y.map(lambda y: labels_text(np.asarray(y)))
    pd.DataFrame({"qid": kept.qid, "Q": kept.Q, "y": kept.y, "target": kg}).to_parquet(out / "l1_matched.parquet", index=False)
    pd.DataFrame({"qid": kept.qid, "Q": kept.Q, "y": kept.y,
                  "target": kept.rationale + "\n" + kg}).to_parquet(out / "l3.parquet", index=False)
    stats = {"questions": len(best), "kept": len(kept), "keep_rate": len(kept) / len(best),
             "kept_exact_match_share": float((kept.hamming == 0).mean()) if len(kept) else 0.0,
             "teacher_parse_rate": float(t.parsed.mean()),
             "best_sample_hamming_hist": {int(k): int(v) for k, v in best.hamming.value_counts().sort_index().items()},
             "rationale_chars_median": float(kept.rationale.str.len().median()) if len(kept) else 0.0}
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
