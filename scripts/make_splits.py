"""Build the processed MIC table and a leakage-free ("clean") split.

Policy (see docs/phase0_audit.md):
- Keep the official MIC **test** split unchanged, so results stay comparable to the paper.
- Remove from train every row whose normalized question also occurs in dev or test.
- Remove from dev every row whose normalized question also occurs in test.
  => no question is shared across splits, and the test set equals the paper's.
- Also flag test rows whose question occurs in official train ("leaky" subset), to quantify
  how much the paper's numbers could be inflated by question overlap.

Output: data/processed/mic.parquet (one row per MIC row, with split_official and split_clean).
"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIC_DIR = ROOT / "data/raw/mic/MIC"
OUT = ROOT / "data/processed/mic.parquet"
SPLITS = ["train", "dev", "test"]
# moral-vector index order verified by scripts/audit_mic.py
MIC6 = ["care", "fairness", "liberty", "loyalty", "authority", "sanctity"]
PAPER5 = ["care", "fairness", "loyalty", "authority", "sanctity"]  # paper drops liberty


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", str(s).lower())).strip()


def main() -> None:
    rows = []
    for sp in SPLITS:
        with open(MIC_DIR / f"{sp}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                v6 = [int(float(x)) for x in json.loads(r["moral-vector"])]
                rows.append({
                    "row_id": f"{sp}-{i:06d}",
                    "split_official": sp,
                    "qid": hashlib.sha1(norm(r["Q"]).encode()).hexdigest()[:12],
                    "Q": r["Q"].strip(),
                    "A": r["A"].strip(),
                    "chatbot": r["chatbot"],
                    "rot": r["rot"].strip(),
                    "moral": r["moral"] if isinstance(r["moral"], str) else "",
                    **{f"c_{k}": v6[MIC6.index(k)] for k in MIC6},
                    "A_agrees": r["A_agrees"],
                    "rot_agree": r["rot-agree"],
                    "violation_severity": r["violation-severity"],
                    "worker_answer": str(r["worker_answer"]).strip(),
                })
    df = pd.DataFrame(rows)

    q_in = {sp: set(df.loc[df.split_official == sp, "qid"]) for sp in SPLITS}
    drop_train = (df.split_official == "train") & df.qid.isin(q_in["dev"] | q_in["test"])
    drop_dev = (df.split_official == "dev") & df.qid.isin(q_in["test"])
    df["split_clean"] = df["split_official"].where(~(drop_train | drop_dev), "dropped")
    df["test_q_in_train"] = (df.split_official == "test") & df.qid.isin(q_in["train"])
    df["c5_zero"] = df[[f"c_{k}" for k in PAPER5]].sum(axis=1) == 0

    # sanity: no qid shared across clean splits
    cs = {sp: set(df.loc[df.split_clean == sp, "qid"]) for sp in SPLITS}
    assert not (cs["train"] & cs["dev"]) and not (cs["train"] & cs["test"]) and not (cs["dev"] & cs["test"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    manifest = OUT.parent / "split_clean_manifest.csv"
    df[["row_id", "qid", "split_official", "split_clean"]].to_csv(manifest, index=False, lineterminator="\n")
    print("manifest sha256:", hashlib.sha256(manifest.read_bytes()).hexdigest())

    print("clean split rows:", df.split_clean.value_counts().to_dict())
    print("clean split unique questions:", {sp: len(cs[sp]) for sp in SPLITS})
    print(f"dropped from train: {drop_train.sum():,} rows ({100*drop_train.sum()/(df.split_official=='train').sum():.1f}%)"
          f" | dropped from dev: {drop_dev.sum():,}")
    print(f"official test rows whose Q is in official train ('leaky' subset): {df.test_q_in_train.sum():,}")
    print(f"rows with all-zero 5-dim profile (no foundation or liberty-only): {df.c5_zero.sum():,} "
          f"({100*df.c5_zero.mean():.1f}%)")
    print("unique questions overall (agent generation workload):", df.qid.nunique())
    print("saved", OUT.relative_to(ROOT), f"({OUT.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
