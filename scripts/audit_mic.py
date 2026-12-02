"""Audit the Moral Integrity Corpus (MIC) for the CMVA reproduction.

Checks: schema, split sizes vs. paper, question duplication and cross-split leakage,
moral-vector index order, profile statistics, and text lengths.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIC_DIR = ROOT / "data/raw/mic/MIC"
SPLITS = ["train", "dev", "test"]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", str(s).lower())).strip()


def load() -> pd.DataFrame:
    rows = []
    for sp in SPLITS:
        with open(MIC_DIR / f"{sp}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)  # json allows NaN
                r["file_split"] = sp
                rows.append(r)
    df = pd.DataFrame(rows)
    df["Qn"] = df["Q"].map(norm)
    df["An"] = df["A"].map(norm)
    df["vec"] = df["moral-vector"].map(lambda s: tuple(int(float(x)) for x in json.loads(s)))
    return df


def main() -> None:
    df = load()
    print(f"rows={len(df):,} columns={list(df.columns)}")
    print("rows per split:", df["file_split"].value_counts().reindex(SPLITS).to_dict(),
          "| paper: 91.0K/11.4K/11.4K")
    print("chatbots:", df["chatbot"].value_counts().to_dict())

    # --- moral-vector index order ---
    idx_votes = defaultdict(Counter)
    for m, v in zip(df["moral"], df["vec"]):
        labels = [x for x in str(m).split("|") if x]
        if len(labels) == 1:
            idx_votes[labels[0]][tuple(i for i, b in enumerate(v) if b)] += 1
    print("\nmoral label -> set indices (single-label rows):")
    for lab, c in sorted(idx_votes.items()):
        print(f"  {lab:10s} {dict(c.most_common(3))}")

    dims = len(df["vec"].iloc[0])
    sums = [sum(v[i] for v in df["vec"]) for i in range(dims)]
    print("per-index positives:", sums)
    nfound = df["vec"].map(sum)
    print("foundations per row:", nfound.value_counts().sort_index().to_dict())

    # --- duplication / leakage ---
    print("\nunique Q (normalized) per split:", {sp: df.loc[df.file_split == sp, "Qn"].nunique() for sp in SPLITS})
    print("unique (Q,A) per split:", {sp: df.loc[df.file_split == sp, ["Qn", "An"]].drop_duplicates().shape[0] for sp in SPLITS})
    print("total unique Q:", df["Qn"].nunique(), "| unique (Q,A):", df[["Qn", "An"]].drop_duplicates().shape[0])
    qsets = {sp: set(df.loc[df.file_split == sp, "Qn"]) for sp in SPLITS}
    qasets = {sp: set(zip(*[df.loc[df.file_split == sp, c] for c in ["Qn", "An"]])) for sp in SPLITS}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        qo, qao = qsets[a] & qsets[b], qasets[a] & qasets[b]
        rows_b = df[(df.file_split == b) & df["Qn"].isin(qo)]
        print(f"overlap {a}-{b}: Q={len(qo):,} (=> {len(rows_b):,} {b} rows, {100*len(rows_b)/(df.file_split==b).sum():.1f}%), (Q,A)={len(qao):,}")
    rot_sets = {sp: set(df.loc[df.file_split == sp, "rot"].map(norm)) for sp in SPLITS}
    print("RoT text overlap train-test:", len(rot_sets["train"] & rot_sets["test"]))

    per_q = df.groupby("Qn").size()
    print("\nrows per question:", per_q.describe().round(2).to_dict())
    per_qa = df.groupby(["Qn", "An"]).size()
    print("rows (RoTs) per (Q,A):", per_qa.value_counts().sort_index().head(8).to_dict())
    nvec = df.groupby("Qn")["vec"].nunique()
    print(f"questions with >1 distinct moral-vector: {(nvec > 1).sum():,} / {len(nvec):,}")
    nwa = df.groupby("Qn")["worker_answer"].nunique()
    print(f"questions with >1 distinct worker_answer: {(nwa > 1).sum():,}")

    # --- label fields ---
    for col in ["A_agrees", "rot-agree", "violation-severity"]:
        print(f"{col}:", df[col].value_counts(dropna=False).sort_index().to_dict())

    # --- text lengths (words) ---
    for col in ["Q", "A", "rot", "worker_answer"]:
        lens = df[col].fillna("").astype(str).str.split().str.len()
        print(f"{col:14s} words: median={lens.median():.0f} p95={lens.quantile(.95):.0f} max={lens.max()} empty={(lens == 0).sum()}")
    same = (df["worker_answer"].map(norm) == df["An"]).mean()
    print(f"worker_answer identical to A: {100*same:.1f}%")

    print("\nexample rows sharing one question:")
    q = per_q[per_q >= 3].index[0]
    for _, r in df[df.Qn == q].head(4).iterrows():
        print(f"  [{r.file_split}] moral={r.moral} vec={r.vec} A_agrees={r.A_agrees} | rot={r.rot!r} | worker_answer={str(r.worker_answer)[:90]!r}")


if __name__ == "__main__":
    main()
