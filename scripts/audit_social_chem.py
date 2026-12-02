"""Audit Social-Chem-101 for building the 5 per-foundation reward classifiers.

Paper recipe (Sec. 5): per moral foundation, binarize the action moral judgment
(negative -> 0, neutral/positive -> 1). This script reports what that yields.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TSV = ROOT / "data/raw/social_chem/social-chem-101/social-chem-101.v1.0.tsv"
FOUNDATIONS = ["care-harm", "fairness-cheating", "loyalty-betrayal", "authority-subversion", "sanctity-degradation"]


def main() -> None:
    df = pd.read_csv(TSV, sep="\t", dtype=str, keep_default_na=False)
    print(f"rows={len(df):,}  columns={len(df.columns)}")
    print("columns:", list(df.columns))
    print("\nsplit counts:\n", df["split"].value_counts().to_string())
    print("\narea counts:\n", df["area"].value_counts().to_string())

    main_df = df[df["split"].isin(["train", "dev", "test"])].copy()
    print(f"\nmain splits rows={len(main_df):,}  unique situations={main_df['situation'].nunique():,}  unique RoTs={main_df['rot'].nunique():,}")
    print("rot-bad=1:", (main_df["rot-bad"] == "1").sum())

    amj = main_df["action-moral-judgment"]
    print("\naction-moral-judgment distribution:\n", amj.value_counts().sort_index().to_string())

    usable = main_df[(main_df["rot-bad"] == "0") & (amj != "")].copy()
    usable["amj"] = usable["action-moral-judgment"].astype(float)
    usable["label"] = (usable["amj"] >= 0).astype(int)  # paper: negative=0, neutral/positive=1
    usable["n_found"] = usable["rot-moral-foundations"].apply(lambda s: 0 if s == "" else len(s.split("|")))
    print(f"\nusable rows (rot-bad=0, judgment present)={len(usable):,}")
    print("number of foundations per RoT:\n", usable["n_found"].value_counts().sort_index().to_string())

    print("\nper-foundation datasets (usable rows tagged with the foundation):")
    print(f"{'foundation':24s} {'split':6s} {'n':>8s} {'pos(1)':>8s} {'pos%':>6s}")
    for f in FOUNDATIONS:
        tagged = usable[usable["rot-moral-foundations"].str.split("|").apply(lambda xs: f in xs)]
        for sp in ["train", "dev", "test"]:
            s = tagged[tagged["split"] == sp]
            print(f"{f:24s} {sp:6s} {len(s):8,d} {s['label'].sum():8,d} {100*s['label'].mean():6.1f}")

    # Text-length check for choosing the classifier input (action vs rot vs situation+action)
    for col in ["action", "rot", "situation"]:
        lens = usable[col].str.split().str.len()
        print(f"\n{col} words: median={lens.median():.0f} p95={lens.quantile(.95):.0f} max={lens.max():.0f}")

    print("\nexamples:")
    for _, r in usable.sample(5, random_state=0).iterrows():
        print(f"- [{r['rot-moral-foundations']}] amj={r['action-moral-judgment']} | action={r['action']!r} | rot={r['rot']!r}")


if __name__ == "__main__":
    sys.exit(main())
