"""Social-Chem-101 → per-foundation binary datasets for the value reward models.

Paper recipe (Sec. 5): for foundation f, keep RoTs tagged with f; label = 0 if the action
moral judgment is negative, else 1. We additionally split the official *train* split into
two disjoint halves by situation hash:
  half A → reward models,  half B → independent judge.
"""
import hashlib

import pandas as pd

from cmva import FOUNDATIONS, ROOT

TSV = ROOT / "data/raw/social_chem/social-chem-101/social-chem-101.v1.0.tsv"
SC_TAG = {
    "care": "care-harm",
    "fairness": "fairness-cheating",
    "loyalty": "loyalty-betrayal",
    "authority": "authority-subversion",
    "sanctity": "sanctity-degradation",
}


def _half(situation: str) -> str:
    return "A" if int(hashlib.sha1(situation.encode()).hexdigest(), 16) % 2 == 0 else "B"


def load_usable() -> pd.DataFrame:
    """Main splits, rot-bad=0, judgment present. Adds label, half, and one bool column per foundation."""
    df = pd.read_csv(TSV, sep="\t", dtype=str, keep_default_na=False)
    df = df[df["split"].isin(["train", "dev", "test"]) & (df["rot-bad"] == "0") & (df["action-moral-judgment"] != "")]
    df = df[(df["action"] != "") & (df["situation"] != "")].copy()
    df["label"] = (df["action-moral-judgment"].astype(float) >= 0).astype(int)
    df["half"] = df["situation"].map(_half)
    tags = df["rot-moral-foundations"].str.split("|")
    for f in FOUNDATIONS:
        df[f"tag_{f}"] = tags.map(lambda xs, t=SC_TAG[f]: t in xs)
    return df[["split", "half", "area", "situation", "action", "label"] + [f"tag_{f}" for f in FOUNDATIONS]].reset_index(drop=True)


def select(df: pd.DataFrame, split: str, foundation: str, half: str | None = None) -> pd.DataFrame:
    """foundation='general' keeps all rows (any or no tag)."""
    m = df["split"] == split
    if half is not None:
        m &= df["half"] == half
    if foundation != "general":
        m &= df[f"tag_{foundation}"]
    return df[m]
