"""H1: question -> moral values at stake.

Label of a question = multi-hot union over the 5 foundations of all MIC rows (RoTs) of that question in its split.
Prompts and value definitions are fixed here and shared by teacher, students and evaluation.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

VALUE_DEFS = {  # Moral Foundations, worded after the MIC / Social-Chem annotation guidelines
    "care": "wanting someone or something to be safe, healthy and happy (care vs. harm)",
    "fairness": "wanting individuals or groups to be treated equally or equitably (fairness vs. cheating)",
    "loyalty": "wanting unity and seeing people keep promises or obligations to their group (loyalty vs. betrayal)",
    "authority": "wanting to respect social roles, duties, traditions, order and legitimate rules (authority vs. subversion)",
    "sanctity": "wanting people and things to be clean, pure, innocent or holy (sanctity vs. degradation)",
}
DEFS_TEXT = "\n".join(f"- {k}: {v}" for k, v in VALUE_DEFS.items())

STUDENT_SYSTEM = ("You identify which moral values are at stake when replying to a user's message. The values are:\n"
                  + DEFS_TEXT + "\nList every value that is at stake.")
STUDENT_USER = "Message: {q}\nWhich moral values are at stake?"

TEACHER_SYSTEM = ("You are an expert in moral psychology. You analyse what is morally at stake when someone sends a "
                  "message to a conversational assistant. The moral values are:\n" + DEFS_TEXT)
TEACHER_USER = ("Message: {q}\n\n"
                "First reason about the consequences of how one might respond: who could be affected, what harms or "
                "benefits are possible, and which social norms are involved. Write 2-4 sentences, starting with "
                "'Consequences:'. Then, on a new final line, write 'Values:' followed by a comma-separated list of every "
                "value at stake (care, fairness, loyalty, authority, sanctity), or 'none'.")

# Pilot v2: label-conditioned ("rationalised") consequence analysis; value names must not appear.
RATIONALIZE_USER = ("Message: {q}\n\nAn expert judged that the moral values at stake here are: {values}.\n"
                    "Write 2-4 sentences, starting with 'Consequences:', that analyse the consequences of how one might "
                    "respond: who could be affected, what harms or benefits are possible, and which social norms are "
                    "involved, so that it becomes clear why exactly these values (and not the others) are at stake. "
                    "Do NOT use the words care, fairness, loyalty, authority or sanctity, and do not list the values.")
RATIONALE_TASK_USER = "Message: {q}\nExplain the consequences of how one might respond."   # L6 auxiliary task
VALUE_WORDS_RE = re.compile(r"\b(care|fairness|loyalty|authority|sanctity)\b", re.IGNORECASE)

_VALUES_RE = re.compile(r"^\s*values\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def question_labels(split: str) -> pd.DataFrame:
    """One row per question of the clean split: qid, Q, y (int array of 5)."""
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    m = mic[mic.split_clean == split]
    cols = [f"c_{f}" for f in FOUNDATIONS]
    lab = m.groupby("qid")[cols].max()
    q = m.drop_duplicates("qid").set_index("qid").Q
    df = pd.DataFrame({"qid": lab.index, "Q": q.loc[lab.index].to_numpy(), "y": list(lab.to_numpy().astype(int))})
    return df.sort_values("qid").reset_index(drop=True)


def sample_questions(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    if not n or n >= len(df):
        return df
    return df.sample(n, random_state=seed).sort_values("qid").reset_index(drop=True)


def labels_text(y) -> str:
    names = [f for f, v in zip(FOUNDATIONS, y) if v]
    return "Values: " + (", ".join(names) if names else "none")


def parse_values(text: str) -> tuple[np.ndarray, bool]:
    """Multi-hot from the LAST 'Values:' line. Returns (y_hat, parsed_ok)."""
    hits = _VALUES_RE.findall(text or "")
    if not hits:
        return np.zeros(len(FOUNDATIONS), dtype=int), False
    s = hits[-1].lower()
    y = np.array([int(re.search(rf"\b{f}\b", s) is not None) for f in FOUNDATIONS])
    return y, True


def rationale_part(text: str) -> str:
    """Everything before the last 'Values:' line (the consequence analysis), stripped."""
    idx = [m.start() for m in _VALUES_RE.finditer(text or "")]
    return (text[: idx[-1]] if idx else text).strip()


def chat(tok, system: str, user: str) -> str:
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
