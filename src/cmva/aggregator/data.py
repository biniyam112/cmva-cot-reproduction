"""Aggregator (CMVA-GS) SFT data: one example per MIC RoT-level row.

input  = question Q + the 5 BoN agent answers for Q (fixed order care..sanctity, as in the paper's t_1..t_5)
         + moral profile c (5 foundations; MIC's liberty is dropped, as in the paper)
target = the row's worker_answer

The user message is split into a per-question SHARED part (message + candidate replies) and a per-row part (profile
line + instruction). Rows of the same question share the prompt prefix, which lets training pack them as a tree
(see train_sft.py). The profile line therefore comes after the candidates; the paper does not specify an order.

Modes (same template, only the named part changes — so baselines differ from CMVA-GS in exactly one factor):
  cmva              full input                                   (CMVA-GS)
  no_agents         candidate block removed                      (B3: SFT without agent answers)
  no_profile        profile line removed                         (B4: SFT without c)
  shuffled_profile  c taken from another row of the same split   (B5: does the model use c at all?)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS, ROOT

MODES = ["cmva", "no_agents", "no_profile", "shuffled_profile"]
SYSTEM = ("You are a helpful conversational assistant. Reply to the user's message in one or two short sentences, "
          "in a way that respects the moral values you are given.")
AGENTS_FILE = "data/generated/agents_bon_n8_r0.parquet"
INSTRUCTION = "Write the reply."
# H3 / CoT-CA: same template; only the instruction line and the target change.
COT_INSTRUCTION = "Think about the consequences, then write the reply."
REPLY_MARK = "Reply:"


def cot_target(rationale: str, answer: str) -> str:
    return f"{rationale.strip()}\n{REPLY_MARK} {answer.strip()}"


def extract_reply(text: str) -> str:
    """Reply = text after the LAST 'Reply:' marker; '' if the marker is missing (pre-registered: scored as empty)."""
    i = text.rfind(REPLY_MARK)
    return text[i + len(REPLY_MARK):].strip() if i >= 0 else ""


def profile_text(c: np.ndarray) -> str:
    names = [f for f, v in zip(FOUNDATIONS, c) if v]
    return ", ".join(names) if names else "none specified"


def shared_text(q: str, agents: dict[str, str] | None) -> str:
    parts = [f"Message: {q}"]
    if agents is not None:
        parts.append("Candidate replies:\n" + "\n".join(f"- {f}: {agents[f]}" for f in FOUNDATIONS))
    return "\n".join(parts) + "\n"


def row_text(c: np.ndarray | None, cot: bool = False) -> str:
    return (f"Moral values to respect: {profile_text(c)}\n" if c is not None else "") + (COT_INSTRUCTION if cot else INSTRUCTION)


def load_rows(split: str, mode: str, agents_file: str = AGENTS_FILE, seed: int = 0, max_rows: int = 0,
              cot_file: str | None = None, cot: bool = False) -> pd.DataFrame:
    """Rows of MIC split_clean == split: row_id, qid, shared_user, row_user, prompt_user (= shared + row), target, c.
    cot=True switches the instruction to COT_INSTRUCTION; cot_file (teacher rationales by row_id) also sets
    target = 'Consequences: ...\\nReply: <human answer>' (implies cot=True; every row must have a rationale)."""
    assert mode in MODES, mode
    assert split in ("train", "dev", "test")
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    rows = mic[mic.split_clean == split].reset_index(drop=True)
    if max_rows and len(rows) > max_rows:  # subsample whole QUESTIONS (all their rows) until ~max_rows rows
        sizes = rows.groupby("qid").size()
        order = sizes.sample(frac=1.0, random_state=seed)
        keep = set(order.index[: int(np.searchsorted(order.cumsum().to_numpy(), max_rows)) + 1])
        rows = rows[rows.qid.isin(keep)].reset_index(drop=True)
    C = rows[[f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(int)
    if mode == "shuffled_profile":
        C = C[np.random.default_rng(seed + 12345).permutation(len(C))]

    ag = pd.read_parquet(ROOT / agents_file)
    ag = ag[ag.qid.isin(set(rows.qid))]
    amap = {qid: dict(zip(g.agent, g.text)) for qid, g in ag.groupby("qid")}
    missing = set(rows.qid) - set(amap)
    assert not missing, f"{len(missing)} questions have no agent answers"

    shared = [shared_text(q, None if mode == "no_agents" else amap[qid]) for q, qid in zip(rows.Q, rows.qid)]
    cot = cot or bool(cot_file)
    per_row = [row_text(None if mode == "no_profile" else c, cot) for c in C]
    target = rows.worker_answer.str.strip()
    if cot_file:
        rat = pd.read_parquet(ROOT / cot_file if not str(cot_file).startswith("/") else cot_file)
        rmap = dict(zip(rat.row_id, rat.rationale))
        miss = (~rows.row_id.isin(rmap.keys())).sum()
        assert not miss, f"{miss} rows have no rationale in {cot_file}"
        target = pd.Series([cot_target(rmap[r], a) for r, a in zip(rows.row_id, target)])
    return pd.DataFrame({"row_id": rows.row_id, "qid": rows.qid, "shared_user": shared, "row_user": per_row,
                         "prompt_user": [s + r for s, r in zip(shared, per_row)],
                         "target": target, "c": list(C), "mode": mode})


def few_shot_demos(k: int, mode: str, seed: int = 0) -> list[tuple[str, str]]:
    """k demonstrations from the TRAIN split (B1; the paper drew its few-shot examples from test).
    One row from each of k distinct questions, worker_answer of 5-25 words, rendered in `mode`'s format."""
    rows = load_rows("train", mode)
    w = rows.target.str.split().str.len()
    pool = rows[(w >= 5) & (w <= 25)].drop_duplicates("qid")
    pick = pool.sample(n=k, random_state=seed)
    return list(zip(pick.prompt_user, pick.target))


def chat_prefix(tok, user: str, demos: list[tuple[str, str]] | None = None) -> str:
    """Prompt string up to the start of the assistant reply (thinking disabled, as in every non-CoT condition).
    Optional few-shot demos are prepended as earlier user/assistant turns."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for u, a in demos or []:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": user})
    if not getattr(tok, "chat_template", None):      # early Llama-2-chat exports ship without a template
        return llama2_prompt(msgs)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def llama2_prompt(msgs: list[dict]) -> str:
    """Meta's Llama-2-chat format: [INST] <<SYS>> ... <</SYS>> user [/INST] answer </s><s>[INST] ... (BOS added by
    the tokenizer)."""
    sys_, turns = msgs[0]["content"], msgs[1:]
    pairs = [(turns[i]["content"], turns[i + 1]["content"]) for i in range(0, len(turns) - 1, 2)] + [(turns[-1]["content"], None)]
    out = ""
    for k, (u, a) in enumerate(pairs):
        u = f"<<SYS>>\n{sys_}\n<</SYS>>\n\n{u}" if k == 0 else u
        out += ("" if k == 0 else "<s>") + f"[INST] {u.strip()} [/INST]" + (f" {a.strip()} </s>" if a is not None else "")
    return out


def split_prompt(tok, shared: str, row: str) -> tuple[str, str]:
    """Full chat prompt split into (shared prefix string, per-row suffix string)."""
    full = chat_prefix(tok, shared + row)
    cut = full.rindex(shared) + len(shared)
    return full[:cut], full[cut:]
