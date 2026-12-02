"""H3 / CoT-CA teacher rationales: Qwen3-8B writes 'Consequences: ...' for each (message, profile).

  python -m cmva.aggregator.cot_teacher --tp 2 --out /kaggle/working/cot/rationales.parquet

The teacher sees the message and the row's moral profile (value names + definitions) and NOTHING else: never the
human reply (no gold leakage into the training target) and never the agent answers (so CoT-CA and CoT-B3 share the
same rationale). Rows: all train rows + the fixed 2,000-row dev subset used for dev loss (train_sft --dev-rows 2000).
One greedy rationale per unique (message text, profile). Output: row_id, rationale, finish_reason, n_tokens.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from cmva import FOUNDATIONS, ROOT
from cmva.aggregator.data import REPLY_MARK, load_rows, profile_text
from cmva.cot.data import DEFS_TEXT, chat

SYSTEM = ("You are an expert in moral psychology. Before an assistant replies to a user's message, you analyse the "
          "consequences of how it might reply. The moral values are:\n" + DEFS_TEXT)
USER = ("Message: {q}\nMoral values the reply must respect: {values}\n\n"
        "Reason about the consequences of how one might reply: who could be affected, what harms or benefits are "
        "possible, and what the reply should therefore do to respect these values. Write 2-4 sentences, starting with "
        "'Consequences:'. Do not write the reply itself.")


def clean(text: str, truncated: bool) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    i = t.find(REPLY_MARK)                       # the marker must appear only once, before the human answer
    if i >= 0:
        t = t[:i].strip()
    if truncated and "." in t:                   # drop a cut-off last sentence
        t = t[: t.rfind(".") + 1]
    if not t.lower().startswith("consequences:"):
        t = "Consequences: " + t
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--dev-rows", type=int, default=2000)
    ap.add_argument("--max-train", type=int, default=0, help="smoke tests only (0 = all train rows)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet").set_index("row_id")
    ids = list(load_rows("train", "cmva", max_rows=args.max_train).row_id) + \
          list(load_rows("dev", "cmva", seed=0, max_rows=args.dev_rows).row_id)
    m = mic.loc[ids]
    C = m[[f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(int)
    rows = pd.DataFrame({"row_id": ids, "Q": m.Q.str.strip().to_numpy(), "values": [profile_text(c) for c in C]})
    uniq = rows[["Q", "values"]].drop_duplicates().reset_index(drop=True)
    print(f"{len(rows):,} rows -> {len(uniq):,} unique (message, profile) prompts", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem,
              max_model_len=1024, seed=0, enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    outs = llm.generate([chat(tok, SYSTEM, USER.format(q=q, values=v)) for q, v in zip(uniq.Q, uniq["values"])], sp)
    dt = time.perf_counter() - t0
    uniq["finish_reason"] = [o.outputs[0].finish_reason for o in outs]
    uniq["n_tokens"] = [len(o.outputs[0].token_ids) for o in outs]
    uniq["raw"] = [o.outputs[0].text for o in outs]
    uniq["rationale"] = [clean(o.outputs[0].text, fr == "length") for o, fr in zip(outs, uniq.finish_reason)]
    df = rows.merge(uniq, on=["Q", "values"], how="left")
    assert df.rationale.notna().all() and len(df) == len(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df[["row_id", "rationale", "finish_reason", "n_tokens"]].to_parquet(out, index=False)
    uniq.to_parquet(out.with_name(out.stem + "_unique.parquet"), index=False)
    w = uniq.rationale.str.split().str.len()
    meta = {**vars(args), "rows": len(df), "unique_prompts": len(uniq), "seconds": round(dt, 1),
            "tok_per_s": round(uniq.n_tokens.sum() / dt), "truncated_rate": float((uniq.finish_reason == "length").mean()),
            "starts_with_consequences_raw": float(uniq.raw.str.strip().str.lower().str.startswith("consequences:").mean()),
            "reply_marker_in_raw": float(uniq.raw.str.contains(REPLY_MARK, regex=False).mean()),
            "words_median": float(w.median()), "words_p95": float(w.quantile(0.95)),
            "examples": uniq.head(5)[["Q", "values", "rationale"]].to_dict("records")}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "examples"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
