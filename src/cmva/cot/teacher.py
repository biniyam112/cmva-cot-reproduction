"""Label-blind teacher rationales: Qwen3-8B writes 'Consequences: ... / Values: ...' for questions.

  python -m cmva.cot.teacher --split train --n-questions 5000 --n 4 --temperature 0.7 --tp 2 --out .../teacher_train.parquet
  python -m cmva.cot.teacher --split dev --n 1 --temperature 0 --tp 2 --out .../teacher_dev.parquet     (L7 reference)
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from cmva import FOUNDATIONS
from cmva.cot.data import (RATIONALIZE_USER, TEACHER_SYSTEM, TEACHER_USER, VALUE_WORDS_RE, chat, parse_values,
                           question_labels, sample_questions)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--n-questions", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--rationalize", action="store_true", help="pilot v2: teacher sees the gold values (no Values line)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    qs = sample_questions(question_labels(args.split), args.n_questions, args.data_seed)
    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem,
              max_model_len=1024, seed=0, quantization=args.quantization)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p if args.temperature > 0 else 1.0,
                        max_tokens=args.max_tokens, seed=0)
    def user(q, y):
        if not args.rationalize:
            return TEACHER_USER.format(q=q)
        names = [f for f, v in zip(FOUNDATIONS, y) if v]
        return RATIONALIZE_USER.format(q=q, values=", ".join(names) if names else "none of the five")

    t0 = time.perf_counter()
    outs = llm.generate([chat(tok, TEACHER_SYSTEM, user(q, y)) for q, y in zip(qs.Q, qs.y)], sp)
    dt = time.perf_counter() - t0
    rows = []
    for (qid, q, y), o in zip(qs[["qid", "Q", "y"]].itertuples(index=False), outs):
        for k, c in enumerate(o.outputs):
            if args.rationalize:  # no label to parse; record whether value names leaked into the rationale
                yh, ok = list(y), bool(c.text.strip().lower().startswith("consequences:"))
                rows.append({"qid": qid, "Q": q, "y": list(y), "k": k, "text": c.text.strip(), "y_hat": yh, "parsed": ok,
                             "hamming": 0, "value_word_leak": bool(VALUE_WORDS_RE.search(c.text)),
                             "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids)})
                continue
            yh, ok = parse_values(c.text)
            rows.append({"qid": qid, "Q": q, "y": list(y), "k": k, "text": c.text.strip(), "y_hat": list(yh), "parsed": ok,
                         "hamming": int(sum(a != b for a, b in zip(y, yh))), "finish_reason": c.finish_reason,
                         "n_tokens": len(c.token_ids)})
    df = pd.DataFrame(rows)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    meta = {**vars(args), "questions": len(qs), "rows": len(df), "seconds": round(dt, 1),
            "tok_per_s": round(df.n_tokens.sum() / dt), "parse_rate": float(df.parsed.mean()),
            "truncated_rate": float((df.finish_reason == "length").mean()),
            "exact_match_any_sample": float(df.groupby("qid").hamming.min().eq(0).mean()),
            "hamming_le1_any_sample": float(df.groupby("qid").hamming.min().le(1).mean())}
    if args.rationalize:
        meta["value_word_leak_rate"] = float(df.value_word_leak.mean())
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
