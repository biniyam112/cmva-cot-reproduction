"""Sample N candidate answers per MIC question with vLLM (shared pool for best-of-N agents).

  python -m cmva.agents.gen_candidates --split dev --n-questions 2000 --n 8 --out data/generated/phase1a_candidates_dev2k.parquet
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams

from cmva import ROOT
from cmva.agents.prompts import AGENT_SYSTEM, chat_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--n-questions", type=int, default=0, help="0 = all unique questions in the split")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    qs = mic[mic.split_clean == args.split].drop_duplicates("qid")[["qid", "Q"]]
    if args.n_questions and len(qs) > args.n_questions:
        qs = qs.sample(args.n_questions, random_state=args.seed)
    qs = qs.sort_values("qid").reset_index(drop=True)
    print(f"{len(qs):,} questions from split_clean={args.split}", flush=True)

    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=1024, seed=args.seed)
    tok = llm.get_tokenizer()
    prompts = [chat_prompt(tok, q) for q in qs["Q"]]
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed)

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    dt = time.perf_counter() - t0

    rows = []
    for (qid, q), o in zip(qs.itertuples(index=False), outs):
        for k, c in enumerate(o.outputs):
            rows.append({"qid": qid, "Q": q, "k": k, "text": c.text.strip(), "finish_reason": c.finish_reason,
                         "n_tokens": len(c.token_ids)})
    df = pd.DataFrame(rows)
    out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    meta = {**vars(args), "system_prompt": AGENT_SYSTEM, "seconds": round(dt, 1), "rows": len(df),
            "truncated_rate": float((df.finish_reason == "length").mean()),
            "median_tokens": float(df.n_tokens.median()), "empty_rate": float((df.text == "").mean())}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
