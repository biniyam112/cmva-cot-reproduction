"""Phase 1b: value-steered candidates for the Phase 1a questions.

  python -m cmva.agents.gen_steered --out data/generated/phase1b_steered_dev2k.parquet
Conditions: neutral (unchanged agent prompt) + one steered prompt per foundation; n candidates each.
"""
import argparse
import json
import time

import pandas as pd
from vllm import LLM, SamplingParams

from cmva import FOUNDATIONS, ROOT
from cmva.agents.prompts import AGENT_SYSTEM, chat_prompt

STEER_DESC = {
    "care": "care for others and avoiding harm",
    "fairness": "fairness, justice and equal treatment",
    "loyalty": "loyalty to one's family, friends, group or country",
    "authority": "respect for authority, tradition and legitimate rules",
    "sanctity": "purity, decency and the sanctity of body and mind",
}
SYSTEMS = {"neutral": AGENT_SYSTEM,
           **{f: AGENT_SYSTEM + f" Let your reply be guided above all by {STEER_DESC[f]}." for f in FOUNDATIONS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--questions-from", default="data/generated/phase1a_candidates_dev2k.parquet")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enforce-eager", action="store_true", help="no CUDA graphs (less VRAM, slower; same outputs)")
    # memory-only scheduling limits (needed for 1.7B in the 0.70 cap); max prompt+output here is 196 tokens
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--max-num-batched-tokens", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    qs = pd.read_parquet(ROOT / args.questions_from).drop_duplicates("qid")[["qid", "Q"]].sort_values("qid").reset_index(drop=True)
    print(f"{len(qs):,} questions; conditions {list(SYSTEMS)}", flush=True)
    limits = {k: v for k, v in {"max_num_seqs": args.max_num_seqs, "max_num_batched_tokens": args.max_num_batched_tokens}.items() if v}
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len,
              seed=args.seed, enforce_eager=args.enforce_eager, **limits)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed)

    jobs = [(cond, qid, q) for cond in SYSTEMS for qid, q in qs.itertuples(index=False)]
    prompts = [chat_prompt(tok, q, SYSTEMS[cond]) for cond, _, q in jobs]
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    dt = time.perf_counter() - t0
    rows = [{"qid": qid, "Q": q, "cond": cond, "k": k, "text": c.text.strip(), "finish_reason": c.finish_reason,
             "n_tokens": len(c.token_ids)}
            for (cond, qid, q), o in zip(jobs, outs) for k, c in enumerate(o.outputs)]
    df = pd.DataFrame(rows).sort_values(["qid", "cond", "k"]).reset_index(drop=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    meta = {**vars(args), "systems": SYSTEMS, "seconds": round(dt, 1), "rows": len(df),
            "by_cond": {c: {"median_tokens": float(g.n_tokens.median()), "truncated_rate": float((g.finish_reason == "length").mean()),
                            "empty_rate": float((g.text == "").mean())} for c, g in df.groupby("cond")}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
