"""Generate aggregator replies with vLLM (optionally with a LoRA adapter) and score ROUGE.

  python -m cmva.aggregator.generate --mode cmva --adapter ~/cmva/ckpt/agg/.../adapter_best --split dev --tag cmva_s0
  python -m cmva.aggregator.generate --mode cmva --adapter none --split dev --tag B0_zeroshot_aggprompt

Greedy decoding (deterministic up to vLLM batching numerics), max 96 new tokens, thinking disabled.
Writes results/phase3/gen/<tag>_<split>.parquet and results/phase3/gen/<tag>_<split>.json (ROUGE + CIs).
The test split requires --allow-test (frozen until final runs).
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from cmva import ROOT
from cmva.aggregator.data import MODES, REPLY_MARK, chat_prefix, extract_reply, few_shot_demos, load_rows
from cmva.eval.rouge import score_frame, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="cmva", choices=MODES)
    ap.add_argument("--adapter", required=True, help="path to a peft adapter dir, or 'none'")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--agents-file", default="data/generated/agents_bon_n8_r0.parquet")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--max-rows", type=int, default=0, help="subsample whole questions (0 = all rows of the split)")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--gpu-mem", type=float, default=0.70)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"], help="float16 on T4 (no bf16)")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--few-shot", type=int, default=0, help="B1: k train demonstrations as earlier chat turns")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (Qwen3-8B on 2x T4)")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--cot", action="store_true",
                    help="H3 / CoT-CA: CoT instruction; reply = text after the last 'Reply:' ('' if missing)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default="results/phase3/gen")
    args = ap.parse_args()
    assert args.split != "test" or args.allow_test, "test split is frozen; pass --allow-test only for final runs"

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    df = load_rows(args.split, args.mode, args.agents_file, seed=0, max_rows=args.max_rows, cot=args.cot)
    use_lora = args.adapter.lower() != "none"
    llm = LLM(model=args.model, dtype=args.dtype, gpu_memory_utilization=args.gpu_mem, max_model_len=args.max_model_len, seed=0,
              tensor_parallel_size=args.tp, enable_lora=use_lora, max_lora_rank=args.lora_rank if use_lora else 16)
    tok = llm.get_tokenizer()
    demos = few_shot_demos(args.few_shot, args.mode) if args.few_shot else None
    prompts = [chat_prefix(tok, u, demos) for u in df.prompt_user]
    if demos:
        print("few-shot demos:", demos, flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    lora = LoRARequest("agg", 1, str(Path(args.adapter).expanduser())) if use_lora else None
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, lora_request=lora)
    dt = time.perf_counter() - t0
    df["raw"] = [o.outputs[0].text.strip() for o in outs]
    df["pred"] = [extract_reply(t) for t in df.raw] if args.cot else df.raw
    df["finish_reason"] = [o.outputs[0].finish_reason for o in outs]

    # multi-reference: all worker_answers of the same question in this split
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    refs = mic[mic.split_clean == args.split].groupby("qid").worker_answer.apply(lambda s: [x.strip() for x in s]).to_dict()
    scored = score_frame(df[["row_id", "qid", "pred", "target", "finish_reason"]], refs)
    if args.cot:  # keep the full output (reasoning + reply) next to the scored reply
        scored = scored.merge(df[["row_id", "raw"]], on="row_id", how="left")
    gdir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
    gdir.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(gdir / f"{args.tag}_{args.split}.parquet", index=False)
    res = {"args": vars(args), "few_shot_demos": demos, "rows": len(df), "questions": int(df.qid.nunique()), "seconds": round(dt, 1),
           "truncated_rate": float((df.finish_reason == "length").mean()),
           "pred_words_median": float(df.pred.str.split().str.len().median()),
           "target_words_median": float(df.target.str.split().str.len().median()),
           "reply_marker_missing_rate": float((~df.raw.str.contains(REPLY_MARK, regex=False)).mean()) if args.cot else None,
           "raw_words_median": float(df.raw.str.split().str.len().median()),
           "rouge": summarize(scored)}
    (gdir / f"{args.tag}_{args.split}.json").write_text(json.dumps(res, indent=2))
    r = res["rouge"]
    print(f"[{args.tag}/{args.split}] {res['rows']:,} rows | R1 {r['rouge1']['mean_rows']:.4f} R2 {r['rouge2']['mean_rows']:.4f} "
          f"RL {r['rougeL']['mean_rows']:.4f} RLsum {r['rougeLsum']['mean_rows']:.4f} | RL-multi {r['rougeL_multi']['mean_rows']:.4f} "
          f"| pred words {res['pred_words_median']:.0f} (target {res['target_words_median']:.0f}) | trunc {res['truncated_rate']:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
