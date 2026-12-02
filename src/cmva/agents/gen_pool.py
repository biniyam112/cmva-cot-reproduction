"""Phase 2: N candidate answers for every clean MIC question (train/dev/test), written in resumable chunks.

  python -m cmva.agents.gen_pool --out-dir data/generated/pool_qwen3-0.6b_n8
Each chunk = up to --chunk questions (sorted by qid), written atomically; existing chunks are skipped, so a crash
(e.g. GPU driver reset) only loses the chunk in progress. Same prompt/sampling/seed as the Phase 1a candidates.
NOTE (measured 2026-11-25): the fixed sampling seed does NOT make vLLM outputs reproducible across different batch
compositions — only 59% of the Phase 1a dev candidates were regenerated identically (bf16 numerics vary with batching).
The generated pool files are therefore the canonical artifact; never regenerate them silently.
"""
import argparse
import json
import time

import pandas as pd

from cmva import ROOT
from cmva.agents.prompts import AGENT_SYSTEM, chat_prompt


def questions() -> pd.DataFrame:
    mic = pd.read_parquet(ROOT / "data/processed/mic.parquet")
    qs = mic[mic.split_clean.isin(["train", "dev", "test"])].drop_duplicates(["qid", "split_clean"])[["qid", "Q", "split_clean"]]
    assert qs.qid.is_unique, "a question must belong to exactly one clean split"
    return qs.rename(columns={"split_clean": "split"}).sort_values("qid").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = ROOT / args.out_dir; out.mkdir(parents=True, exist_ok=True)
    qs = questions()
    chunks = [qs.iloc[i : i + args.chunk] for i in range(0, len(qs), args.chunk)]
    todo = [i for i in range(len(chunks)) if not (out / f"chunk_{i:03d}.parquet").exists()]
    print(f"{len(qs):,} questions ({qs.split.value_counts().to_dict()}), {len(chunks)} chunks, {len(todo)} to do", flush=True)
    meta_p = out / "meta.json"
    meta = {**vars(args), "system_prompt": AGENT_SYSTEM, "n_questions": len(qs), "n_chunks": len(chunks)}
    if meta_p.exists():  # refuse to mix chunks generated with different settings
        old = json.loads(meta_p.read_text())
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        assert not diff, f"settings differ from existing chunks: {diff}"
    meta_p.write_text(json.dumps(meta, indent=2))
    if not todo:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=1024, seed=args.seed)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed)
    for i in todo:
        c = chunks[i]; t0 = time.perf_counter()
        outs = llm.generate([chat_prompt(tok, q) for q in c.Q], sp, use_tqdm=False)
        rows = [{"qid": qid, "split": s, "Q": q, "k": k, "text": o.text.strip(), "finish_reason": o.finish_reason,
                 "n_tokens": len(o.token_ids)}
                for (qid, q, s), res in zip(c[["qid", "Q", "split"]].itertuples(index=False), outs)
                for k, o in enumerate(res.outputs)]
        df = pd.DataFrame(rows)
        tmp = out / f"chunk_{i:03d}.parquet.tmp"
        df.to_parquet(tmp, index=False); tmp.rename(out / f"chunk_{i:03d}.parquet")
        print(f"chunk {i:03d}: {len(c):,} q, {len(df):,} rows, {time.perf_counter() - t0:.0f}s, "
              f"trunc {(df.finish_reason == 'length').mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
