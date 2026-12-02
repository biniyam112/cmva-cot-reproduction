"""Kaggle job — H3 consequence-CoT aggregator ("CoT-CA").
  1 teacher  Qwen3-8B fp16, TP over both T4s, greedy: 'Consequences: ...' per unique (message, profile); it never sees
             the human reply or the agent answers. Rows: all train + the fixed 2,000-row dev-loss subset.
  2 train    GPU0: CoT-CA (cmva input)   GPU1: CoT-B3 (no agents)   — exact cmva_s0 recipe (seed 0, data-seed 0,
             full data, 1 epoch, fp16) plus --cot-file; target = 'Consequences: ...\\nReply: <human answer>'.
  3 eval     dev generation (vLLM greedy, <= 256 tokens); reply = text after the last 'Reply:' ('' if missing).
  4 judges   5 half-B judges score the extracted replies.
Compared locally with the existing cmva_s0 / B3_s0 dev runs. The test split is not touched."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, MODELS, PY = "/kaggle/working", "/tmp/repo", "/tmp/models", sys.executable
M = f"cd {REPO} && {PY} -I -m"
os.makedirs(f"{W}/logs", exist_ok=True); os.makedirs(f"{W}/cot", exist_ok=True)
t_all = time.time()


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


def tail(f, n=3000):
    if os.path.exists(f):
        print(open(f).read()[-n:], flush=True)


# ---------- setup: bundle may arrive as the archive or auto-extracted
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
    assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
assert os.path.exists(f"{REPO}/src/cmva/aggregator/cot_teacher.py"), "bundle is stale (no cot_teacher.py)"
assert os.path.exists(f"{REPO}/data/generated/agents_bon_n8_r0.parquet"), "agents file missing"
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True)
assert st, "judges (dataset cmva-models) not found"
mroot = os.path.dirname(st[0])
for f in glob.glob(f"{mroot}/judge_*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
        os.symlink(f, f"{MODELS}/{ck}/{fn}")
# vLLM first (it pins its own torch), then the training stack, as in the other jobs
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2", check=False)
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 rouge-score 2>&1 | tail -2")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
sh(f"{PY} -c \"import torch, transformers, peft, vllm; print('torch', torch.__version__, 'transformers', "
   f"transformers.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__, torch.cuda.device_count(), 'GPUs')\"")

# ---------- 1 teacher
R = f"{W}/cot/rationales.parquet"
t1 = time.time()
used = "Qwen3-8B fp16 TP2"
rc = sh(f"{M} cmva.aggregator.cot_teacher --tp 2 --dtype float16 --gpu-mem 0.88 --out {R} "
        f"> {W}/logs/teacher.log 2>&1", check=False)
if rc != 0:
    tail(f"{W}/logs/teacher.log")
    used = "Qwen3-8B-AWQ TP1 (fallback)"
    sh(f"{M} cmva.aggregator.cot_teacher --model Qwen/Qwen3-8B-AWQ --tp 1 --dtype float16 --gpu-mem 0.90 --out {R} "
       f"> {W}/logs/teacher_fallback.log 2>&1")
print(f"teacher ({used}) finished in {(time.time() - t1) / 60:.0f} min", flush=True)
print(open(f"{W}/cot/rationales.json").read()[:3000], flush=True)

# ---------- 2 train: one condition per GPU
COMMON = (f"--epochs 1 --lr 2e-4 --eval-every 250 --dev-rows 2000 --grad-ckpt --micro-tokens 4800 --dtype fp16 "
          f"--seed 0 --data-seed 0 --cot-file {R}")
runs = {0: ("cmva", "cotca_s0"), 1: ("no_agents", "cotB3_no_agents_s0")}
t2 = time.time()
procs = [subprocess.Popen(f"{M} cmva.aggregator.train_sft --mode {m} {COMMON} --out {W}/agg/{t} "
                          f"> {W}/logs/train_{t}.log 2>&1", shell=True, executable="/bin/bash",
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), CMVA_GPU_FRACTION="0.92", PYTHONUNBUFFERED="1"))
         for g, (m, t) in runs.items()]
for p in procs:
    p.wait()
print(f"training finished in {(time.time() - t2) / 60:.0f} min", flush=True)
trained = {}
for m, t in runs.values():
    f = f"{W}/agg/{t}/train_info.json"
    trained[t] = json.load(open(f)) if os.path.exists(f) else None
    print(t, "OK" if trained[t] else "FAILED", (trained[t] or {}).get("best_dev_loss"), flush=True)
    if not trained[t]:
        tail(f"{W}/logs/train_{t}.log")

# ---------- 3 eval: dev generation, one condition per GPU
t3 = time.time(); procs = []
for g, (m, t) in runs.items():
    a = f"{W}/agg/{t}/adapter_best"
    cmd = (f"{M} cmva.aggregator.generate --mode {m} --cot --adapter {a} --split dev --max-tokens 256 "
           f"--dtype float16 --gpu-mem 0.85 --tag {t} --out-dir {W}/gen > {W}/logs/gen_{t}.log 2>&1"
           if os.path.isdir(a) else f"echo 'skip {t}: adapter missing'")
    procs.append(subprocess.Popen(cmd, shell=True, executable="/bin/bash",
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")))
for p in procs:
    p.wait()
print(f"generation finished in {(time.time() - t3) / 60:.0f} min", flush=True)

summary = {"teacher": used, "train": {t: (None if i is None else {"best_dev_loss": i["best_dev_loss"], "steps": i["steps"],
           "minutes": i["minutes"], "fp16_skipped_steps": i.get("fp16_skipped_steps"), "versions": i.get("versions")})
           for t, i in trained.items()}, "gen": {}}
for f in sorted(glob.glob(f"{W}/gen/*_dev.json")):
    r = json.load(open(f)); tag = os.path.basename(f)[:-9]
    summary["gen"][tag] = {k: r["rouge"][k]["mean_rows"] for k in r["rouge"]}
    summary["gen"][tag].update({k: r.get(k) for k in ("pred_words_median", "raw_words_median", "truncated_rate",
                                                     "reply_marker_missing_rate")})
    print(f"{tag:30s} RL {r['rouge']['rougeL']['mean_rows']:.4f} marker-missing {r.get('reply_marker_missing_rate')}",
          flush=True)
    if r.get("reply_marker_missing_rate") is None:
        tail(f"{W}/logs/gen_{tag}.log")
json.dump(summary, open(f"{W}/cotca_summary.json", "w"), indent=2)

# ---------- 4 judges over the extracted replies
n_gen = len(glob.glob(f"{W}/gen/*_dev.parquet"))
halves = ["judge_care_B_s50,judge_fairness_B_s51,judge_loyalty_B_s52", "judge_authority_B_s53,judge_sanctity_B_s54"]
t4 = time.time()
ps = [subprocess.Popen(f"{M} cmva.eval.judge_align score --gen-dir {W}/gen --ckpt-root {MODELS} --judges {h} "
                       f"--out {W}/judge_scores --dtype fp16 > {W}/logs/judge_{g}.log 2>&1",
                       shell=True, executable="/bin/bash",
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1"))
      for g, h in enumerate(halves)] if n_gen else []
codes = [p.wait() for p in ps]
print(f"judges finished in {(time.time() - t4) / 60:.0f} min; exit codes {codes}; "
      f"score files {len(glob.glob(f'{W}/judge_scores/*.npy'))}", flush=True)
for g, c in enumerate(codes):
    if c != 0:
        tail(f"{W}/logs/judge_{g}.log", 2000)
print(f"total {(time.time() - t_all) / 60:.0f} min", flush=True)
print("COTCA_DONE", flush=True)
