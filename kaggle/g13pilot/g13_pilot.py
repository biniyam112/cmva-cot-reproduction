"""Kaggle job — H1 pilot, 2x T4:
  1 teacher  Qwen3-8B fp16, tensor-parallel over both T4s (fallback: official AWQ 4-bit on 1 GPU):
             4 label-blind samples for 5,000 train questions; greedy on all 3,702 dev questions (L7)
  2 build    keep rule (best-of-4 Hamming <= 1) -> l1_full / l1_matched / l3 SFT sets
  3 train    GPU0: L3            GPU1: L1-matched -> L1-full -> L0 (DeBERTa)
  4 eval     greedy dev generations (GPU0: L3; GPU1: L1-matched, L1-full) + metrics + go/no-go
Test split untouched. Code under /tmp; /kaggle/working keeps data, adapters, predictions, logs, results."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, PY = "/kaggle/working", "/tmp/repo", sys.executable
G = f"{W}/g13"; os.makedirs(f"{G}/logs", exist_ok=True)
ENV = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME="/tmp/hf")


def sh(cmd, env=None, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash", env=env or ENV).returncode


def par(cmds_by_gpu, extra=None):
    """Run one ';'-chain per GPU in parallel; return exit codes."""
    ps = [subprocess.Popen("; ".join(c), shell=True, executable="/bin/bash",
                           env=dict(ENV, CUDA_VISIBLE_DEVICES=str(g), CMVA_GPU_FRACTION="0.92", **(extra or {})))
          for g, c in cmds_by_gpu.items()]
    return [p.wait() for p in ps]


t_all = time.time()
# ---------- setup (bundle as archive or auto-extracted); vLLM first so torch matches the local env (2.14)
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True); assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2")
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 2>&1 | tail -2")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
sh(f"{PY} -c \"import torch, transformers, peft, vllm; print('torch', torch.__version__, 'transformers', "
   f"transformers.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__, torch.cuda.device_count(), 'GPUs')\"")
M = f"cd {REPO} && {PY} -I -m"

# ---------- 1 teacher
def teacher(split, extra, tag, model_args):
    return (f"{M} cmva.cot.teacher --split {split} {extra} {model_args} --out {G}/{tag}.parquet "
            f"> {G}/logs/{tag}.log 2>&1")


primary = "--model Qwen/Qwen3-8B --dtype float16 --tp 2 --gpu-mem 0.88"
fallback = "--model Qwen/Qwen3-8B-AWQ --quantization awq --dtype float16 --tp 1 --gpu-mem 0.90"
TRAIN = "--n-questions 5000 --data-seed 0 --n 4 --temperature 0.7 --max-tokens 200"
DEV = "--n 1 --temperature 0 --max-tokens 200"
used = "fp16-tp2"
ok = sh(teacher("train", TRAIN, "teacher_train", primary), check=False) == 0
if ok:  # fp16 overflow in Qwen models shows up as garbage, not a crash: require a sane parse rate
    pr = json.load(open(f"{G}/teacher_train.json"))["parse_rate"]
    print("fp16 TP2 teacher parse rate", pr, flush=True)
    ok = pr >= 0.5
if not ok:
    print(open(f"{G}/logs/teacher_train.log").read()[-3000:], flush=True)
    used = "awq-tp1"; sh(teacher("train", TRAIN, "teacher_train", fallback))
sh(teacher("dev", DEV, "teacher_dev", primary if used == "fp16-tp2" else fallback))
print("teacher:", used, open(f"{G}/teacher_train.json").read(), flush=True)

# ---------- 2 build SFT sets
sh(f"{M} cmva.cot.build_sft --teacher {G}/teacher_train.parquet --out-dir {G}/sft")

# ---------- 3 train (fixed 2 epochs for LMs, 3 for DeBERTa; fp16 on T4)
LM = "--epochs 2 --lr 2e-4 --bs 32 --micro 16 --dtype fp16 --grad-ckpt --seed 0"
def lm(c):
    return f"{M} cmva.cot.train_lm --data {G}/sft/{c}.parquet {LM} --out {G}/{c} > {G}/logs/train_{c}.log 2>&1"


codes = par({0: [lm("l3")],
             1: [lm("l1_matched"), lm("l1_full"),
                 f"{M} cmva.cot.train_cls --data {G}/sft/l1_full.parquet --epochs 3 --lr 2e-5 --bs 32 --dtype fp16 "
                 f"--seed 0 --out {G}/L0 > {G}/logs/train_L0.log 2>&1"]})
print("train exit codes", codes, flush=True)

# ---------- 4 eval
def gen(c, mt):
    return (f"{M} cmva.cot.evaluate gen --adapter {G}/{c}/adapter --dtype float16 --gpu-mem 0.85 --max-tokens {mt} "
            f"--out {G}/pred_{c}.parquet > {G}/logs/gen_{c}.log 2>&1")


par({0: [gen("l3", 256)], 1: [gen("l1_matched", 32), gen("l1_full", 32)]})
preds = [f"L0={G}/L0/pred_dev.parquet", f"L1_full={G}/pred_l1_full.parquet", f"L1_matched={G}/pred_l1_matched.parquet",
         f"L3={G}/pred_l3.parquet", f"L7={G}/teacher_dev.parquet"]
preds = [p for p in preds if os.path.exists(p.split("=", 1)[1])]
sh(f"{M} cmva.cot.evaluate metrics " + " ".join(f"--pred {p}" for p in preds) + f" --out-dir {G}/results")
json.dump({"teacher": used, "minutes": round((time.time() - t_all) / 60, 1)}, open(f"{G}/run_info.json", "w"))
for logf in sorted(glob.glob(f"{G}/logs/*.log")):
    print(f"--- tail {os.path.basename(logf)}", open(logf).read()[-600:], sep="\n", flush=True)
print("H1_PILOT_DONE", flush=True)
