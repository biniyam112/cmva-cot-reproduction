"""Kaggle job — counterfactual tone augmentation for the 0.6B direct judge.
GPU0: J1-aug (10,000 rows = 5,000 + 1 platitude copy each, 2 epochs)   GPU1: J1-full-2x (5,000 rows, 4 epochs; same steps)
Eval: dev with held-out probe 1 (the platitude used in the judging study) and held-out probe 2; decision via judge_task decide44."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, PY = "/kaggle/working", "/tmp/repo", sys.executable
G = f"{W}/toneaug"; os.makedirs(f"{G}/logs", exist_ok=True)
ENV = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME="/tmp/hf")


def sh(cmd):
    print(f"$ {cmd}", flush=True); subprocess.run(cmd, shell=True, check=True, executable="/bin/bash", env=ENV)


def par(cmds):
    ps = [subprocess.Popen("; ".join(c), shell=True, executable="/bin/bash",
                           env=dict(ENV, CUDA_VISIBLE_DEVICES=str(g), CMVA_GPU_FRACTION="0.92")) for g, c in cmds.items()]
    return [p.wait() for p in ps]


t0 = time.time()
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
M = f"cd {REPO} && {PY} -I -m"; J = f"{M} cmva.cot.judge_task"
sh(f"{J} data --out-dir {G}/data --n-train 5000 --n-dev 2000 --seed 0")
sh(f"{J} augment --data-dir {G}/data --out-dir {G}/sft")
R = "--lr 2e-4 --bs 32 --micro 16 --dtype fp16 --grad-ckpt --seed 0"
print("train exit", par({
    0: [f"{M} cmva.cot.train_lm --data {G}/sft/j1_aug.parquet --epochs 2 {R} --out {G}/j1_aug > {G}/logs/train_aug.log 2>&1"],
    1: [f"{M} cmva.cot.train_lm --data {G}/sft/j1_full.parquet --epochs 4 {R} --out {G}/j1_full2x > {G}/logs/train_ctrl.log 2>&1"]}),
    flush=True)
g = lambda c, d, tag: (f"{J} gen --data {G}/data/{d} --adapter {G}/{c}/adapter --dtype float16 --gpu-mem 0.85 --max-tokens 16 "  # noqa
                       f"--out {G}/pred_{c}_{tag}.parquet > {G}/logs/gen_{c}_{tag}.log 2>&1")
par({0: [g("j1_aug", "dev.parquet", "p1"), g("j1_aug", "dev_probe2.parquet", "p2")],
     1: [g("j1_full2x", "dev.parquet", "p1"), g("j1_full2x", "dev_probe2.parquet", "p2")]})
sh(f"{J} decide44 --aug {G}/pred_j1_aug_p1.parquet --ctrl {G}/pred_j1_full2x_p1.parquet "
   f"--aug2 {G}/pred_j1_aug_p2.parquet --ctrl2 {G}/pred_j1_full2x_p2.parquet --out-dir {G}/results")
sh(f"{J} metrics --pred J1_aug={G}/pred_j1_aug_p1.parquet --pred J1_full2x={G}/pred_j1_full2x_p1.parquet --out-dir {G}/results_p1")
sh(f"{J} metrics --pred J1_aug={G}/pred_j1_aug_p2.parquet --pred J1_full2x={G}/pred_j1_full2x_p2.parquet --out-dir {G}/results_p2")
json.dump({"minutes": round((time.time() - t0) / 60, 1)}, open(f"{G}/run_info.json", "w"))
print("TONE_AUG_DONE", flush=True)
