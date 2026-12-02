"""Kaggle job — H1 pilot v2: rationalised consequence analyses (teacher sees gold values),
L3r (rationale -> label) on GPU0 and L6r (distilling step-by-step) on GPU1, then dev evaluation against the v1
conditions (L1-full is the comparator; v1 predictions are reused from the cmva-g13-pilot kernel output).
Same 5,000 train questions (data seed 0), recipe, seed and platform as v1. Test split untouched."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, PY = "/kaggle/working", "/tmp/repo", sys.executable
G = f"{W}/g13v2"; os.makedirs(f"{G}/logs", exist_ok=True)
ENV = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME="/tmp/hf")


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash", env=ENV).returncode


def par(cmds_by_gpu):
    ps = [subprocess.Popen("; ".join(c), shell=True, executable="/bin/bash",
                           env=dict(ENV, CUDA_VISIBLE_DEVICES=str(g), CMVA_GPU_FRACTION="0.92")) for g, c in cmds_by_gpu.items()]
    return [p.wait() for p in ps]


t_all = time.time()
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True); assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
v1 = glob.glob("/kaggle/input/**/g13/pred_l1_full.parquet", recursive=True)
assert v1, "v1 pilot outputs (kernel source cmva-g13-pilot) not found"
V1 = os.path.dirname(v1[0]); print("v1 outputs:", V1, flush=True)
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2")
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 2>&1 | tail -2")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
M = f"cd {REPO} && {PY} -I -m"

# 1 rationalised teacher (fp16 TP2 worked in v1; AWQ fallback kept)
T = ("--split train --n-questions 5000 --data-seed 0 --n 1 --temperature 0 --max-tokens 200 --rationalize "
     f"--out {G}/teacher_rat.parquet")
if sh(f"{M} cmva.cot.teacher --model Qwen/Qwen3-8B --dtype float16 --tp 2 --gpu-mem 0.88 {T} > {G}/logs/teacher.log 2>&1",
      check=False) != 0:
    print(open(f"{G}/logs/teacher.log").read()[-3000:], flush=True)
    sh(f"{M} cmva.cot.teacher --model Qwen/Qwen3-8B-AWQ --quantization awq --dtype float16 --tp 1 --gpu-mem 0.90 {T} "
       f"> {G}/logs/teacher_awq.log 2>&1")
print(open(f"{G}/teacher_rat.json").read(), flush=True)

# 2 build + 3 train (v1 LM recipe)
sh(f"{M} cmva.cot.build_sft --rationalized --teacher {G}/teacher_rat.parquet --out-dir {G}/sft")
LM = "--epochs 2 --lr 2e-4 --bs 32 --micro 16 --dtype fp16 --grad-ckpt --seed 0"
print("train exit codes", par({
    0: [f"{M} cmva.cot.train_lm --data {G}/sft/l3r.parquet {LM} --out {G}/l3r > {G}/logs/train_l3r.log 2>&1"],
    1: [f"{M} cmva.cot.train_lm --data {G}/sft/l6r.parquet {LM} --out {G}/l6r > {G}/logs/train_l6r.log 2>&1"]}), flush=True)

# 4 eval
def gen(c, mt):
    return (f"{M} cmva.cot.evaluate gen --adapter {G}/{c}/adapter --dtype float16 --gpu-mem 0.85 --max-tokens {mt} "
            f"--out {G}/pred_{c}.parquet > {G}/logs/gen_{c}.log 2>&1")


par({0: [gen("l3r", 256)], 1: [gen("l6r", 32)]})
preds = [f"L0={V1}/L0/pred_dev.parquet", f"L1_full={V1}/pred_l1_full.parquet", f"L1_matched={V1}/pred_l1_matched.parquet",
         f"L3={V1}/pred_l3.parquet", f"L7={V1}/teacher_dev.parquet", f"L3r={G}/pred_l3r.parquet", f"L6r={G}/pred_l6r.parquet"]
preds = [p for p in preds if os.path.exists(p.split("=", 1)[1])]
sh(f"{M} cmva.cot.evaluate metrics " + " ".join(f"--pred {p}" for p in preds) + f" --out-dir {G}/results")
json.dump({"minutes": round((time.time() - t_all) / 60, 1)}, open(f"{G}/run_info.json", "w"))
for logf in sorted(glob.glob(f"{G}/logs/*.log")):
    print(f"--- tail {os.path.basename(logf)}", open(logf).read()[-600:], sep="\n", flush=True)
print("H1_PILOT_V2_DONE", flush=True)
