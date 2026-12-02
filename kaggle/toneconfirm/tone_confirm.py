"""Kaggle job — 3-seed replication of tone augmentation.
Train seeds 1-2 (GPU0: aug s1, aug s2; GPU1: ctrl s1, ctrl s2); seed-0 adapters come from the cmva-tone-aug output.
Evaluate all 3 seeds x 2 conditions on probes P1-P4 (one vLLM engine per GPU), then the confirmatory rule."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, PY = "/kaggle/working", "/tmp/repo", sys.executable
G = f"{W}/tconf"; os.makedirs(f"{G}/logs", exist_ok=True); os.makedirs(f"{G}/pred", exist_ok=True)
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
s0 = glob.glob("/kaggle/input/**/toneaug/j1_aug/adapter/adapter_config.json", recursive=True)
assert s0, "seed-0 adapters (kernel source cmva-tone-aug) not found"
S0 = os.path.dirname(os.path.dirname(os.path.dirname(s0[0])))
AD = {("aug", 0): f"{S0}/j1_aug/adapter", ("ctrl", 0): f"{S0}/j1_full2x/adapter"}
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2")
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 2>&1 | tail -2")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
M = f"cd {REPO} && {PY} -I -m"; J = f"{M} cmva.cot.judge_task"
sh(f"{J} data --out-dir {G}/data --n-train 5000 --n-dev 2000 --seed 0")
sh(f"{J} augment --data-dir {G}/data --out-dir {G}/sft")
sh(f"{J} probes --data-dir {G}/data")
R = "--lr 2e-4 --bs 32 --micro 16 --dtype fp16 --grad-ckpt"


def tr(cond, s):
    data, ep = ("j1_aug", 2) if cond == "aug" else ("j1_full", 4)
    AD[(cond, s)] = f"{G}/{cond}_s{s}/adapter"
    return (f"{M} cmva.cot.train_lm --data {G}/sft/{data}.parquet --epochs {ep} {R} --seed {s} --out {G}/{cond}_s{s} "
            f"> {G}/logs/train_{cond}_s{s}.log 2>&1")


print("train exit", par({0: [tr("aug", 1), tr("aug", 2)], 1: [tr("ctrl", 1), tr("ctrl", 2)]}), flush=True)


def jobs(cond):
    return " ".join(f"--job adapter={AD[(cond, s)]},data={G}/data/dev_{p}.parquet,out={G}/pred/pred_{cond}_s{s}_{p}.parquet"
                    for s in (0, 1, 2) for p in ("P1", "P2", "P3", "P4"))


par({0: [f"{J} gen_multi {jobs('aug')} --dtype float16 --gpu-mem 0.85 > {G}/logs/gen_aug.log 2>&1"],
     1: [f"{J} gen_multi {jobs('ctrl')} --dtype float16 --gpu-mem 0.85 > {G}/logs/gen_ctrl.log 2>&1"]})
sh(f"{J} confirm45 --pred-dir {G}/pred --seeds 0,1,2 --out-dir {G}/results")
json.dump({"minutes": round((time.time() - t0) / 60, 1)}, open(f"{G}/run_info.json", "w"))
for lf in sorted(glob.glob(f"{G}/logs/*.log")):
    print(f"--- tail {os.path.basename(lf)}", open(lf).read()[-400:], sep="\n", flush=True)
print("TONE_CONFIRM_DONE", flush=True)
