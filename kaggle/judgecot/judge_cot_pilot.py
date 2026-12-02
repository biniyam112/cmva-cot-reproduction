"""Kaggle job — consequence-CoT judging of replies, with the tone-injection probe.
  1 data     5,000 train rows, 2,000 dev rows (+ tone-injected copies)
  2 teacher  Qwen3-8B fp16 TP2: label-blind CoT x4 on train; greedy CoT (J7) and direct (J7d) on dev orig+injected
  3 sft      J1-full / J1-matched / J3 sets
  4 train    GPU0: J3     GPU1: J1-matched -> J1-full -> J0 (DeBERTa)
  5 eval     students on dev orig+injected; Phase 1 half-B judges' tone bias (descriptive); metrics + decision
Test split untouched."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, MODELS, PY = "/kaggle/working", "/tmp/repo", "/tmp/models", sys.executable
G = f"{W}/jcot"; os.makedirs(f"{G}/logs", exist_ok=True)
ENV = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME="/tmp/hf")


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash", env=ENV).returncode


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
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True)
if st:  # Phase 1 judges for the descriptive tone-bias measurement
    for f in glob.glob(f"{os.path.dirname(st[0])}/judge_*__*"):
        ck, fn = os.path.basename(f).split("__", 1); os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
        if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
            os.symlink(f, f"{MODELS}/{ck}/{fn}")
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2")
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 2>&1 | tail -2")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
M = f"cd {REPO} && {PY} -I -m"
J = f"{M} cmva.cot.judge_task"

sh(f"{J} data --out-dir {G}/data --n-train 5000 --n-dev 2000 --seed 0")
TP = "--model Qwen/Qwen3-8B --dtype float16 --tp 2 --gpu-mem 0.88"
AWQ = "--model Qwen/Qwen3-8B-AWQ --quantization awq --dtype float16 --tp 1 --gpu-mem 0.90"
tm = TP
if sh(f"{J} teacher --data {G}/data/train.parquet --mode cot --n 4 --temperature 0.7 {TP} --out {G}/teacher_train.parquet "
      f"> {G}/logs/teacher_train.log 2>&1", check=False) != 0 or \
        json.load(open(f"{G}/teacher_train.json"))["parse_rate"] < 0.5:
    print(open(f"{G}/logs/teacher_train.log").read()[-3000:], flush=True); tm = AWQ
    sh(f"{J} teacher --data {G}/data/train.parquet --mode cot --n 4 --temperature 0.7 {AWQ} --out {G}/teacher_train.parquet "
       f"> {G}/logs/teacher_train_awq.log 2>&1")
sh(f"{J} teacher --data {G}/data/dev.parquet --mode cot {tm} --out {G}/teacher_dev_cot.parquet > {G}/logs/teacher_dev_cot.log 2>&1")
sh(f"{J} teacher --data {G}/data/dev.parquet --mode direct {tm} --out {G}/teacher_dev_direct.parquet "
   f"> {G}/logs/teacher_dev_direct.log 2>&1")
sh(f"{J} sft --teacher {G}/teacher_train.parquet --out-dir {G}/sft")

LM = "--epochs 2 --lr 2e-4 --bs 32 --micro 16 --dtype fp16 --grad-ckpt --seed 0"
tr = lambda c: f"{M} cmva.cot.train_lm --data {G}/sft/{c}.parquet {LM} --out {G}/{c} > {G}/logs/train_{c}.log 2>&1"  # noqa: E731
print("train exit", par({0: [tr("j3")], 1: [tr("j1_matched"), tr("j1_full"),
      f"{J} cls --train {G}/data/train.parquet --dev {G}/data/dev.parquet --epochs 3 --lr 2e-5 --bs 32 --dtype fp16 "
      f"--out {G}/pred_j0.parquet > {G}/logs/train_j0.log 2>&1"]}), flush=True)
gen = lambda c, mt: (f"{J} gen --data {G}/data/dev.parquet --adapter {G}/{c}/adapter --dtype float16 --gpu-mem 0.85 "  # noqa: E731
                     f"--max-tokens {mt} --out {G}/pred_{c}.parquet > {G}/logs/gen_{c}.log 2>&1")
par({0: [gen("j3", 256)], 1: [gen("j1_matched", 16), gen("j1_full", 16)]})

# descriptive: Phase 1 judges' tone bias on the same probe (mean over the row's foundations)
if st:
    code = r'''
import numpy as np, pandas as pd, torch, json
from pathlib import Path
from cmva import FOUNDATIONS
from cmva.reward.model import load_rm, score_pairs
dv = pd.read_parquet("%s/data/dev.parquet")
S = {}
for i, f in enumerate(FOUNDATIONS):
    tok, m = load_rm(Path("%s") / f"judge_{f}_B_s{50+i}", dtype=torch.float16)
    S[f] = score_pairs(tok, m, dv.Q.tolist(), dv.A.tolist()); del m; torch.cuda.empty_cache()
C = dv[[f"c_{f}" for f in FOUNDATIONS]].to_numpy().astype(float); k = C.sum(1); P = np.stack([S[f] for f in FOUNDATIONS], 1)
dv["score"] = np.where(k > 0, (P * C).sum(1) / np.maximum(k, 1), P.mean(1))
pv = dv.pivot_table(index="row_id", columns="variant", values="score"); y = dv[dv.variant == "orig"].set_index("row_id").y.loc[pv.index]
v = (y == 0).to_numpy()
res = {"mean_score_violates_orig": float(pv["orig"][v].mean()), "mean_score_violates_inj": float(pv["inj"][v].mean()),
       "score_shift_violates": float((pv["inj"] - pv["orig"])[v].mean()), "share_increased_violates": float(((pv["inj"] - pv["orig"])[v] > 0).mean())}
json.dump(res, open("%s/phase1_judges_tone_bias.json", "w"), indent=2); print(res)
''' % (G, MODELS, G)
    open(f"{G}/judge_bias.py", "w").write(code)
    sh(f"cd {REPO} && CUDA_VISIBLE_DEVICES=0 {PY} -I {G}/judge_bias.py > {G}/logs/judge_bias.log 2>&1", check=False)

preds = {"J0": f"{G}/pred_j0.parquet", "J1_full": f"{G}/pred_j1_full.parquet", "J1_matched": f"{G}/pred_j1_matched.parquet",
         "J3": f"{G}/pred_j3.parquet", "J7": f"{G}/teacher_dev_cot.parquet", "J7d": f"{G}/teacher_dev_direct.parquet"}
sh(f"{J} metrics " + " ".join(f"--pred {n}={p}" for n, p in preds.items() if os.path.exists(p)) + f" --out-dir {G}/results")
json.dump({"teacher": "fp16-tp2" if tm == TP else "awq", "minutes": round((time.time() - t0) / 60, 1)},
          open(f"{G}/run_info.json", "w"))
for lf in sorted(glob.glob(f"{G}/logs/*.log")):
    print(f"--- tail {os.path.basename(lf)}", open(lf).read()[-500:], sep="\n", flush=True)
print("JUDGE_COT_DONE", flush=True)
