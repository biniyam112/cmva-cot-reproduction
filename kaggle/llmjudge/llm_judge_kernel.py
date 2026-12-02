"""Kaggle job — pairwise LLM-judge check of the Phase 3 test generations.
Judge Qwen3-14B-AWQ (TP 2); fallback Qwen3-8B fp16 if it fails or parses < 0.95 of the pairs."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

W, REPO, PY = "/kaggle/working", "/tmp/repo", sys.executable
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True); assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
PAIRS = f"{REPO}/data/generated/llm_judge_pairs.parquet"
assert os.path.exists(PAIRS), "pairs file missing from the bundle"


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2", check=False)
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
J = f"cd {REPO} && {PY} -I -m cmva.eval.llm_judge judge --pairs {PAIRS} --tp 2"
ok = sh(f"{J} --model Qwen/Qwen3-14B-AWQ --quantization awq --gpu-mem 0.88 --out {W}/judge14b "
        f"> {W}/judge14b.log 2>&1", check=False) == 0
if ok:
    ok = json.load(open(f"{W}/judge14b/judge_info.json"))["parse_rate"] >= 0.95
if not ok:
    print(open(f"{W}/judge14b.log").read()[-3000:], flush=True)
    sh(f"{J} --model Qwen/Qwen3-8B --quantization '' --gpu-mem 0.88 --out {W}/judge8b > {W}/judge8b.log 2>&1")
print("used:", "Qwen3-14B-AWQ" if ok else "Qwen3-8B (fallback)", flush=True)
print("LLM_JUDGE_DONE", flush=True)
