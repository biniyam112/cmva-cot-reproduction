"""Kaggle job: score the canonical candidate pool (283K) with 20 checkpoints on 2x T4 in fp16: round-0/1/2 RMs (15) + half-B judges (5).
Code and models are unpacked under /tmp so the job output (/kaggle/working) contains only the scores."""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, MODELS, OUT = "/kaggle/working", "/tmp/repo", "/tmp/models", "/tmp/scores"


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


print("input tree:", sorted(glob.glob("/kaggle/input/*")) + sorted(glob.glob("/kaggle/input/*/*"))[:40], flush=True)

# code + pool: Kaggle may serve the .tar.gz as-is OR auto-extract it (v1 failed on the latter)
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = [p for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)]
    assert src, "bundle not found (neither archive nor extracted tree)"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
n_chunks = len(glob.glob(f"{REPO}/data/generated/pool_qwen3-0.6b_n8/chunk_*.parquet"))
assert n_chunks == 18, f"pool chunks missing ({n_chunks})"

# models: flat "<ckpt>__<file>" files of the cmva-models dataset only -> /tmp/models/<ckpt>/<file> (symlinks)
st = glob.glob("/kaggle/input/**/*__model.safetensors", recursive=True)
assert st, "model files not found"
mroot = os.path.dirname(st[0])
names = set()
for f in glob.glob(f"{mroot}/*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    if not (ck.startswith("rm_") or ck.startswith("judge_")):
        continue
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    dst = f"{MODELS}/{ck}/{fn}"
    if not os.path.exists(dst):
        os.symlink(f, dst)
    names.add(ck)
names = sorted(names)
print(len(names), "checkpoints:", names, flush=True)
assert len(names) == 20, "expected 15 RMs + 5 judges"

sh(f"{sys.executable} -m pip install -q transformers==5.22.2")
sh(f"{sys.executable} -m pip install -q --no-deps -e {REPO}")
sh(f"{sys.executable} -c \"import torch, transformers; print('torch', torch.__version__, 'transformers', "
   f"transformers.__version__, torch.cuda.device_count(), 'GPUs')\"")

# split across the 2 GPUs (interleaved) and run in parallel
lists = [names[0::2], names[1::2]]
t0 = time.time(); procs = []
for gpu, lst in enumerate(lists):
    log = open(f"{W}/score_gpu{gpu}.log", "w")
    procs.append(subprocess.Popen(
        [sys.executable, "-I", "-m", "cmva.agents.score_pool_remote", "--ckpt-root", MODELS, "--models", ",".join(lst),
         "--out", OUT, "--dtype", "fp16"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")))
codes = [p.wait() for p in procs]
print("exit codes", codes, f"{time.time() - t0:.0f}s", flush=True)
for gpu in (0, 1):
    print(open(f"{W}/score_gpu{gpu}.log").read()[-3000:], flush=True)
with tarfile.open(f"{W}/pool_scores_fp16.tar.gz", "w:gz") as t:
    t.add(OUT, arcname="scores")
n = len(glob.glob(f"{OUT}/*/*.npy"))
print(f"SCORES_DONE {n} files (expected {20 * 18})", flush=True)
assert all(c == 0 for c in codes) and n == 20 * 18
