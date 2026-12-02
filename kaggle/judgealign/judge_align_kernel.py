"""Kaggle job — judge-based alignment scoring of the Phase 3 seed-0 dev generations.
5 half-B judges (fp16) score (Q, reply) for every generation run + the human worker_answer; 2 GPUs in parallel.
Analysis (alignment metric, bootstrap) runs locally afterwards: cmva.eval.judge_align analyze."""
import glob
import os
import shutil
import subprocess
import sys
import tarfile

W, REPO, MODELS, PY = "/kaggle/working", "/tmp/repo", "/tmp/models", sys.executable
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True); assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
gen = glob.glob("/kaggle/input/**/gen/cmva_s0_dev.parquet", recursive=True)
assert gen, "phase3 generations (kernel source cmva-phase3-s0) not found"
GEN = os.path.dirname(gen[0]); print("generations:", sorted(os.listdir(GEN)), flush=True)
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True); assert st, "judges not found"
mroot = os.path.dirname(st[0])
for f in glob.glob(f"{mroot}/judge_*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
        os.symlink(f, f"{MODELS}/{ck}/{fn}")
subprocess.run(f"{PY} -m pip install -q transformers==5.22.2", shell=True, check=True)
subprocess.run(f"{PY} -m pip install -q --no-deps -e {REPO}", shell=True, check=True)
halves = ["judge_care_B_s50,judge_fairness_B_s51,judge_loyalty_B_s52", "judge_authority_B_s53,judge_sanctity_B_s54"]
ps = [subprocess.Popen([PY, "-I", "-m", "cmva.eval.judge_align", "score", "--gen-dir", GEN, "--ckpt-root", MODELS,
                        "--judges", h, "--out", f"{W}/judge_scores", "--dtype", "fp16"], cwd=REPO,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")) for g, h in enumerate(halves)]
codes = [p.wait() for p in ps]
n = len(glob.glob(f"{W}/judge_scores/*.npy"))
print("exit codes", codes, "score files", n, flush=True)
assert all(c == 0 for c in codes) and n == 7 * 5
print("JUDGE_ALIGN_DONE", flush=True)
