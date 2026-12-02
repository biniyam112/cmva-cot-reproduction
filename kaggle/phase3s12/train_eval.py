"""Kaggle job — Phase 3, aggregator seeds 1 and 2 (for the 3-seed analysis).
Recipe identical to cmva-phase3-s0 except --seed: full data, fp16 on 2x T4, data-seed 0, agents round 0.
  train  GPU0: cmva_s1 -> B3_s1 -> B4_s1        GPU1: cmva_s2 -> B3_s2 -> B4_s2
  eval   dev generation (vLLM greedy) for CMVA-GS, B5 (shuffled profile), profile removed, B4, B3 per seed
  judges 5 half-B judges (fp16) score every generation + the worker_answer reference.
The test split is not touched. Evaluation steps are non-fatal, so trained adapters are always kept."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, MODELS, PY = "/kaggle/working", "/tmp/repo", "/tmp/models", sys.executable
SEEDS = (1, 2)
os.makedirs(f"{W}/logs", exist_ok=True)


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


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
assert os.path.exists(f"{REPO}/data/generated/agents_bon_n8_r0.parquet"), "agents file missing"
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True)
assert st, "judges (dataset cmva-models) not found"
mroot = os.path.dirname(st[0])
for f in glob.glob(f"{mroot}/judge_*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
        os.symlink(f, f"{MODELS}/{ck}/{fn}")
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 rouge-score")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
sh(f"{PY} -c \"import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, "
   f"'peft', peft.__version__, torch.cuda.device_count(), 'GPUs')\"")


def common(seed):
    return (f"--epochs 1 --lr 2e-4 --eval-every 250 --dev-rows 2000 --grad-ckpt --micro-tokens 4800 --dtype fp16 "
            f"--seed {seed} --data-seed 0")


def train_cmd(mode, tag, seed):
    return (f"cd {REPO} && {PY} -I -m cmva.aggregator.train_sft --mode {mode} {common(seed)} --out {W}/agg/{tag} "
            f"> {W}/logs/train_{tag}.log 2>&1")


# ---------- train: one seed per GPU (a failed run does not block the next one in its chain)
chains = {g: [("cmva", f"cmva_s{s}", s), ("no_agents", f"B3_no_agents_s{s}", s), ("no_profile", f"B4_no_profile_s{s}", s)]
          for g, s in enumerate(SEEDS)}
t0 = time.time(); procs = []
for gpu, runs in chains.items():
    procs.append(subprocess.Popen("; ".join(train_cmd(*r) for r in runs), shell=True, executable="/bin/bash",
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CMVA_GPU_FRACTION="0.92",
                                           PYTHONUNBUFFERED="1")))
for p in procs:
    p.wait()
print(f"training finished in {(time.time() - t0) / 60:.0f} min", flush=True)
trained = {}
for runs in chains.values():
    for m, t, s in runs:
        f = f"{W}/agg/{t}/train_info.json"
        trained[t] = json.load(open(f)) if os.path.exists(f) else None
        print(t, "OK" if trained[t] else "FAILED", (trained[t] or {}).get("best_dev_loss"), flush=True)
        if not trained[t]:
            print(open(f"{W}/logs/train_{t}.log").read()[-2000:], flush=True)

# ---------- eval: vLLM (upgrades torch; training is done) + dev generation, one seed per GPU
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2", check=False)
A = lambda t: f"{W}/agg/{t}/adapter_best"  # noqa: E731
jobs = {g: [("cmva", A(f"cmva_s{s}"), f"cmva_s{s}"),
            ("shuffled_profile", A(f"cmva_s{s}"), f"B5_cmva_shuffled_profile_s{s}"),
            ("no_profile", A(f"cmva_s{s}"), f"cmva_profile_removed_at_inference_s{s}"),
            ("no_profile", A(f"B4_no_profile_s{s}"), f"B4_no_profile_s{s}"),
            ("no_agents", A(f"B3_no_agents_s{s}"), f"B3_no_agents_s{s}")] for g, s in enumerate(SEEDS)}


def gen_cmd(mode, adapter, tag):
    if not os.path.isdir(adapter):
        return f"echo 'skip {tag}: adapter missing'"
    return (f"cd {REPO} && {PY} -I -m cmva.aggregator.generate --mode {mode} --adapter {adapter} --split dev "
            f"--dtype float16 --gpu-mem 0.85 --tag {tag} --out-dir {W}/gen > {W}/logs/gen_{tag}.log 2>&1")


t1 = time.time(); procs = []
for gpu, js in jobs.items():
    procs.append(subprocess.Popen("; ".join(gen_cmd(*j) for j in js), shell=True, executable="/bin/bash",
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")))
for p in procs:
    p.wait()
print(f"generation finished in {(time.time() - t1) / 60:.0f} min", flush=True)

summary = {"train": {t: (None if i is None else {"best_dev_loss": i["best_dev_loss"], "steps": i["steps"],
                                                 "minutes": i["minutes"], "fp16_skipped_steps": i.get("fp16_skipped_steps")})
                     for t, i in trained.items()}, "gen": {}}
for f in sorted(glob.glob(f"{W}/gen/*_dev.json")):
    r = json.load(open(f)); tag = os.path.basename(f)[:-9]
    summary["gen"][tag] = {k: r["rouge"][k]["mean_rows"] for k in r["rouge"]}
    summary["gen"][tag].update({"pred_words_median": r["pred_words_median"], "truncated_rate": r["truncated_rate"]})
    print(f"{tag:45s} RL {r['rouge']['rougeL']['mean_rows']:.4f}", flush=True)
json.dump(summary, open(f"{W}/phase3_s12_summary.json", "w"), indent=2)

# ---------- judges: 5 half-B judges over every generation + worker_answer, split across the 2 GPUs
n_gen = len(glob.glob(f"{W}/gen/*_dev.parquet"))
halves = ["judge_care_B_s50,judge_fairness_B_s51,judge_loyalty_B_s52", "judge_authority_B_s53,judge_sanctity_B_s54"]
t2 = time.time()
ps = [subprocess.Popen(f"cd {REPO} && {PY} -I -m cmva.eval.judge_align score --gen-dir {W}/gen --ckpt-root {MODELS} "
                       f"--judges {h} --out {W}/judge_scores --dtype fp16 > {W}/logs/judge_{g}.log 2>&1",
                       shell=True, executable="/bin/bash",
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1"))
      for g, h in enumerate(halves)] if n_gen else []
codes = [p.wait() for p in ps]
n = len(glob.glob(f"{W}/judge_scores/*.npy"))
print(f"judges finished in {(time.time() - t2) / 60:.0f} min; exit codes {codes}; score files {n} "
      f"(expected {(n_gen + 1) * 5})", flush=True)
for g in range(2):
    lf = f"{W}/logs/judge_{g}.log"
    if os.path.exists(lf) and codes and codes[g] != 0:
        print(open(lf).read()[-2000:], flush=True)
print("PHASE3_S12_DONE", flush=True)
