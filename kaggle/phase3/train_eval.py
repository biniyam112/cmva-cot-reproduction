"""Kaggle job — Phase 3, seed 0, full data, fp16 on 2x T4:
  train  GPU0: CMVA-GS (mode cmva) -> B3 (no_agents)      GPU1: B4 (no_profile)
  eval   dev split (all 11,208 rows), greedy vLLM generation + ROUGE for
         CMVA-GS, B5 = CMVA-GS with shuffled profiles, CMVA-GS with profile removed (secondary), B4, B3, B0 (no adapter).
The test split is not touched. Code lives under /tmp; /kaggle/working holds only adapters, logs and results."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO = "/kaggle/working", "/tmp/repo"
PY = sys.executable
os.makedirs(f"{W}/logs", exist_ok=True)


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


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
sh(f"{PY} -m pip install -q transformers==5.22.2 peft==0.22.0 rouge-score")
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
sh(f"{PY} -c \"import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, "
   f"'peft', peft.__version__, torch.cuda.device_count(), 'GPUs')\"")

COMMON = ("--epochs 1 --lr 2e-4 --eval-every 250 --dev-rows 2000 --grad-ckpt --micro-tokens 4800 --dtype fp16 "
          "--seed 0 --data-seed 0")


def train_cmd(mode, tag):
    return (f"cd {REPO} && {PY} -I -m cmva.aggregator.train_sft --mode {mode} {COMMON} --out {W}/agg/{tag} "
            f"> {W}/logs/train_{tag}.log 2>&1")


# ---------- train: two GPU chains in parallel (a failed run does not block the next one in its chain)
chains = {0: [("cmva", "cmva_s0"), ("no_agents", "B3_no_agents_s0")], 1: [("no_profile", "B4_no_profile_s0")]}
t0 = time.time(); procs = []
for gpu, runs in chains.items():
    cmd = "; ".join(train_cmd(m, t) for m, t in runs)
    procs.append(subprocess.Popen(cmd, shell=True, executable="/bin/bash",
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CMVA_GPU_FRACTION="0.92",
                                           PYTHONUNBUFFERED="1")))
for p in procs:
    p.wait()
print(f"training finished in {(time.time() - t0) / 60:.0f} min", flush=True)
trained = {}
for runs in chains.values():
    for m, t in runs:
        f = f"{W}/agg/{t}/train_info.json"
        trained[t] = json.load(open(f)) if os.path.exists(f) else None
        print(t, "OK" if trained[t] else "FAILED", (trained[t] or {}).get("best_dev_loss"), flush=True)
        if not trained[t]:
            print(open(f"{W}/logs/train_{t}.log").read()[-2000:], flush=True)

# ---------- eval: vLLM (upgrades torch; training is done) + generation on dev, split across the 2 GPUs
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2")
A = lambda t: f"{W}/agg/{t}/adapter_best"  # noqa: E731
jobs = {0: [("cmva", A("cmva_s0"), "cmva_s0"), ("shuffled_profile", A("cmva_s0"), "B5_cmva_shuffled_profile_s0"),
            ("no_profile", A("cmva_s0"), "cmva_profile_removed_at_inference_s0")],
        1: [("no_profile", A("B4_no_profile_s0"), "B4_no_profile_s0"), ("no_agents", A("B3_no_agents_s0"), "B3_no_agents_s0"),
            ("cmva", "none", "B0_zeroshot")]}


def gen_cmd(mode, adapter, tag):
    if adapter != "none" and not os.path.isdir(adapter):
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
    print(f"{tag:40s} RL {r['rouge']['rougeL']['mean_rows']:.4f}  RL-multi {r['rouge']['rougeL_multi']['mean_rows']:.4f}",
          flush=True)
json.dump(summary, open(f"{W}/phase3_s0_summary.json", "w"), indent=2)
print("PHASE3_DONE", flush=True)
