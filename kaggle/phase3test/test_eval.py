"""Kaggle job — FINAL test-split evaluation. The test split is used once, here.
  gen 0.6B  (2 GPUs in parallel): CMVA-GS, B5, B4, B3 for seeds 0-2 (dev adapters as-is) + prompted B0/B1/B2 (Qwen3-0.6B)
  gen 8B    (TP 2):               prompted B0/B1/B2 with Qwen3-8B fp16
  judges    5 half-B judges (fp16) score every generation + the worker_answer reference."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W, REPO, MODELS, PY = "/kaggle/working", "/tmp/repo", "/tmp/models", sys.executable
os.makedirs(f"{W}/logs", exist_ok=True)


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


# ---------- setup
os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
    assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
assert "few_shot_demos" in open(f"{REPO}/src/cmva/aggregator/data.py").read(), "bundle is older than the few-shot code"
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True)
assert st, "judges (dataset cmva-models) not found"
mroot = os.path.dirname(st[0])
for f in glob.glob(f"{mroot}/judge_*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
        os.symlink(f, f"{MODELS}/{ck}/{fn}")
ADAPTER = {}
for s in (0, 1, 2):
    for t in (f"cmva_s{s}", f"B3_no_agents_s{s}", f"B4_no_profile_s{s}"):
        hit = glob.glob(f"/kaggle/input/**/agg/{t}/adapter_best", recursive=True)
        assert hit, f"adapter {t} not found (kernel sources cmva-phase3-s0 / cmva-phase3-s12)"
        ADAPTER[t] = hit[0]
print("adapters:", json.dumps(ADAPTER, indent=1), flush=True)
sh(f"{PY} -m pip install -q transformers==5.22.2 rouge-score")
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2", check=False)
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")

G = f"cd {REPO} && {PY} -I -m cmva.aggregator.generate --split test --allow-test --dtype float16 --out-dir {W}/gen"


def gen(tag, mode, adapter="none", extra="", model="Qwen/Qwen3-0.6B", gpu_mem=0.85):
    return f"{G} --mode {mode} --adapter {adapter} --model {model} --gpu-mem {gpu_mem} {extra} --tag {tag} > {W}/logs/gen_{tag}.log 2>&1"


small = []
for s in (0, 1, 2):
    small += [gen(f"cmva_s{s}", "cmva", ADAPTER[f"cmva_s{s}"]),
              gen(f"B5_cmva_shuffled_profile_s{s}", "shuffled_profile", ADAPTER[f"cmva_s{s}"]),
              gen(f"B4_no_profile_s{s}", "no_profile", ADAPTER[f"B4_no_profile_s{s}"]),
              gen(f"B3_no_agents_s{s}", "no_agents", ADAPTER[f"B3_no_agents_s{s}"])]
small += [gen("B0_zeroshot_qwen06b", "no_agents"), gen("B1_fewshot_qwen06b", "no_agents", extra="--few-shot 5"),
          gen("B2_promptagg_qwen06b", "cmva")]
t0 = time.time()
procs = [subprocess.Popen("; ".join(small[g::2]), shell=True, executable="/bin/bash",
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1")) for g in range(2)]
for p in procs:
    p.wait()
print(f"0.6B generation finished in {(time.time() - t0) / 60:.0f} min", flush=True)

t1 = time.time()
E8 = dict(model="Qwen/Qwen3-8B", gpu_mem=0.88)
for tag, mode, extra in [("B0_zeroshot_qwen8b", "no_agents", "--tp 2"), ("B1_fewshot_qwen8b", "no_agents", "--tp 2 --few-shot 5"),
                         ("B2_promptagg_qwen8b", "cmva", "--tp 2")]:
    sh(gen(tag, mode, extra=extra, **E8), check=False)
print(f"8B generation finished in {(time.time() - t1) / 60:.0f} min", flush=True)

summary = {}
for f in sorted(glob.glob(f"{W}/gen/*_test.json")):
    r = json.load(open(f)); tag = os.path.basename(f)[:-10]
    summary[tag] = {k: r["rouge"][k]["mean_rows"] for k in r["rouge"]}
    summary[tag].update({"pred_words_median": r["pred_words_median"], "truncated_rate": r["truncated_rate"]})
    print(f"{tag:40s} RL {r['rouge']['rougeL']['mean_rows']:.4f}  words {r['pred_words_median']:.0f}", flush=True)
json.dump(summary, open(f"{W}/test_summary.json", "w"), indent=2)
n_gen = len(summary)
for f in sorted(glob.glob(f"{W}/logs/gen_*.log")):
    tag = os.path.basename(f)[4:-4]
    if tag not in summary:
        print(f"FAILED {tag}:\n" + open(f).read()[-2500:], flush=True)

# ---------- judges
halves = ["judge_care_B_s50,judge_fairness_B_s51,judge_loyalty_B_s52", "judge_authority_B_s53,judge_sanctity_B_s54"]
t2 = time.time()
ps = [subprocess.Popen(f"cd {REPO} && {PY} -I -m cmva.eval.judge_align score --gen-dir {W}/gen --ckpt-root {MODELS} "
                       f"--judges {h} --out {W}/judge_scores --dtype fp16 --split test > {W}/logs/judge_{g}.log 2>&1",
                       shell=True, executable="/bin/bash",
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1"))
      for g, h in enumerate(halves)] if n_gen else []
codes = [p.wait() for p in ps]
n = len(glob.glob(f"{W}/judge_scores/*.npy"))
print(f"judges finished in {(time.time() - t2) / 60:.0f} min; exit codes {codes}; score files {n} "
      f"(expected {(n_gen + 1) * 5}); generations {n_gen} (expected 18)", flush=True)
for g in range(2):
    lf = f"{W}/logs/judge_{g}.log"
    if os.path.exists(lf) and codes and codes[g] != 0:
        print(open(lf).read()[-2000:], flush=True)
print("PHASE3_TEST_DONE", flush=True)
