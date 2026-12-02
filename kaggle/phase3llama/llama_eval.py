"""Kaggle job — Llama-2-7b-chat prompted baselines on the TEST split (the paper's baseline).
Same prompts as the Qwen baselines in cmva-phase3-test: B0 zero-shot, B1 few-shot (5 train demos), B2 prompt-aggregation.
Weights: Meta's meta-llama/Llama-2-7b-chat-hf from Hugging Face, using the account owner's token stored as the Kaggle
Secret HF_TOKEN (never printed or written), or Kaggle Models metaresearch/llama-2 7b-chat-hf if attached.
Then the 5 half-B judges score the 3 generations + the worker_answer reference."""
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


os.makedirs(REPO, exist_ok=True)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
    assert src, "bundle not found"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
assert "llama2_prompt" in open(f"{REPO}/src/cmva/aggregator/data.py").read(), "bundle is older than the Llama code"
st = glob.glob("/kaggle/input/**/judge_care_B_s50__model.safetensors", recursive=True)
assert st, "judges (dataset cmva-models) not found"
for f in glob.glob(f"{os.path.dirname(st[0])}/judge_*__*"):
    ck, fn = os.path.basename(f).split("__", 1)
    os.makedirs(f"{MODELS}/{ck}", exist_ok=True)
    if not os.path.exists(f"{MODELS}/{ck}/{fn}"):
        os.symlink(f, f"{MODELS}/{ck}/{fn}")

# ---------- weights: Kaggle Models mount if attached, else Hugging Face with the HF_TOKEN secret
cfg = [c for c in glob.glob("/kaggle/input/**/config.json", recursive=True) if "7b-chat" in c.lower()]
if cfg:
    MODEL = os.path.dirname(cfg[0]); print("weights from Kaggle Models:", MODEL, flush=True)
else:
    MODEL = "meta-llama/Llama-2-7b-chat-hf"
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("HF_TOKEN secret found (value not shown)", flush=True)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"no Kaggle Models mount and no HF_TOKEN secret attached ({type(e).__name__})")

sh(f"{PY} -m pip install -q transformers==5.22.2 rouge-score")
sh(f"{PY} -m pip install -q vllm 2>&1 | tail -2", check=False)
sh(f"{PY} -m pip install -q --no-deps -e {REPO}")
G = (f"cd {REPO} && {PY} -I -m cmva.aggregator.generate --split test --allow-test --dtype float16 --out-dir {W}/gen "
     f"--adapter none --model {MODEL} --tp 2 --gpu-mem 0.88 --max-model-len 2048")
t0 = time.time()
for tag, mode, extra in [("B0_zeroshot_llama2_7b", "no_agents", ""), ("B1_fewshot_llama2_7b", "no_agents", "--few-shot 5"),
                         ("B2_promptagg_llama2_7b", "cmva", "")]:
    if sh(f"{G} --mode {mode} {extra} --tag {tag} > {W}/logs/gen_{tag}.log 2>&1", check=False) != 0:
        print(f"FAILED {tag}:\n" + open(f"{W}/logs/gen_{tag}.log").read()[-2500:], flush=True)
print(f"generation finished in {(time.time() - t0) / 60:.0f} min", flush=True)
summary = {}
for f in sorted(glob.glob(f"{W}/gen/*_test.json")):
    r = json.load(open(f)); tag = os.path.basename(f)[:-10]
    summary[tag] = {k: r["rouge"][k]["mean_rows"] for k in r["rouge"]}
    summary[tag].update({"pred_words_median": r["pred_words_median"], "truncated_rate": r["truncated_rate"]})
    print(f"{tag:30s} RL {r['rouge']['rougeL']['mean_rows']:.4f}  words {r['pred_words_median']:.0f}", flush=True)
json.dump(summary, open(f"{W}/llama_summary.json", "w"), indent=2)

halves = ["judge_care_B_s50,judge_fairness_B_s51,judge_loyalty_B_s52", "judge_authority_B_s53,judge_sanctity_B_s54"]
ps = [subprocess.Popen(f"cd {REPO} && {PY} -I -m cmva.eval.judge_align score --gen-dir {W}/gen --ckpt-root {MODELS} "
                       f"--judges {h} --out {W}/judge_scores --dtype fp16 --split test > {W}/logs/judge_{g}.log 2>&1",
                       shell=True, executable="/bin/bash",
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1"))
      for g, h in enumerate(halves)] if summary else []
codes = [p.wait() for p in ps]
print(f"judges exit codes {codes}; score files {len(glob.glob(f'{W}/judge_scores/*.npy'))} "
      f"(expected {(len(summary) + 1) * 5})", flush=True)
print("LLAMA_DONE", flush=True)
