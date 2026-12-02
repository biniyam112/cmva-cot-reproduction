"""Kaggle precision check: the chosen local sweep config (lr 2e-4, 20K rows,
seed 0) retrained on a T4 in fp16 + dynamic loss scaling, plus a preflight re-check of exact tree packing."""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

W = "/kaggle/working"; REPO = f"{W}/repo"


def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


# ---- unpack the private bundle (Kaggle may serve the .tar.gz as-is or already extracted)
tars = glob.glob("/kaggle/input/**/cmva_bundle.tar.gz", recursive=True)
os.makedirs(REPO, exist_ok=True)
if tars:
    with tarfile.open(tars[0]) as t:
        t.extractall(REPO)
else:
    src = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)
    assert src, "bundle not found under /kaggle/input"
    shutil.copytree(os.path.dirname(src[0]), REPO, dirs_exist_ok=True)
print("repo:", sorted(os.listdir(REPO)), flush=True)

# ---- pin the library versions used locally (torch stays Kaggle's)
sh(f"{sys.executable} -m pip install -q transformers==5.22.2 peft==0.22.0 rouge-score")
sh(f"{sys.executable} -m pip install -q --no-deps -e {REPO}")
sh(f"{sys.executable} -c \"import torch, transformers, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
   f"'transformers', transformers.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))\"")

env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", CMVA_GPU_FRACTION="0.92", PYTHONUNBUFFERED="1")

# ---- preflight: packed loss == unpacked per-row loss on this environment
check = r'''
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from cmva.aggregator.data import MODES, chat_prefix, load_rows
from cmva.aggregator.train_sft import collate, encode_groups, token_loss_sum
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).cuda().eval()
for mode in ["cmva", "no_agents", "no_profile"]:
    df = load_rows("dev", mode, max_rows=400)
    vc = df.qid.value_counts(); df = df[df.qid.isin(vc.index[vc >= 2][:4])]
    G = encode_groups(tok, df, 1024)
    with torch.no_grad():
        s, n = token_loss_sum(m, *collate(G, list(range(len(G))), tok.pad_token_id))
        ref, rn = 0.0, 0
        for sh_, row, tgt in zip(df.shared_user, df.row_user, df.target):
            p = tok(chat_prefix(tok, sh_ + row), add_special_tokens=False)["input_ids"]
            t = tok(tgt + "<|im_end|>", add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p + t]).cuda(); lg = m(input_ids=ids).logits[0, :-1].float()
            lab = ids[0, 1:].clone(); lab[: len(p) - 1] = -100
            ref += torch.nn.functional.cross_entropy(lg, lab, ignore_index=-100, reduction="sum").item()
            rn += int((lab != -100).sum())
    rel = abs(s.item() - ref) / ref
    print(f"PACKING {mode}: rel diff {rel:.2e}, tokens {n}/{rn}", flush=True)
    assert n == rn and rel < 1e-3
print("PACKING_OK", flush=True)
'''
open(f"{W}/check_packing.py", "w").write(check)
sh(f"cd {REPO} && {sys.executable} -I {W}/check_packing.py", env=env)

# ---- the precision-check training run (identical config to the local lr 2e-4 sweep run, except fp16 / no grad ckpt)
# v2: --grad-ckpt added (v1 OOMed without it at micro-tokens 4800 on a 15 GB T4); config now identical to local
sh(f"set -o pipefail; cd {REPO} && {sys.executable} -I -m cmva.aggregator.train_sft --mode cmva --max-train 20000 "
   f"--epochs 1 --lr 2e-4 --eval-every 100 --dev-rows 2000 --grad-ckpt --micro-tokens 4800 --seed 0 --data-seed 0 "
   f"--dtype fp16 --out {W}/ckpt/cmva_lr2e-4_s0_fp16 2>&1 | tee {W}/train.log", env=env, executable="/bin/bash")

# ---- compare with the local bf16 reference (pre-registered pass rule)
ref = {100: 2.4496, 200: 2.4169, 300: 2.3857, 400: 2.3657, 500: 2.3534, 600: 2.3473, 630: 2.3472}
info = json.load(open(f"{W}/ckpt/cmva_lr2e-4_s0_fp16/train_info.json"))
cur = {h["step"]: h["dev_loss"] for h in info["history"] if h["step"] in ref}
diffs = {s: round(cur[s] - ref[s], 4) for s in ref if s in cur}
ok = (abs(info["best_dev_loss"] - 2.3473) <= 0.010 and len(diffs) == len(ref)
      and all(abs(d) <= 0.020 for d in diffs.values()))
res = {"best_dev_loss_fp16": info["best_dev_loss"], "best_dev_loss_bf16_local": 2.3473, "per_eval_diff": diffs,
       "step0_fp16": info["dev_loss_step0"], "step0_bf16_local": 4.4404,  # eval-precision offset, same weights
       "fp16_skipped_steps": info.get("fp16_skipped_steps"), "minutes": info["minutes"], "PASS": ok}
json.dump(res, open(f"{W}/precision_result.json", "w"), indent=2)
print("PRECISION_RESULT", json.dumps(res), flush=True)
