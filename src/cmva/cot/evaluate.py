"""H1 pilot evaluation.

  gen      python -m cmva.cot.evaluate gen --adapter DIR --max-tokens 256 --out .../pred_L3.parquet [--dtype float16]
  metrics  python -m cmva.cot.evaluate metrics --pred L0=... --pred L1_full=... --pred L1_matched=... --pred L3=...
                                               --pred L7=teacher_dev.parquet --out-dir DIR
Primary: macro-F1 over 5 values on dev. Decision: Δ = macroF1(L3) − macroF1(L1_matched), paired bootstrap over questions.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cmva import FOUNDATIONS
from cmva.cot.data import STUDENT_SYSTEM, STUDENT_USER, chat, parse_values, question_labels


def cmd_gen(args) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    dv = question_labels("dev")
    if args.max_questions:
        dv = dv.iloc[: args.max_questions]
    llm = LLM(model=args.model, dtype=args.dtype, gpu_memory_utilization=args.gpu_mem, max_model_len=1024, seed=0,
              enable_lora=True, max_lora_rank=32)
    tok = llm.get_tokenizer()
    outs = llm.generate([chat(tok, STUDENT_SYSTEM, STUDENT_USER.format(q=q)) for q in dv.Q],
                        SamplingParams(temperature=0.0, max_tokens=args.max_tokens),
                        lora_request=LoRARequest("s", 1, args.adapter))
    texts = [o.outputs[0].text.strip() for o in outs]
    parsed = [parse_values(t) for t in texts]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"qid": dv.qid, "text": texts, "y_hat": [list(p[0]) for p in parsed], "parsed": [p[1] for p in parsed],
                  "finish_reason": [o.outputs[0].finish_reason for o in outs]}).to_parquet(out, index=False)
    print(f"{out}: parse rate {np.mean([p[1] for p in parsed]):.3f}", flush=True)


def f1s(Y: np.ndarray, H: np.ndarray) -> np.ndarray:
    tp = (Y & H).sum(0); fp = ((1 - Y) & H).sum(0); fn = (Y & (1 - H)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(2 * tp / (2 * tp + fp + fn))


def cmd_metrics(args) -> None:
    from sklearn.metrics import roc_auc_score
    dv = question_labels("dev")
    raw = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        p = pd.read_parquet(path)
        if "k" in p.columns:  # teacher file (L7): greedy single sample
            p = p[p.k == 0]
        raw[name] = p.set_index("qid")
    if args.allow_subset:  # smoke tests only: restrict to questions every condition has
        common = set.intersection(*(set(p.index) for p in raw.values()))
        dv = dv[dv.qid.isin(common)].reset_index(drop=True)
    Y = np.stack(dv.y.to_numpy()).astype(int)
    preds = {}
    for name, p in raw.items():
        p = p.reindex(dv.qid)
        assert p.y_hat.notna().all(), f"{name}: missing dev questions"
        preds[name] = {"H": np.stack(p.y_hat.to_numpy()).astype(int), "parsed": p.parsed.to_numpy().astype(bool),
                       "P": np.stack(p.p.to_numpy()) if "p" in p.columns else None}
    res = {"questions": len(dv), "prevalence": dict(zip(FOUNDATIONS, Y.mean(0).round(3).tolist())), "conditions": {}}
    for name, d in preds.items():
        f = f1s(Y, d["H"])
        r = {"macro_f1": float(f.mean()), "per_value_f1": dict(zip(FOUNDATIONS, f.round(4).tolist())),
             "exact_match": float((Y == d["H"]).all(1).mean()), "hamming_acc": float((Y == d["H"]).mean()),
             "parse_rate": float(d["parsed"].mean()), "mean_predicted_values": float(d["H"].sum(1).mean())}
        if d["P"] is not None:
            r["auroc"] = dict(zip(FOUNDATIONS, [round(float(roc_auc_score(Y[:, i], d["P"][:, i])), 4) for i in range(5)]))
        res["conditions"][name] = r

    rng = np.random.default_rng(0); n = len(dv)
    def paired(a, b):
        da, db = preds[a]["H"], preds[b]["H"]
        diffs = []
        for _ in range(2000):
            i = rng.integers(0, n, n)
            diffs.append(f1s(Y[i], da[i]).mean() - f1s(Y[i], db[i]).mean())
        d = f1s(Y, da).mean() - f1s(Y, db).mean()
        return {"delta": float(d), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                "ci975": [float(np.percentile(diffs, 1.25)), float(np.percentile(diffs, 98.75))]}
    comps = [("L3", "L1_matched"), ("L3", "L1_full"), ("L3", "L0"), ("L1_full", "L0"), ("L7", "L3"),
             ("L3r", "L1_full"), ("L6r", "L1_full"), ("L3r", "L3"), ("L6r", "L0")]
    res["paired"] = {f"{a}-{b}": paired(a, b) for a, b in comps if a in preds and b in preds}
    v2 = [k for k in ("L3r-L1_full", "L6r-L1_full") if k in res["paired"]]
    if len(v2) == 2:  # pilot v2 rule, Bonferroni: 97.5% CIs
        ps = [res["paired"][k] for k in v2]
        go = any(p["delta"] >= 0.02 and p["ci975"][0] > 0 for p in ps)
        nogo = all(p["delta"] <= 0 for p in ps)
        res["decision_v2"] = {"rule": "GO iff some delta>=0.02 with 97.5% CI lower>0; NO-GO iff both deltas<=0",
                              "comparisons": dict(zip(v2, ps)), "verdict": "GO" if go else "NO-GO" if nogo else "INCONCLUSIVE"}
    p = res["paired"].get("L3-L1_matched")
    if p:
        dec = ("GO" if p["delta"] >= 0.02 and p["ci95"][0] > 0 else "NO-GO" if p["delta"] <= 0 else "INCONCLUSIVE")
        res["decision"] = {"rule": "GO iff delta>=0.02 and CI lower>0; NO-GO iff delta<=0; else INCONCLUSIVE",
                           "delta": p["delta"], "ci95": p["ci95"], "verdict": dec}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    L = [f"# H1 pilot — question → values at stake (dev, {n:,} questions)", ""]
    if "decision_v2" in res:
        d = res["decision_v2"]
        L += [f"**Pilot v2 decision: {d['verdict']}** — " + "; ".join(
            f"{k}: Δ {v['delta']:+.4f} (97.5% CI {v['ci975'][0]:+.4f} to {v['ci975'][1]:+.4f})"
            for k, v in d["comparisons"].items()), ""]
    if "decision" in res:
        d = res["decision"]
        L += [f"**Decision: {d['verdict']}** — Δ macro-F1 (L3 − L1-matched) = {d['delta']:+.4f} "
              f"(95% CI {d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f})", ""]
    L += ["| condition | macro-F1 | " + " | ".join(FOUNDATIONS) + " | exact | Hamming acc | parse | #values |",
          "|---|---:|" + "---:|" * 5 + "---:|---:|---:|---:|"]
    for name, r in res["conditions"].items():
        L.append(f"| {name} | **{r['macro_f1']:.4f}** | " + " | ".join(f"{r['per_value_f1'][f]:.3f}" for f in FOUNDATIONS)
                 + f" | {r['exact_match']:.3f} | {r['hamming_acc']:.3f} | {r['parse_rate']:.3f} | {r['mean_predicted_values']:.2f} |")
    L += ["", f"Gold: mean {Y.sum(1).mean():.2f} values per question; prevalence {res['prevalence']}", "",
          "| comparison | Δ macro-F1 | 95% CI |", "|---|---:|---|"]
    L += [f"| {k} | {v['delta']:+.4f} | {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f} |" for k, v in res["paired"].items()]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--adapter", required=True); g.add_argument("--out", required=True)
    g.add_argument("--model", default="Qwen/Qwen3-0.6B"); g.add_argument("--max-tokens", type=int, default=256)
    g.add_argument("--dtype", default="bfloat16"); g.add_argument("--gpu-mem", type=float, default=0.70)
    g.add_argument("--max-questions", type=int, default=0)
    m = sub.add_parser("metrics")
    m.add_argument("--pred", action="append", required=True); m.add_argument("--out-dir", required=True)
    m.add_argument("--allow-subset", action="store_true", help="smoke tests only")
    args = ap.parse_args()
    {"gen": cmd_gen, "metrics": cmd_metrics}[args.cmd](args)


if __name__ == "__main__":
    main()
