"""Judge adequacy rule: judge dev AUROC within 0.03 of the matching RM
(= mean best dev AUROC of that foundation's 3 full-size RM seeds). Writes results/phase1_judge/adequacy.{json,md}.

  python -m cmva.reward.judge_adequacy
"""
import json
from pathlib import Path

import numpy as np

from cmva import FOUNDATIONS, ROOT

RM = Path("~/cmva/ckpt/phase1a").expanduser()
JUDGE = Path("~/cmva/ckpt/judge").expanduser()
MARGIN = 0.03


def info(p: Path) -> dict:
    return json.loads((p / "train_info.json").read_text())


def main() -> None:
    rows = {}
    for i, f in enumerate(FOUNDATIONS):
        rm = [info(RM / f"rm_{f}_A_s{i + 10 * r}")["best_dev_auroc"] for r in range(3)]
        j = info(JUDGE / f"judge_{f}_B_s{50 + i}")
        gap = float(np.mean(rm) - j["best_dev_auroc"])
        rows[f] = {"rm_seeds": rm, "rm_mean": float(np.mean(rm)), "judge": j["best_dev_auroc"], "gap": gap,
                   "adequate": gap <= MARGIN, "judge_train_rows": j["train_rows"], "judge_minutes": j["minutes"],
                   "judge_dev_ece": min(j["history"], key=lambda h: -h["auroc"])["ece"]}
    out = ROOT / "results/phase1_judge"; out.mkdir(parents=True, exist_ok=True)
    res = {"rule": f"judge AUROC >= mean RM AUROC - {MARGIN}", "all_adequate": all(r["adequate"] for r in rows.values()),
           "by_foundation": rows}
    (out / "adequacy.json").write_text(json.dumps(res, indent=2))
    L = ["# Judge adequacy (ModernBERT-base, Social-Chem half B)", "",
         f"Rule: judge dev AUROC within {MARGIN} of the mean of the 3 full-size RM seeds (DeBERTa-v3-base, half A).", "",
         "| foundation | RM seeds (mean) | judge | gap | adequate | judge train rows | judge ECE |", "|---|---|---:|---:|---|---:|---:|"]
    L += [f"| {f} | {' / '.join(f'{x:.4f}' for x in r['rm_seeds'])} ({r['rm_mean']:.4f}) | {r['judge']:.4f} | {r['gap']:+.4f} | "
          f"{'yes' if r['adequate'] else '**NO**'} | {r['judge_train_rows']:,} | {r['judge_dev_ece']:.3f} |" for f, r in rows.items()]
    L += ["", f"**All adequate: {'yes' if res['all_adequate'] else 'NO'}**"]
    (out / "adequacy.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
