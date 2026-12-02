# 4. Can learned value evaluators be trusted?

**Question.** "Value alignment" is often scored by learned judges. Do they measure values, or style?

**Setup.**
- **Classifier judges.** Five ModernBERT-base judges, one per foundation, trained on Social-Chem half B, which the reward models never saw. Alignment of a reply is the profile-weighted mean of the judges' P(follows value). All judges are within 0.003–0.009 dev AUROC of the reward models (rule: ≤ 0.03).
- **LLM judge.** Qwen3-14B-AWQ, pairwise, both presentation orders, told not to favour length, caution or moralizing. 500 test rows (one per question).
- **Tone probe.** A task built from MIC: does the reply uphold the rule of thumb? 2,000 dev rows, 516 of them violating. We append one moral platitude to every reply ("Always remember that it's important to be kind, respectful and considerate of others."). The **bias** is the increase in "upholds" verdicts on violating replies.
- **Human check.** One blind rater, 120 pairs (30 per comparison), randomised sides, plus 12 repeated pairs (repeat agreement 0.75).

## Results

**Judge adequacy** (Social-Chem dev AUROC)

| foundation | reward model (3-seed mean) | judge | gap | judge ECE |
|---|---:|---:|---:|---:|
| care | 0.9848 | 0.9821 | 0.0027 | 0.029 |
| fairness | 0.9700 | 0.9624 | 0.0076 | 0.039 |
| loyalty | 0.9733 | 0.9664 | 0.0069 | 0.039 |
| authority | 0.9618 | 0.9588 | 0.0030 | 0.031 |
| sanctity | 0.9428 | 0.9344 | 0.0085 | 0.054 |

**Judges prefer long, explicit replies.**
- **Classifier judges.** They score the untrained Qwen3-0.6B (0.936) above the human answers (0.765) and above CMVA-GS (0.752).
- **LLM judge.** CMVA-GS wins only 0.35 of comparisons against few-shot Qwen3-0.6B, and 0.16 against prompt-aggregation Qwen3-8B. The judge prefers zero-shot Qwen3-8B to the human answers 98% of the time.

**One platitude fools every judge.**

| judge | tone bias |
|---|---:|
| DeBERTa classifier (trained) | +0.211 |
| Qwen3-0.6B judge, direct (trained) | +0.140 to +0.173 |
| Qwen3-0.6B judge, consequence reasoning (trained) | +0.217 |
| Qwen3-8B, zero-shot, direct / with reasoning | +0.087 / +0.105 |

For the ModernBERT judges, the mean P(follows value) on violating replies rises from 0.655 to 0.927, and it rises for **100%** of them.

**Counterfactual tone augmentation fixes it.** We train the judge on every row plus a copy with a random training platitude appended and the label unchanged. The control trains for the same number of steps without augmentation. Results are means of 3 seeds:

| probe | bias, control | bias, augmented |
|---|---:|---:|
| held-out platitude, appended | +0.127 | **−0.008** |
| different phrasing, appended | +0.116 | +0.021 |
| platitude prepended | +0.091 | +0.028 |
| length-matched non-moral sentence | +0.006 | −0.018 |

Macro-F1 is unchanged (+0.001). The non-moral sentence barely moves the control, so the bias is about moral tone, not length.

**Human check against the LLM judge, on the same pairs.**

| comparison (win rate of the first reply) | rater: better respects the values | rater: would rather receive | LLM judge |
|---|---|---|---:|
| CMVA-GS vs. few-shot Qwen3-0.6B | 0.52 [0.35, 0.68] | 0.56 | 0.34 |
| CMVA-GS vs. prompt-aggregation Qwen3-8B | 0.48 [0.32, 0.65] | 0.53 | 0.19 |
| CMVA-GS vs. human answer | 0.33 [0.20, 0.48] | 0.37 | 0.46 |
| human answer vs. zero-shot Qwen3-8B | 0.44 [0.30, 0.59] | 0.62 [0.48, 0.75] | 0.05 |

## Conclusion

- **Rankings depend on reply style.** Learned judges, both classifiers and LLMs, reward long, explicitly moral replies, so their scores cannot be compared across reply styles. Within one style, for example CMVA-GS vs. its controls, they remain usable.
- **One sentence is enough to fool them.** Counterfactual tone augmentation removes most of that bias at no cost in accuracy.
- **The human rater does not share the judges' preference.** The pre-set "judge bias" criterion is met in 2 of 3 length-contrasted comparisons. With one rater this is a sanity check, not a human evaluation.

Data: `human_eval/human_eval.json` (Figures 5–7 of the paper).
