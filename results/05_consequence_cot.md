# 5. Does reasoning about consequences help?

**Question.** Can a model handle moral values better if it first writes out the consequences of the situation for those values, and only then labels, judges or replies?

**Setup.**
- **Teacher.** Qwen3-8B writes the consequence rationales.
- **Student.** Qwen3-0.6B with LoRA, unless stated otherwise.
- **Comparison.** Each CoT model is compared with a matched model that answers directly.

**CoT inside the aggregator (CoT-CA).**
- **Rationales.** The teacher writes `Consequences: …` for each unique (message, moral profile) pair: 71,457 rationales, median 72 words. It sees only the message and the profile's value names and definitions. It never sees the human answer, so the training target cannot leak, and never sees the agent answers.
- **Training.** Same recipe, data order and seed as CMVA-GS (`03_aggregator.md`). The only change is the target, `Consequences: <rationale>\nReply: <human answer>`. A CoT version of B3 (no agents) is trained in the same job.
- **Scoring.** Greedy decoding, ≤ 256 tokens. Only the text after the last `Reply:` is scored, and a missing marker counts as an empty reply.
- **Decision rule (fixed in advance).** CoT-CA counts as a gain only if it beats CMVA-GS by ≥ +0.010 ROUGE-L with the CI excluding 0. That threshold is about ten times the seed-to-seed spread.

## Results

**CoT-CA (dev, 11,208 rows, seed 0)**

| run | ROUGE-L | judge alignment | output words (reply only) |
|---|---:|---:|---:|
| CMVA-GS | 0.2276 | 0.761 | 10 |
| B3, no agents | 0.2275 | 0.759 | 10 |
| **CoT-CA** | 0.2248 | 0.763 | 84 (10) |
| CoT-B3, no agents | 0.2243 | 0.761 | 83 (10) |

| comparison | Δ ROUGE-L [95% CI] | Δ judge alignment [95% CI] |
|---|---|---|
| CoT-CA − CMVA-GS | −0.0029 [−0.0048, −0.0008] | +0.0014 [−0.0035, +0.0061] |
| CoT-CA − CoT-B3 (do agents help with CoT?) | +0.0005 [−0.0011, +0.0020] | +0.0016 [−0.0018, +0.0051] |

The method ran as designed:
- the `Reply:` marker was present in 100% of outputs;
- 0.05% of outputs were truncated;
- the extracted replies have the same length as CMVA-GS's.

**CoT for labelling and judging** (dev, seed 0; matched direct model in brackets)

| task | metric | consequence CoT | direct |
|---|---|---:|---:|
| message → values at stake, label-blind rationales | macro-F1 | 0.618 | 0.640 |
| same, rationales written knowing the gold values | macro-F1 | 0.578 | 0.640 |
| same, rationale used only as an extra training target | macro-F1 | 0.643 | 0.640 |
| same, Qwen3-8B teacher, prompted | macro-F1 | 0.579 | 0.640 |
| does the reply uphold the rule? (0.6B judge) | macro-F1 | 0.692 | 0.771 |
| same, Qwen3-8B zero-shot | macro-F1 | 0.698 | 0.713 |

## Conclusion

- **CoT never helped.** Across six settings, consequence reasoning never improved results, and it often hurt with intervals excluding zero.
- **Inside the aggregator it is a small loss.** It costs 0.003 ROUGE-L and leaves judged alignment unchanged, and with CoT the agents still add nothing.
- **It also costs training time.** CoT-CA trains 1.7 times slower.
- **It increases a known bias.** When judging replies, reasoning makes the judge *more* swayed by an appended platitude (+0.217 vs. +0.140). For that failure, counterfactual training data works better (`04_evaluators.md`).

Data: `cot_ca/cot_ca.json` (Figure 8 of the paper).
