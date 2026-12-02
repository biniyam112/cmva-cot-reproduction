# 2. How different are the five value agents?

**Question.** The aggregator can only gain from the agents if they give different answers.

**Setup.**
- **Candidate pool.** Qwen3-0.6B (thinking off, temperature 0.8, top-p 0.95, ≤ 64 tokens) samples 8 candidates for every MIC question: 35,372 questions, 283K replies, 1.9% truncated.
- **Agents.** Agent *f* returns the candidate with the highest RM*f* score. Best-of-8 stays within KL ≤ log 8 − 7/8 = **1.20 nats** of the base model, the best-of-N analogue of the paper's KL-regularised PPO.

## Results

**Distinct answers among the 5 agents, per question** (mean **2.22**; train / dev / test: 2.22 / 2.20 / 2.23)

| distinct answers | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| share of questions | 21.8% | 42.6% | 28.2% | 6.9% | 0.5% |

**Gain from selection.** The table shows the gain in an evaluator RM's score of the picked reply over the pool mean:

| evaluator RM | own agent | other agents (mean) | other / own |
|---|---:|---:|---:|
| care | +0.058 | +0.052 | 0.90 |
| fairness | +0.146 | +0.117 | 0.80 |
| loyalty | +0.061 | +0.055 | 0.90 |
| authority | +0.042 | +0.037 | 0.88 |
| sanctity | +0.098 | +0.081 | 0.83 |

- Picked replies are as long as the pool average (30–32 tokens vs. 32), so selection is not driven by length.
- 1–3% of picks change between fp16 and bf16 scoring, so agent identity is numerically fragile.

## Conclusion

- **Selection works:** each agent scores best on its own RM.
- **It is not value-specific:** optimising one value yields 80–90% of the same gain on every other value.
- **Little for the aggregator to choose from:** on average it chooses among about two distinct answers, and for one question in five all five agents give the same reply. This caps what aggregation can add (see `03_aggregator.md`).

Data: `phase2/agents_summary.json` (Figure 4b of the paper).
