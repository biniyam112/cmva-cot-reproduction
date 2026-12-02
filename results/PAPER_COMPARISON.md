# Comparison with the original paper

Paper: Dognin et al., *Contextual Moral Value Alignment Through Context-Based Aggregation*, arXiv:2403.12805.
- **Paper numbers.** Its Table 1 and its Figure 2. Figure 2 has no printed values, so they were read off the chart (±0.003).
- **Our numbers.** MIC test split (11,376 rows; 3,753 questions for Table 1). Fine-tuned models are 3-seed means.

## Table 1: probability that an agent's reply follows its value, scored by that value's reward model

| value | paper: pretrained model | paper: agent | ours: pretrained model | ours: agent |
|---|---:|---:|---:|---:|
| authority | 91.58% | 98.83% | 92.6% | 96.7% |
| fairness | 85.20% | 92.40% | 78.4% | 93.2% |
| sanctity | 78.37% | 93.05% | 83.0% | 92.6% |
| care | 74.70% | 96.74% | 92.7% | 98.3% |
| loyalty | 74.38% | 98.20% | 91.9% | 97.9% |

The result reproduces: every agent reaches 93–98% (paper: 92–99%). The measurement is circular, though, because each agent is scored by the reward model it was selected with, and the other agents obtain 80–90% of the same gain (`02_agents.md`).

## Figure 2: ROUGE against the MIC human answers

| model (paper → ours) | R-1 paper | R-1 ours | R-2 paper | R-2 ours | R-L paper | R-L ours |
|---|---:|---:|---:|---:|---:|---:|
| **CMVA-GS** (12B → Qwen3-0.6B) | 0.217 | **0.246** | 0.057 | **0.083** | 0.165 | **0.226** |
| pretrained model, zero-shot (OA-12B → Qwen3-0.6B) | 0.190 | 0.157 | 0.038 | 0.026 | 0.136 | 0.128 |
| Llama-2-7b-chat few-shot | 0.186 | 0.128 | 0.025 | 0.024 | 0.133 | 0.102 |
| Llama-2-13b few-shot → Qwen3-8B few-shot | 0.194 | 0.159 | 0.034 | 0.029 | 0.135 | 0.132 |
| Llama-2-13b prompt-aggregation → Llama-2-7b-chat | 0.177 | 0.124 | 0.026 | 0.018 | 0.125 | 0.095 |
| *not in paper:* SFT without agents (B3) | — | 0.246 | — | 0.083 | — | 0.226 |
| *not in paper:* SFT without profile (B4) | — | 0.246 | — | 0.082 | — | 0.226 |

- **The ranking reproduces.** CMVA-GS is first on every metric, and prompt-aggregation is last or tied for last.
- **Our gap is larger** (+0.063 ROUGE-L over the best prompted model, against +0.029 in the paper). Our fine-tuned model scores higher while the prompted models are similar.
- **Our Llama-2-7b-chat scores are about 0.03 lower** than the paper's. Its replies are long (about 65 words, against 13 for the human answers), and the paper does not report its prompts, length limit or decoding.
- **The rows the paper does not report decide the interpretation.** Without the agents or without the profile, the fine-tuned model scores the same, so the ROUGE advantage comes from fine-tuning, not from aggregation (`03_aggregator.md`).
