# 1. Are the value reward models value-specific?

**Question.** CMVA trains one reward model (RM) per moral foundation and builds one agent per RM. That design only makes sense if the RMs rank replies differently from each other.

**Setup.**
- **RMs.** DeBERTa-v3-base, one per foundation (care, fairness, loyalty, authority, sanctity), trained on Social-Chem-101 half A with the paper's labels.
- **Rounds.** Three independent training rounds, giving 15 RMs.
- **Candidates.** 8 Qwen3-0.6B replies (temperature 0.8, top-p 0.95, ≤ 64 tokens) for each of 2,000 dev questions.
- **Agreement.** Measured within each question: Spearman ρ between two RMs' rankings, and how often they pick the same best candidate.
- **Decision rule (fixed in advance).** The RMs count as non-specific if mean ρ ≥ 0.70 or mean pick agreement ≥ 0.50.

## Results

**Agreement between RMs of different values.** Mean over 3 rounds, with 95% CIs:

| ρ | pick agreement | distinct picks out of 5 |
|---:|---:|---:|
| **0.742** [0.736, 0.748] | **0.561** [0.550, 0.573] | 2.10 |

**Comparison with seed noise.** Spearman ρ between RMs from different training rounds. The diagonal is two seeds of the same value.

| | care | fairness | loyalty | authority | sanctity |
|---|---:|---:|---:|---:|---:|
| care | **0.808** | 0.730 | 0.794 | 0.737 | 0.706 |
| fairness | 0.730 | **0.779** | 0.779 | 0.744 | 0.699 |
| loyalty | 0.794 | 0.779 | **0.847** | 0.771 | 0.727 |
| authority | 0.737 | 0.744 | 0.771 | **0.770** | 0.744 |
| sanctity | 0.706 | 0.699 | 0.727 | 0.744 | **0.794** |

Different-value RMs agree **0.928** [0.924, 0.931] times as much as two seeds of the same value.

**Training-set size control.** With every RM retrained on the same number of rows (7,047), each RM is best on its own value's Social-Chem data in 4 of 5 cases. The margin is only 0.002–0.010 AUROC, and on chatbot candidates these RMs are even less distinct (ratio 0.970).

**Value-steered replies.** Do the RMs detect value content when it is clearly present? For each question, a generator writes a neutral reply and one steered toward each value. D[f][f] measures how much more RM f prefers its own value's steered reply than the other RMs do (within-question z-score, 3 seeds).

| RM | D[f][f], Qwen3-1.7B generator [95% CI] | recognised (all 3 seeds) | with Qwen3-0.6B generator |
|---|---|---|---|
| care | +0.021 [+0.014, +0.028] | yes | no |
| fairness | +0.038 [+0.032, +0.044] | yes | yes |
| loyalty | +0.104 [+0.097, +0.111] | yes | yes |
| authority | −0.019 [−0.026, −0.013] | **no** | no |
| sanctity | +0.047 [+0.039, +0.055] | yes | no |

Every RM scores *any* steered reply about 0.8 SD above the neutral reply. The value-specific part on top of that is 0.038 SD [0.035, 0.041], about 5% of the shared shift.

## Conclusion

- **Not value-specific in practice.** Both pre-set criteria are met: five RMs for five values rank chatbot replies almost as alike as two seeds of one RM.
- **Some value signal exists.** With a generator that follows the steer, four of the five RMs recognise their value. Authority does not.
- **A shared "sounds moral" signal dominates.** It is about 20 times larger than the value-specific one.
- **Consequence for CMVA.** Agents selected by these RMs will mostly agree with each other (see `02_agents.md`).

Data: `phase1a_seeds/summary.json` (Figure 4a of the paper).
