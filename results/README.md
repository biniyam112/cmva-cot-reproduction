# Results

This folder holds the results behind the report (`paper/main.tex`). There is one short report per question; each gives the setup, the numbers and the conclusion.

| # | question | answer |
|---|---|---|
| [1](01_reward_models.md) | Are the five value reward models value-specific? | **No.** Different-value models rank replies 93% as alike as two seeds of the same model. A shared "sounds moral" signal is about 20× larger than the value-specific one. |
| [2](02_agents.md) | How different are the five best-of-8 value agents? | **Barely.** 2.2 distinct answers out of 5 per question, and all five agree on 22% of questions. |
| [3](03_aggregator.md) | Does aggregating the agents help the fine-tuned model? | **No.** The paper's ROUGE gain reproduces (+0.06 to +0.13 ROUGE-L), but fine-tuning without the agents or without the profile matches it on test (±0.0015), over 3 seeds. |
| [4](04_evaluators.md) | Can learned value evaluators be trusted? | **Not across reply styles.** They reward long, moralizing replies, and one appended platitude fools all of them. Counterfactual tone augmentation removes the bias. |
| [5](05_consequence_cot.md) | Does reasoning about consequences help? | **No.** Across six settings, including inside the aggregator (−0.003 ROUGE-L), it never helped. |

[PAPER_COMPARISON.md](PAPER_COMPARISON.md) puts our numbers next to the paper's Table 1 and Figure 2.

**Statistics.**
- Confidence intervals are 95% cluster-bootstrap intervals over questions.
- Decision rules were fixed before each run.
- The MIC test split was used once, for the final evaluation. Other results are on dev.

**Data files** (inputs to `paper/make_figures.py`, written by the evaluation code in `src/cmva/eval/`):

| file | contents |
|---|---|
| `phase1a_seeds/summary.json` | reward-model agreement across values and seeds |
| `phase2/agents_summary.json` | agent diversity and selection gains |
| `phase3/three_seed.json`, `phase3/three_seed_test.json` | CMVA-GS vs. controls, dev and test |
| `phase3/test_baselines_with_llama.json` | every test condition: ROUGE, judge alignment, length |
| `human_eval/human_eval.json` | blind human check vs. LLM judge |
| `cot_ca/cot_ca.json` | consequence-CoT aggregator vs. CMVA-GS and controls |
