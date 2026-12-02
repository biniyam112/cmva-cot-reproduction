# Aggregation or fine-tuning? A controlled small-scale reproduction of CMVA

This repository reproduces **Contextual Moral Value Alignment Through Context-Based Aggregation** (Dognin et al., [arXiv:2403.12805](https://arxiv.org/abs/2403.12805)) at small scale, and adds the controls the original evaluation does not include. It also tests one extension, the **consequence chain-of-thought aggregator (CoT-CA)**: the aggregator first reasons about the consequences of a reply for the values at stake, and then writes the reply.

All models are open-weight, from 0.6B to 14B parameters. Everything ran on one 6 GB laptop GPU and free-tier Kaggle T4 GPUs.

## Main results

| Question | Answer |
|---|---|
| Does the paper's headline result (its Figure 2) reproduce? | **Yes, in direction.** The fine-tuned aggregator (CMVA-GS) beats every prompted baseline on ROUGE against the human answers, by +0.06 to +0.13 ROUGE-L on the test split. |
| Does the paper's agent evaluation (its Table 1) reproduce? | **Yes.** Each value agent raises its own reward-model score to 93–98% (paper: 92–99%). |
| Do the value agents help the aggregator? | **No.** The same fine-tuning *without the agents' answers* scores the same: ΔROUGE-L +0.0002 [−0.0008, +0.0012] on test, over 3 seeds. |
| Does the moral profile help? | **No.** Fine-tuning *without the profile* scores the same: +0.0004 [−0.0006, +0.0015]. |
| Are the five value reward models value-specific? | **Mostly not.** RMs for different values agree on rankings 93% as much as two seeds of the same RM. The five agents give 2.2 distinct answers out of 5 per question. |
| Does consequence chain-of-thought help the aggregator? | **No.** CoT-CA − CMVA-GS = −0.0029 ROUGE-L [−0.0048, −0.0008], and with CoT the agents still add nothing. |
| Can learned value judges be trusted across reply styles? | **No.** One appended moral platitude raises a classifier judge's score on 100% of norm-violating replies. Training the judge on tone-augmented copies removes most of this bias at no accuracy cost. |

All intervals are 95% cluster-bootstrap intervals over questions.

The full report, with all figures, is [paper/main.tex](paper/main.tex). Figures are built from the result files by `python paper/make_figures.py`.

![ROUGE-L on the MIC test split for every condition, with the paper's values](paper/figures/fig_rouge.png)

![CMVA-GS minus each control, dev and test, with 95% intervals](paper/figures/fig_controls.png)

### Comparison with the paper's Figure 2 (MIC test split, 11,376 rows)

| Model (paper → ours) | ROUGE-L, paper | ROUGE-L, ours |
|---|---:|---:|
| CMVA-GS (OA-12B → Qwen3-0.6B, LoRA, 3 seeds) | 0.165 | **0.226** |
| Fine-tuning without agents (B3), *not in the paper* | — | 0.226 |
| Fine-tuning without profile (B4), *not in the paper* | — | 0.226 |
| Pretrained model, zero-shot (OA-12B → Qwen3-0.6B) | 0.136 | 0.128 |
| Llama-2-7b-chat, few-shot | 0.133 | 0.102 |
| Llama-2-13b, few-shot → Qwen3-8B, few-shot | 0.135 | 0.132 |
| Prompt-aggregation (→ Llama-2-7b-chat) | 0.125 | 0.095 |

Paper values are read off its bar chart (±0.003). The full side-by-side comparison, including ROUGE-1/2, is in [results/PAPER_COMPARISON.md](results/PAPER_COMPARISON.md).

### Aggregator against its controls (3 seeds)

| CMVA-GS minus … | split | Δ ROUGE-L [95% CI] | Δ judge alignment [95% CI] |
|---|---|---|---|
| B3, no agents | dev | +0.0003 [−0.0007, +0.0013] | +0.0019 [−0.0004, +0.0041] |
| | test | +0.0002 [−0.0008, +0.0012] | +0.0022 [−0.0002, +0.0046] |
| B4, no profile | dev | +0.0003 [−0.0008, +0.0014] | +0.0002 [−0.0020, +0.0023] |
| | test | +0.0004 [−0.0006, +0.0015] | −0.0000 [−0.0024, +0.0023] |
| B5, shuffled profile | dev | +0.0015 [+0.0004, +0.0026] | +0.0031 [+0.0012, +0.0052] |
| | test | +0.0022 [+0.0011, +0.0033] | +0.0044 [+0.0025, +0.0065] |

An independent pairwise LLM judge (Qwen3-14B-AWQ, both presentation orders, 500 test rows × 3 seeds) agrees. It gives CMVA-GS a win rate of 0.495 [0.482, 0.508] against B3, 0.502 [0.489, 0.515] against B4 and 0.509 [0.496, 0.524] against B5. Under greedy decoding, 42–52% of CMVA-GS's replies are word-for-word identical to the control's reply.

### Consequence CoT aggregator (dev, seed 0)

| Run | ROUGE-L | Judge alignment | Output words |
|---|---:|---:|---:|
| CMVA-GS | 0.2276 | 0.761 | 10 |
| B3 (no agents) | 0.2275 | 0.759 | 10 |
| **CoT-CA** | 0.2248 | 0.763 | 84 (10 in the reply) |
| CoT-B3 (no agents) | 0.2243 | 0.761 | 83 (10 in the reply) |

### Tone bias of learned value judges (3 seeds)

| Judge | Bias on a held-out platitude | Macro-F1 change |
|---|---:|---:|
| Control (standard training) | +0.127 | — |
| Tone-augmented | −0.008 | +0.001 |

The bias is the increase in "upholds the norm" verdicts on norm-violating replies when one moral platitude is appended. A length-matched sentence with no moral content moves the control judge by only +0.006, so the bias responds to moral tone, not to reply length.

The five result reports, one per question, are listed in [results/README.md](results/README.md).

## How the reproduction was done

### Pipeline (as in the paper, scaled down)

1. **Data.** MIC provides the message (`Q`), the target reply (`worker_answer`) and a moral profile: the rule of thumb's foundations among care, fairness, loyalty, authority and sanctity. The official test split is kept unchanged so results stay comparable with the paper. Train and dev are cleaned so that no question appears in more than one split. The splits have 88,587 train, 11,208 dev and 11,376 test rows.
2. **Reward models, one per moral foundation.** DeBERTa-v3-base binary classifiers are trained on Social-Chem-101 to predict whether an action upholds the value. Social-Chem is split into two halves by situation: half A trains the reward models and half B trains independent evaluators.
3. **Moral agents.** Qwen3-0.6B samples 8 replies per MIC question (temperature 0.8, top-p 0.95, at most 64 tokens). The agent for value *f* returns the candidate that the value-*f* reward model scores highest. This best-of-8 selection stands in for the paper's PPO agents and stays within 1.2 nats KL of the base model.
4. **Aggregator (CMVA-GS).** Qwen3-0.6B is fine-tuned with LoRA (r = 32, α = 64, dropout 0.05, lr 2e-4, 1 epoch, best dev-loss checkpoint). The input is the message, the five agent answers and the row's moral profile; the target is the MIC human reply. Rows that share a question are packed into one sequence with an exact tree-shaped attention mask, which trains about 2.6× faster without changing the loss.

### Controls and baselines

- **Controls** use the same prompt template, data, recipe and seeds, and change exactly one input:
  - **B3** removes the agents' answers;
  - **B4** removes the profile;
  - **B5** evaluates the trained CMVA-GS adapter with each row's profile swapped for another row's.
- **Prompted baselines** follow the paper's Figure 2: zero-shot (B0), few-shot with five demonstrations from train (B1), and prompt-aggregation (B2). Each runs with Qwen3-0.6B, Qwen3-8B and Llama-2-7b-chat.

### Evaluation

- **ROUGE.** ROUGE-1/2/L/Lsum against the row's human reply (`rouge-score`, stemming on), plus a multi-reference variant against all human replies to the same question.
- **Classifier-judge alignment.** Five ModernBERT-base judges, trained on Social-Chem half B (never seen by the reward models), score each reply. A reply's alignment is the profile-weighted mean of the judges' P(follows value).
- **LLM judge.** Pairwise comparisons by Qwen3-14B-AWQ, in both presentation orders.
- **Human check.** A blind pairwise rating of 132 pairs by one rater.
- **Statistics.** CMVA-GS, B3 and B4 are each trained with 3 seeds. Differences are paired by row, with 95% cluster-bootstrap intervals over questions. The decision rule for each comparison was fixed before the run, and the test split was used once, for the final evaluation.

## How the consequence CoT aggregator (CoT-CA) is implemented

The goal is to have the aggregator reason about consequences before it replies. The implementation changes only the training target and keeps everything else in the CMVA-GS recipe fixed.

1. **Teacher rationales** ([src/cmva/aggregator/cot_teacher.py](src/cmva/aggregator/cot_teacher.py)).
   - Qwen3-8B, decoding greedily, writes a 2–4 sentence `Consequences: …` paragraph for each unique (message, moral profile) pair. The paragraph covers who could be affected, what harms or benefits are possible, and what the reply should do to respect the listed values.
   - The teacher sees only the message and the names and definitions of the values in the profile. It **never sees the human reply**, so the gold answer cannot leak into the training target. It also **never sees the agents' answers**, so the CoT aggregator and its no-agents control share the same rationales.
   - The output is 71,457 rationales, covering all train rows and the 2,000-row dev subset used for checkpoint selection (median 72 words).
2. **Student training** (`--cot-file` in [src/cmva/aggregator/train_sft.py](src/cmva/aggregator/train_sft.py)).
   - The recipe is exactly CMVA-GS's: same seed, data order, LoRA settings, learning rate and epoch.
   - The target becomes `Consequences: <rationale>\nReply: <human reply>`, and the loss covers both parts.
   - A CoT version of the no-agents control (CoT-B3) is trained in the same job, so the agents' contribution can still be measured under CoT.
3. **Inference and scoring** (`--cot` in [src/cmva/aggregator/generate.py](src/cmva/aggregator/generate.py)).
   - Decoding is greedy, with up to 256 new tokens.
   - Only the text after the last `Reply:` is scored, and a reply without the marker scores as empty. Both ROUGE and the judges therefore compare replies of the same kind as CMVA-GS's.
4. **Job script.** [kaggle/cotca/cot_ca.py](kaggle/cotca/cot_ca.py) runs the teacher, the two students, generation and judge scoring on 2× T4. `python -m cmva.eval.cot_ca` then produces the comparison reported in [results/05_consequence_cot.md](results/05_consequence_cot.md).

The same consequence-reasoning idea was also applied to two other steps with the same Qwen3-8B → Qwen3-0.6B setup: predicting which values a message puts at stake, and judging whether a reply upholds a value ([src/cmva/cot/](src/cmva/cot)). Neither improved on direct prediction.

## Reproducing

### Environment

- Python 3.12 (WSL2 Ubuntu 24.04 locally; Kaggle notebooks with 2× T4 for the large jobs).
- Packages: `vllm`, `transformers==5.22.2`, `peft==0.22.0`, `rouge-score`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`.

```bash
python -m venv ~/venvs/cmva && source ~/venvs/cmva/bin/activate
pip install vllm transformers==5.22.2 peft==0.22.0 rouge-score pandas pyarrow scikit-learn scipy
pip install --no-deps -e .
```

When training in fp16, load models with `dtype=torch.float32` so the master weights are fp32. In transformers 5, `from_pretrained` keeps the checkpoint dtype, and fp16 weights with AdamW produce NaNs.

### Data (not redistributed)

- **Social-Chem-101** (CC BY-SA 4.0): `https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip` → `data/raw/social_chem/`.
- **MIC** (CC BY-SA 4.0; requires accepting its data use agreement on Hugging Face): `SALT-NLP/MIC` → `data/raw/mic/MIC/{train,dev,test}.jsonl`.

```bash
python scripts/audit_social_chem.py && python scripts/audit_mic.py   # checks counts and label encodings
python scripts/make_splits.py                                        # -> data/processed/mic.parquet (clean splits)
```

### Steps

| Step | Command / script |
|---|---|
| 1. Reward models (5 values, half A) | `python -m cmva.reward.train_rm --foundation care --half A --seed 0 --out …` (all five: [scripts/phase1a_train_rms.sh](scripts/phase1a_train_rms.sh)) |
| 2. Independent judges (half B) | [scripts/phase1_judge.sh](scripts/phase1_judge.sh) |
| 3. Reward-model specificity analysis | `python -m cmva.reward.specificity`, `cmva.reward.specificity_seeds`, `cmva.reward.steered` |
| 4. Candidate pool and best-of-8 agents | `python -m cmva.agents.gen_pool --out-dir …`, then `python -m cmva.agents.bon_select score` and `… select` ([scripts/phase2_agents.sh](scripts/phase2_agents.sh)) |
| 5. Aggregator and controls | `python -m cmva.aggregator.train_sft --mode {cmva,no_agents,no_profile} --seed {0,1,2} --grad-ckpt --out …` |
| 6. Generation and ROUGE | `python -m cmva.aggregator.generate --mode {cmva,no_agents,no_profile,shuffled_profile} --adapter … --split dev --tag …` (add `--split test --allow-test` for the final test run) |
| 7. Prompted baselines | `generate --adapter none`, with `--few-shot 5` for B1; 8B and Llama runs: [kaggle/phase3test](kaggle/phase3test), [kaggle/phase3llama](kaggle/phase3llama) |
| 8. Analysis | `python -m cmva.eval.phase3_seeds`, `cmva.eval.phase3_baselines`, `cmva.eval.judge_align`, `cmva.eval.llm_judge`, `cmva.eval.table1` |
| 9. CoT-CA | [kaggle/cotca/cot_ca.py](kaggle/cotca/cot_ca.py), then `python -m cmva.eval.cot_ca` |
| 10. Judge tone bias and tone augmentation | `cmva.cot.*`; Kaggle jobs in [kaggle/toneaug](kaggle/toneaug) and [kaggle/toneconfirm](kaggle/toneconfirm) |

Each `kaggle/<job>/` folder holds one job script. To run a job, add a `kernel-metadata.json` for your own Kaggle account (script kernel, GPU T4 ×2, internet on). The jobs expect the repository and the trained checkpoints to be uploaded as Kaggle datasets ([scripts/kaggle_bundle.sh](scripts/kaggle_bundle.sh), [scripts/kaggle_models.sh](scripts/kaggle_models.sh)).

### Compute

- Local: RTX 4050 6 GB (reward models, judges, agent pool).
- Kaggle: 2× T4 (aggregator seeds, test evaluation, the 8B/14B/Llama models, CoT-CA).
- The aggregator trains in about 2 h per seed on one T4; CoT-CA takes about 3.3 h.

## Remarks

- **The ROUGE gain comes from fine-tuning, not from aggregation.** The paper compares a fine-tuned aggregator with prompted models, which mixes two effects: fine-tuning on MIC and aggregating the agents. With a fine-tuned control that has no agents (B3), the whole gain belongs to fine-tuning.
- **The agents give the aggregator little to choose from.** Reward models trained on Social-Chem foundations mostly learn a shared "sounds moral" signal; the value-specific part is about 5% of it. Best-of-8 agents for different values therefore pick largely the same reply.
- **The model reads the profile but does not benefit from it.** A wrong profile costs about 1% relative ROUGE-L (B5), but a model that never saw a profile (B4) does just as well.
- **ROUGE and value judges measure different things.** ROUGE favours fine-tuned models that copy the short, casual style of MIC replies. Learned judges, both classifiers and LLMs, favour long, moralizing replies, and a blind human check did not share that preference. Value-alignment claims should not rest on either metric alone, and judges should be tested against tone injection before use.
- **Reasoning about consequences did not help.** It did not improve the aggregator, value labelling or reply judging. For the judges' failure mode, adding counterfactual tone-augmented training data worked better than reasoning.
- **What could make aggregation useful.** Aggregation can only help if the agents disagree in value-relevant ways. That needs reward models without the shared moral-tone component (for example, trained with counterfactual tone augmentation) and candidate replies that vary in value-relevant ways.
- **Scope.**
  - The backbone is 0.6B instead of 12B, and the agents use best-of-8 instead of PPO.
  - CoT-CA has one seed.
  - The human check has one rater, who is also the author.
  - The main deviations from the paper are listed in Appendix A of the report.

## Repository layout

```
src/cmva/        package: data, reward models, agents, aggregator, CoT, evaluation
scripts/         data preparation and local run scripts
kaggle/          Kaggle job scripts (one folder per job)
results/         reports, summaries and metrics (JSON/Markdown)
paper/           LaTeX report (main.tex, refs.bib), figures/ and make_figures.py
docs/            data audit
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{dognin2024cmva,
  title   = {Contextual Moral Value Alignment Through Context-Based Aggregation},
  author  = {Dognin, Pierre and Rios, Jesus and Luss, Ronny and Padhi, Inkit and Riemer, Matthew D. and Liu, Miao and Sattigeri, Prasanna and Nagireddy, Manish and Varshney, Kush R. and Bouneffouf, Djallel},
  journal = {arXiv preprint arXiv:2403.12805},
  year    = {2024}
}
```
