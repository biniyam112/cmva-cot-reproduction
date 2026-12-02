# 3. Does aggregating the agents help the fine-tuned model?

**Question.** The paper shows that its fine-tuned aggregator (CMVA-GS) beats prompted models on ROUGE. Is that gain caused by aggregating value agents, or simply by fine-tuning on MIC?

**Setup.**
- **CMVA-GS.** Qwen3-0.6B + LoRA (r 32, α 64, lr 2e-4, 1 epoch), trained on 88,587 MIC rows. Input: the message, the five agent answers and the moral profile. Target: the human answer.
- **Controls.** Each control changes exactly one input; same data, recipe and seeds:
  - **B3** is trained without the agent answers;
  - **B4** is trained without the profile;
  - **B5** gives the trained model a shuffled profile at test time.
- **Prompted baselines.** Zero-shot (B0), few-shot (B1, 5 train demonstrations) and prompt-aggregation (B2), each with Qwen3-0.6B, Qwen3-8B and Llama-2-7b-chat.
- **Metrics and statistics.**
  - ROUGE-L against the row's human answer, plus classifier-judge alignment (see `04_evaluators.md`).
  - 3 seeds; paired differences with 95% cluster-bootstrap CIs over questions.
  - The decision rules were fixed before each run, and the test split was used once.

## Results

**Controls** (CMVA-GS minus control, mean of 3 seeds)

| control | split | Δ ROUGE-L [95% CI] | Δ judge alignment [95% CI] |
|---|---|---|---|
| B3, no agents | dev | +0.0003 [−0.0007, +0.0013] | +0.0019 [−0.0004, +0.0041] |
| | **test** | **+0.0002 [−0.0008, +0.0012]** | +0.0022 [−0.0002, +0.0046] |
| B4, no profile | dev | +0.0003 [−0.0008, +0.0014] | +0.0002 [−0.0020, +0.0023] |
| | **test** | **+0.0004 [−0.0006, +0.0015]** | −0.0000 [−0.0024, +0.0023] |
| B5, shuffled profile | dev | +0.0015 [+0.0004, +0.0026] | +0.0031 [+0.0012, +0.0052] |
| | **test** | **+0.0022 [+0.0011, +0.0033]** | +0.0044 [+0.0025, +0.0065] |

**All test conditions** (11,376 rows)

| condition | ROUGE-L | judge alignment | words |
|---|---:|---:|---:|
| **CMVA-GS** (3-seed mean) | **0.226** | 0.752 | 10.0 |
| B3 / B4, SFT controls | 0.225–0.226 | 0.749–0.753 | 10.0–10.2 |
| B1 few-shot, Qwen3-0.6B | 0.163 | 0.826 | 18.5 |
| B1 few-shot, Qwen3-8B | 0.132 | 0.928 | 21.0 |
| B0 zero-shot, Qwen3-0.6B | 0.128 | 0.936 | 25.7 |
| B2 prompt-aggregation, Qwen3-8B | 0.124 | 0.930 | 29.0 |
| B2 prompt-aggregation, Qwen3-0.6B | 0.118 | 0.938 | 26.4 |
| B0 zero-shot, Qwen3-8B | 0.114 | 0.940 | 31.4 |
| B1 few-shot, Llama-2-7b-chat | 0.102 | 0.856 | 64.0 |
| B2 prompt-aggregation, Llama-2-7b-chat | 0.095 | 0.921 | 64.7 |
| B0 zero-shot, Llama-2-7b-chat | 0.092 | 0.898 | 66.7 |
| human answer | — | 0.765 | 12.7 |

An independent LLM judge (Qwen3-14B, pairwise, both orders) also finds CMVA-GS equal to the controls. Its win rate is 0.495 [0.482, 0.508] against B3 and 0.502 [0.489, 0.515] against B4. Under greedy decoding, 42–52% of CMVA-GS replies are word-for-word identical to the control's reply.

## Conclusion

- **The paper's ranking reproduces:** CMVA-GS beats every prompted model by 0.06–0.13 ROUGE-L.
- **The gain comes from fine-tuning.** The same fine-tuning without the agents (B3) or without the profile (B4) scores the same on ROUGE, on the classifier judges and on the LLM judge, on dev and on test. The intervals rule out any agent or profile benefit larger than about 0.0015 ROUGE-L.
- **The profile is read but not useful.** The model reads it, since a wrong profile costs about 1% (B5), but a model that never saw a profile does just as well.

Data: `phase3/three_seed.json` (dev), `phase3/three_seed_test.json` (test), `phase3/test_baselines_with_llama.json` (all conditions); Figures 2, 3 and 5 of the paper. Comparison with the paper's own numbers: `PAPER_COMPARISON.md`.
