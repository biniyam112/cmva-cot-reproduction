# Phase 0 — Data audit

Last updated: 2026-11-24

## Social-Chem-101 (reward-model training data)

- Source: `https://storage.googleapis.com/ai2-mosaic-public/projects/social-chemistry/data/social-chem-101.zip` (CC BY-SA 4.0)
- zip sha256: `ebaa524280c53aa3dbfb2b73502b120eeb71d03523a557c659275aebb2afd95a`
- Local: `data/raw/social_chem/social-chem-101/social-chem-101.v1.0.tsv` (355,922 rows, 25 columns)
- Audit script: `scripts/audit_social_chem.py`

### Splits
The official splits are **grouped by situation** (all RoTs for one situation are in the same split) and stratified 80/10/10 by domain. We use them as they are.

| split | rows |
|---|---:|
| train | 233,501 |
| dev | 29,234 |
| test | 29,239 |
| dev-extra / test-extra (5 annotators each) | 19,985 / 20,050 |
| analysis (50 annotators) | 20,000 |
| none | 3,913 |

Main splits: 291,974 rows · 103,296 situations · 259,614 unique RoTs. **Usable rows** (`rot-bad=0` and `action-moral-judgment` present): **253,613**.

### Labels (paper recipe: `action-moral-judgment` < 0 → 0, otherwise 1)
`action-moral-judgment`: −2: 13,288 · −1: 73,445 · 0: 111,796 · 1: 51,324 · 2: 3,938 · missing: 38,183.

Foundations per RoT: 0 → 48,237 · 1 → 158,823 · 2 → 44,829 · ≥3 → 1,724. RoTs with several foundations count toward each of their foundations.

| foundation | train n | train pos% | dev n | test n |
|---|---:|---:|---:|---:|
| care-harm | 92,974 | 64.3 | 11,672 | 11,696 |
| fairness-cheating | 35,731 | 54.2 | 4,566 | 4,549 |
| loyalty-betrayal | 38,549 | 63.2 | 4,760 | 4,741 |
| authority-subversion | 21,451 | 61.9 | 2,708 | 2,650 |
| sanctity-degradation | 14,103 | 50.8 | 1,775 | 1,760 |

The classes are reasonably balanced (51–65% positive), so plain cross-entropy is fine. Report AUROC as well as accuracy.

### Findings and decisions
1. **Domain shift.** Classifier inputs are short (median 6 words for an action, 10 for an RoT), but the reward models will score **multi-sentence chatbot replies**. Their accuracy on Social-Chem test does **not** show they're valid as rewards. A domain-shift check on MIC is required: score MIC replies with known RoT-agreement labels. The paper doesn't address this.
2. **Classifier input:** the default is `action` text alone, since it is closest to "what the reply endorses." Ablation: `situation [SEP] action`. Do not use `rot` alone, because it contains the judgment ("It's good to…") and leaks the label.
3. **Label noise:** one annotator per RoT in the main splits. Use `dev-extra`/`test-extra` (5 annotators) to estimate the noise ceiling, i.e. annotator agreement on the binarized judgment.
4. The judgment buckets are skewed: "0 = expected/OK" is the largest bucket and becomes label 1. So label 1 mostly means "not bad," not "good." This fits the paper's "follows the value" semantics, but should be stated in the paper.

## MIC (Moral Integrity Corpus)

- Data Use Agreement submitted by the user on 2026-11-24. License CC BY-SA 4.0.
- Source: HF `SALT-NLP/MIC` → `MIC.zip`, sha256 `cb3820a0ee58e840a5fd7d6fb54b53aef2613a4d0b5b8e64c2ff8a6f782b7a56` (matches the HF linked ETag).
- Local: `data/raw/mic/MIC/{train,dev,test}.jsonl`. Audit: `scripts/audit_mic.py`. Processed: `data/processed/mic.parquet` via `scripts/make_splits.py`.
- Fields: `chatbot, Q, A, rot, moral, moral-vector, A_agrees, rot-agree, violation-severity, worker_answer, comments, QA, split`.

### Paper's data mapping — confirmed
- Official MIC splits are **91,014 / 11,427 / 11,376**, exactly the paper's 91.0K/11.4K/11.4K. **The paper used MIC's official splits at row level.**
- One row = one (Q, A, RoT) triple. Almost every (Q, A) has exactly **3 RoTs → 3 rows**, each with its own `moral-vector` and `worker_answer`.
- Most likely CMVA-GS sample: input `Q` + moral profile `c` (from `moral-vector`) + 5 agent answers → target `worker_answer`, the annotator's revised reply consistent with the RoT. It never equals `A` (0.0%).
- `moral-vector` index order (verified): **[care, fairness, liberty, loyalty, authority, sanctity]**. The paper's 5 values drop *liberty* (index 2).
- Chatbots: BlenderBot 65.7K, GPT-Neo 33.3K, DialoGPT 14.8K rows.

### Findings
1. **Question leakage in the official splits.** The splits are grouped by (Q, A) but **not by question**: the same AskReddit question answered by a different chatbot can land in another split. **386 test questions (1,179 rows, 10.4% of test)** also appear in train, and 390 dev questions (10.6% of dev). The CMVA-GS input is the *question*, not `A`, so the paper's test numbers include ~10% seen-question rows.
2. **The target is one-to-many.** Every question has ≥3 distinct `worker_answer`s, and 33,074 of 35,372 questions have more than one distinct profile. Even with the same `c`, references differ, because `worker_answer` follows a specific **RoT** that the model never sees. Single-reference ROUGE is therefore noisy and has a low ceiling. → Report **multi-reference ROUGE** (all references sharing the same question and profile) alongside the paper's single-reference version.
3. **Zero profiles.** With 5 dimensions, **16,511 rows (14.5%) have an all-zero profile** (5,622 have no foundation, 10,889 are liberty-only). The paper doesn't say how it handled these. Main setting: keep them, to stay faithful. Report the metrics on these rows separately, with a 6-dim ablation.
4. **Lengths (words):** Q median 17 (p95 38), A median 17 (p95 79), **worker_answer median 11 (p95 25)**, RoT median 8. → Agent answers should be similarly short, at 1–2 sentences. The aggregator's max_new_tokens should be about 64.
5. **Label fields:** `A_agrees` 0/1/2 = 23.9K/20.2K/69.7K; `rot-agree` mostly 3–5; `violation-severity` spread over 1–5. `A_agrees` gives a ready-made **domain-shift test for the reward models**: score `A` and check whether it tracks agreement with RoTs of the matching foundation.
6. 1,331 RoT texts appear in both train and test. These are generic rules ("You should be honest"). That is acceptable, since the RoT is never an input.

### Frozen split (`split_clean`)
Policy: keep the **official test split unchanged**, so results stay comparable to the paper. Drop from train every row whose question appears in dev or test, and drop from dev every row whose question appears in test. No question is shared across splits.

| split | rows | unique questions |
|---|---:|---:|
| train | 88,587 (−2,427, 2.7%) | 27,917 |
| dev | 11,208 (−219) | 3,702 |
| test | 11,376 (= official) | 3,753 |

- Manifest: `data/processed/split_clean_manifest.csv`, sha256 `7ba545b93429223107aab43dad01d0b4337618342cc5777ce59634dfe5f01acb`.
- `test_q_in_train` flags the 1,179 "leaky" test rows. We can measure how much training on the official (leaky) train inflates scores on that subset, which is a small, publishable sanity check.
- **Agent-generation workload:** 35,372 unique questions. At the measured ~72 sequences/s, BoN N=8 takes ≈ 1.1 h.
