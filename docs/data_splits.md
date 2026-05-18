# Data splits

All three benchmarks use a uniform **64 / 16 / 20** (train / valid / test) split by the natural unit of generalization for that dataset.

## DICES — safety (0–2)

| | |
|---|---|
| HF / source | Google Research `dices-dataset` (350-conversation version) |
| Split unit | `item_id` (conversation) |
| Stratify | per-item modal label |
| Raters / items | 123 / 350 → 70 in test |

DICES is fully crossed (every rater sees every conversation). Splitting by rater would leave each test rater with zero overlap with their own history; splitting by item preserves the per-rater history we need for personalization.

## iNews — valence / arousal (1–7)

| | |
|---|---|
| HF | `pitehu/inews` (gated; needs `INEWS_TOKEN`) |
| Split unit | `annotator_id` |
| Eligibility | ≥40 posts per annotator |
| Annotators in test | 41 (~20% of 203 eligible) |

iNews is the cold-start benchmark: test annotators are absolutely unseen during any tuning. We concatenate the HF release's internal splits then re-split by annotator.

## MHS — dehumanization (0–4)

| | |
|---|---|
| HF | `ucberkeley-dlab/measuring-hate-speech` |
| Split unit | `comment_id` |
| Stratify | comment-level mean of `dehumanize`, 5 bins |
| Annotators / comments | 7,912 / 39,565 → 7,913 comments in test |

MHS has thousands of annotators; splitting by annotator collapses to extreme imbalance. Splitting by comment guarantees the same comment never appears in two splits.

**Note:** for MHS each annotator only has a few ratings in the test split. PGBC uses the **annotator's train ratings as the support pool** and predicts on each test rating (`support_from: train, target_from: test` in `configs/data/hatespeech.yaml`). This is configured automatically by the data config; no manual change needed.

## Reproducibility numbers

| Dataset | Train | Valid | Test |
|---|---|---|---|
| DICES | 224 items / 27,552 rows | 56 / 6,888 | 70 / 8,610 |
| iNews | 130 annotators / 5,785 rows | 32 / 1,427 | 41 / 1,828 |
| MHS | 25,321 comments / 91,663 rows | 6,331 / 19,270 | 7,913 / 24,623 |

Seed = 42 across all three datasets. Run `scripts/preprocess.sh` (available with the full pipeline) to materialize the parquets.

## Foundation-model sampling settings

For each (item, model) pair we draw `N = 10` samples with the following generation parameters, consistent across all four foundation models (Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen3-8B, Gemma-2-9B-it):

- `n_samples = 10`
- `temperature = 0.7`
- `top_p = 0.9`
- `max_new_tokens = 20` (rating output only)
- `batch_size = 4`
- `seed = 42`
- Dataset-specific prompt templates (rating instruction + JSON output schema; see `configs/prompts/<dataset>.yaml` in the full pipeline)
- iNews multi-target: both valence (V) and arousal (A) parsed from the same N samples

These values match the configuration used to generate `examples/sample_fm_stats.json`. If a sample fails to parse (e.g., model refuses), it is dropped; items where all N samples fail to parse fall back to the dataset midpoint (`(L_max + L_min) / 2`). In our run the fallback rate is 0% across all 16 (model × split) cells.

