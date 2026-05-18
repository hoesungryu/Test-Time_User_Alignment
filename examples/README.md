# Examples

A self-contained demo of PGBC against simpler baselines, runnable without GPU
on the bundled MHS sample (20 annotators × ~24 comments each, dehumanization
label 0–4).

The bundled data is a subset of the **Measuring Hate Speech** dataset
(`ucberkeley-dlab/measuring-hate-speech`), released under **CC-BY-4.0** which
permits redistribution for research and education.

## Files

| File | Purpose |
|---|---|
| `sample_ratings.csv` | 20 MHS annotators × 478 rows, columns `annotator_id, comment_id, text, label` (label = dehumanization, 0–4) |
| `sample_fm_stats.json` | Llama-3.1-8B foundation-model features ($\mu^{FM}, \tau^{FM}$) per comment |
| `compare_methods.py` | End-to-end demo: 7 methods, nRMSE table + paired-t contrast |

## What it compares

| Method | What it does |
|---|---|
| `Baseline (FM zero-shot)` | use the FM output directly: `y = mu_FM` |
| `User-mean (label-copy)` | predict the user's K support label mean — proxy for ICL that copies support labels |
| `Pop-mean (consensus)` | predict the item's population mean — proxy for ICL that ignores user history |
| `Bias-only (α=1)` | PGBC with the scale parameter fixed to 1 (offset-only personalization) |
| `WLS (no prior)` | weighted least squares with heteroscedastic $W$, no Bayesian prior |
| `PGBC-uniform (no W)` | PGBC with uniform weights (no $s_{\text{pop}}$ scaling) |
| **`PGBC (ours)`** | full Bayesian heteroscedastic calibration |

The `User-mean` and `Pop-mean` entries are deliberately **heuristic** — they do
not call an LLM. They reproduce two qualitative failure modes our paper
observed for real ICL on subjective tasks (label-copying and majority-fallback)
at zero cost. For a comparison against real LLM ICL, use the full pipeline
(source available on request).

## Run

```bash
cd release
python -m examples.compare_methods                   # all K ∈ {1,3,5,7,9}
python -m examples.compare_methods --K 1 5 9         # subset
```

## Expected output

```
nRMSE (lower is better) — MHS sample slice, dehumanization 0-4
────────────────────────────────────────────────────────────────
                           K=1    K=3    K=5    K=7    K=9
Baseline (FM zero-shot)  0.388  0.388  0.388  0.388  0.388
User-mean (label-copy)   0.486  0.358  0.338  0.331  0.327
Pop-mean (consensus)     0.391  0.391  0.391  0.391  0.391
Bias-only (α=1)          0.349  0.324  0.290  0.288  0.286
WLS (no prior)           0.350  0.337  0.294  0.278  0.272
PGBC-uniform (no W)      0.345  0.303  0.281  0.271  0.270
PGBC (ours)              0.330  0.302  0.275  0.268  0.269   ← best at every K
```

## How to read it

- **PGBC achieves the lowest nRMSE at every K**, beating each other method
  with statistically significant gains in the paired t-test (all $p<.001$
  vs. Baseline / User-mean / Pop-mean across K=1–9).
- **Already at K=1**, PGBC reduces nRMSE from 0.388 (zero-shot) to 0.330
  (≈15% improvement) with Cohen's $d = -0.22$ vs. the foundation model.
- **The Bayesian prior and heteroscedastic weighting both matter at small K**:
  WLS (no prior) lags PGBC by $d = -0.09$ at K=1, and PGBC-uniform (no $W$)
  by $d = -0.05$. As K grows the simpler variants catch up, consistent with
  the cross-dataset ablation in `../docs/ablations.md`.
- **Bias-only is consistently worse than PGBC** ($d \approx -0.13$ to $-0.15$
  across all K) — the user-specific scale parameter $\alpha$ is necessary,
  not just an offset.

## Switching dataset

The bundled MHS sample is the cleanest showcase, but the script is dataset-
agnostic. To use your own data, replace `sample_ratings.csv` and
`sample_fm_stats.json` with similarly-shaped pairs (the schema is documented
at the top of `compare_methods.py`) and adjust `LABEL_MIN`/`LABEL_MAX`.

Note that **iNews** ratings (used as the third benchmark in our paper) are
gated and explicitly prohibit third-party redistribution; to reproduce iNews
results, obtain access via HuggingFace `pitehu/inews` directly and run the
full pipeline yourself.
