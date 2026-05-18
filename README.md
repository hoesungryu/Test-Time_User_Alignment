<div align="center">

# PGBC — Population-Guided Bayesian Calibration

**Test-time user alignment for subjective rating tasks. Training-free. Closed-form. Two parameters per user.**

[![Paper](https://img.shields.io/badge/paper-IJCAI--ECAI%202026-b31b1b.svg)](#citation)
[![Code](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](#installation)

</div>

> **IJCAI-ECAI 2026 Special Track on Human-Centred Artificial Intelligence.**
> This repository contains the data and the code described in the paper
> *"Test-Time User Alignment via Bayesian Population Guidance in Subjective Tasks"*
> byHoe Sung Ryu, June Christoph Kang, and Christian Wallraven, to appear in the *Proceedings of the IJCAI-ECAI 2026
> Special Track on: Human-Centred Artificial Intelligence — Multidisciplinary
> Contours and Challenges of Next-Generation AI Research and Applications.,https://2026.ijcai.org/ijcai-ecai-2026-call-for-papers-human-centred-ai/*

<!-- Before pushing to GitHub: replace `your-org` and `pgbc` below with your final
     GitHub org and repository names (find-and-replace). -->

---

## TL;DR

Subjective rating tasks (hate speech, safety, valence/arousal) don't have a single ground truth: different users legitimately disagree. Fine-tuning is expensive and ICL is unreliable when the task is far from pre-training. **PGBC fits a per-user affine calibration $\hat{y} = \alpha_u\,\mu^{FM} + \beta_u$ in closed form from $K\!<\!10$ examples**, anchored to the foundation model output through a Bayesian prior and weighted by population disagreement. The same model, with no retraining, becomes thousands of personalized predictors at $\mathcal{O}(1)$ inference cost.

```python
from pgbc import pgbc_fit, predict

# K observations: foundation-model mean predictions, user labels, population disagreement
alpha, beta = pgbc_fit(mu_fm, y_user, s_pop)
y_pred = predict(alpha, beta, mu_fm_test, label_min, label_max)   # personalized, O(1)
```

---

## Why this matters

| Approach | Per-user cost | Training? | Cold-start ($K<10$)? |
|---|---|---|---|
| Fine-tune / LoRA | $\mathcal{O}(\text{params})$ per user | yes | poor |
| ICL with persona | $\mathcal{O}(K \cdot L)$ tokens / call | no | unreliable on unfamiliar tasks |
| **PGBC (ours)** | **2 floats** | **no** | **closed-form, anchored to FM** |

PGBC reframes calibration: instead of aligning model confidence with accuracy, we align model *outputs* with *individual* preferences while letting population disagreement modulate trust.

---

## Headline results

Normalized RMSE across three subjective-rating benchmarks, four open-weight LLMs (Llama-3.1-8B, Mistral-7B, Qwen3-8B, Gemma-2-9B). Lower is better.

| Dataset | Scale | Baseline (zero-shot FM) | **PGBC @ K=9** | $\Delta$ |
|---|---|---|---|---|
| MHS (dehumanization) | 0–4 | 0.40 | **0.26** | **−34%** |
| iNews (valence) | 1–7 | 0.26 | **0.24** | **−9%** |
| DICES (safety) | 0–2 | 0.62 | **0.49** | **−21%** |

Even at **K=1** (single user observation) PGBC already beats zero-shot on MHS by 22%. See [`docs/results.md`](docs/results.md) for the full grid and [`docs/ablations.md`](docs/ablations.md) for component-isolation experiments.

---

## How it works

For each user $u$ with $K$ rated items $(x_j, y_j)$ and a held-out item $x_*$:

1. **Foundation features.** Sample the FM $N$ times per item to get $\mu^{FM}_j$ (mean) and $\tau^{FM}_j$ (sampling std). These are *features*, not predictions.
2. **Population statistics.** For each item, compute $s_{\text{pop}, j}$ — the std of ratings *other annotators* gave it. This is the held-out-free disagreement signal.
3. **Closed-form posterior** over $\theta_u = (\alpha_u, \beta_u)$ with prior $\mathcal{N}\!\left(\begin{smallmatrix}1\\0\end{smallmatrix},\ \mathrm{diag}(\sigma_\alpha^2, \sigma_\beta^2)\right)$ and heteroscedastic likelihood $W_j = 1/(\sigma_{\text{base}}^2 + s_{\text{pop}, j}^2)$:
   $$\hat\theta_u = (V_0^{-1} + X^\top W X)^{-1}\,(V_0^{-1}\!\cdot\!(1,0)^\top + X^\top W \mathbf{y})$$
4. **Predict.** $\hat{y}_*\;=\;\mathrm{clip}\!\left(\alpha_u\,\mu^{FM}_* + \beta_u,\;L_{\min}, L_{\max}\right)$.

The identity-anchoring prior $(1, 0)$ guarantees that $K=0$ recovers the zero-shot FM prediction exactly. Predictions outside the dataset's label range are clipped to $[L_{\min}, L_{\max}]$.

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/your-org/pgbc.git && cd pgbc/release

# 2. Install (CPU only — the demo does not require a GPU)
pip install -r requirements.txt

# 3. Run the self-contained demo
python -m examples.compare_methods
```

The demo loads the bundled iNews sample (20 annotators × ~45 posts × valence 1–7) and prints a method × K comparison table. See [`docs/quickstart.md`](docs/quickstart.md) for the full reproduction recipe (full sweep source available on request).

**Tested environment.** Python 3.10+, single NVIDIA A100/H100 80 GB (only required if you re-run foundation-model inference yourself; the bundled demo runs on CPU in seconds). Pinned versions: see [`requirements-frozen.txt`](requirements-frozen.txt) when available.

---

## What's in this repo

```
release/
├── README.md                      ← you are here
├── LICENSE                        ← Apache-2.0
├── requirements.txt
├── CITATION.cff                   ← GitHub "Cite this repository" metadata
├── pgbc/                          ← the method, ~80 LOC core
│   ├── __init__.py
│   └── calibration.py             ← pgbc_fit + 3 ablation variants + predict
├── examples/                      ← self-contained demo (no GPU required)
│   ├── README.md
│   ├── compare_methods.py
│   ├── sample_ratings.csv         ← 20 iNews annotators, 930 ratings
│   └── sample_fm_stats.json       ← precomputed Llama-3.1-8B features
└── docs/
    ├── quickstart.md
    ├── results.md                 ← full headline table + per-K curves
    ├── ablations.md               ← component isolation
    └── data_splits.md             ← split rationale + FM sampling settings
```

The minimum you need to use PGBC in your own pipeline is `pgbc/calibration.py` (four functions, no dependencies beyond NumPy). The full data-loading, foundation-model inference, and Hydra sweep pipeline used to generate Tables 1–3 of the paper is available from the corresponding author on request.

---

## Method ablations (what actually drives the gain)

We isolate each design choice on the same support/target splits as the main results. Cohen's $d$ of paired absolute errors, averaged over four foundation models and $K\!\in\!\{3,5,7,9\}$; negative means PGBC is better.

| Comparison (PGBC vs.) | DICES | iNews | MHS | Mean |
|---|---|---|---|---|
| Bias-only ($\alpha\!=\!1$) | **−0.17** | −0.02 | **−0.15** | −0.11 |
| PGBC-uniform (no $s_{\text{pop}}$ weighting) | +0.07 | −0.02 | −0.03 | +0.00 |
| WLS (no Bayesian prior) | +0.05 | −0.12 | **−0.17** | −0.08 |

**Takeaways.** (1) The per-user scale $\alpha$ is the dominant component — fixing it to 1 hurts on every dataset. (2) The Bayesian prior buys real robustness in the smallest-$K$ regime (e.g., $d = -0.40$ at $K\!=\!1$ on iNews). (3) The $s_{\text{pop}}$-weighted likelihood helps at cold start but contributes less than the prior or the scale once a few support items exist.

Random support-set sampling (Random rows in [`docs/ablations.md`](docs/ablations.md)) gives essentially the same gap to ICL — the PGBC vs. ICL improvement is *not* a sampling artifact.

---

## Data & ethics

This work uses three publicly available subjective-rating benchmarks. Please consult and follow each dataset's original license and intended-use terms.

| Dataset | Source | License | Access |
|---|---|---|---|
| DICES (safety, 350-conversation) | Google Research | CC-BY-4.0 | open |
| iNews (valence/arousal) | HuggingFace `pitehu/inews` | research-only | **gated — requires `INEWS_TOKEN`** |
| MHS (dehumanization) | HuggingFace `ucberkeley-dlab/measuring-hate-speech` | CC-BY-4.0 | open |

**Intended use.** The code and data in this repository are released for **academic reproduction and methodological research only**. The hate-speech and safety annotations are not suitable as ground truth for deployed content moderation: subjective tasks have no single correct label, and PGBC's contribution is precisely to model this disagreement rather than to resolve it into a single decision. Operational use in moderation, ranking, or recommendation pipelines without further domain validation is not endorsed by the author.

---

## Citation

```bibtex
@inproceedings{ryu2026pgbc,
  title     = {Test-Time User Alignment via Bayesian Population Guidance in Subjective Tasks},
  author    = {Hoe Sung Ryu, June Christoph Kang, and Christian Wallraven},
  booktitle = {Proceedings of the 35th International Joint Conference on Artificial Intelligence
               and the 28th European Conference on Artificial Intelligence (IJCAI-ECAI 2026),
               Special Track on Human-Centred Artificial Intelligence},
  year      = {2026},
  note      = {To appear},
}
```

---

## Acknowledgements

This work was supported by the Ministry of Science and ICT (MSIT), Republic of Korea, through the AI Computing Infrastructure GPU Rental Support Program (RQT-25-110041); the National Research Foundation of Korea (BK21 FOUR; RS-2025-00555141); and IITP grants funded by MSIT (RS-2019-II190079; RS-2021-II212068).

We thank the IJCAI-ECAI 2026 Special Track reviewers for their constructive feedback.

---

## Contact

Issues and discussion: [GitHub Issues](https://github.com/your-org/pgbc/issues).
For collaboration: hoesungryu@gmail.com.
