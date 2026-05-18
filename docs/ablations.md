# Ablations — what actually drives the gain

We isolate each component of PGBC by running three calibration variants alongside the main method, on the **same support/target splits** as the headline results.

| Variant | Form | What it removes |
|---|---|---|
| **PGBC** (ours) | $\hat{y} = \alpha\,\mu^{FM} + \beta$, Bayesian + heteroscedastic $W$ | — |
| Bias-only | $\hat{y} = \mu^{FM} + \beta$ (α=1 fixed) | user-specific scale |
| PGBC-uniform | same prior, $W = I/\sigma_{\text{base}}^2$ | $s_{\text{pop}}$ likelihood weighting |
| WLS | $\arg\min_\theta \|W^{1/2}(X\theta - y)\|^2$ | Bayesian prior entirely |

## Headline ablation table

Cohen's $d$ of paired absolute errors, averaged over four FMs and $K\in\{3,5,7,9\}$. Negative $d$ means PGBC has lower error than the comparison. **Bold** = $|d| \geq 0.15$.

| Sampling | Comparison (PGBC vs.) | DICES | iNews | MHS | **Mean** |
|---|---|---|---|---|---|
| Active | Bias-only | **−0.17** | −0.02 | **−0.15** | −0.11 |
| Active | PGBC-uniform | +0.07 | −0.02 | −0.03 | +0.00 |
| Active | WLS | +0.05 | −0.12 | **−0.17** | −0.08 |
| Random | Bias-only | **−0.20** | −0.14 | **−0.17** | **−0.17** |
| Random | PGBC-uniform | +0.09 | +0.00 | +0.04 | +0.04 |
| Random | WLS | +0.09 | −0.10 | −0.13 | −0.05 |

## What the ablation says

**(a) User scale is the dominant component.** Bias-only ($\alpha=1$) is consistently worse than PGBC on every dataset (mean $d=-0.11$ active, $-0.17$ random; $|d|\geq 0.15$ on DICES and MHS).

**(b) The Bayesian prior provides robustness at small K, especially on wider scales.** Dropping the prior (WLS) costs $d\approx-0.12$ on iNews and $-0.17$ on MHS. The effect peaks at $K=1$ on iNews ($d=-0.40$, $p<10^{-19}$): the identity anchor stabilizes the posterior against a single noisy support point.

**(c) Heteroscedastic $s_{\text{pop}}$ weighting is near-neutral on average.** PGBC-uniform performs essentially the same as PGBC (mean $|d|\leq 0.05$). It helps stabilize cold-start fits on iNews ($d=-0.40$ at $K=1$) but contributes less than the prior or the scale once a few support items exist.

## Active vs random sampling (concern 2 of the reviewer)

| Method | $\Delta$ nRMSE @ K=9 (random − active) |
|---|---|
| Baseline (FM) | 0.000 |
| Bias-only | +0.013 |
| WLS | −0.012 |
| PGBC-uniform | −0.005 |
| **PGBC** | **−0.012** |

PGBC and the simpler variants behave essentially the same under random support-set selection as under active sampling on $s_{\text{pop}}$. This rules out the structural objection that the PGBC vs ICL gap (Table 3 of the paper) could be a $s_{\text{pop}}$-via-sampling artifact: the gap persists under sampling that does not use $s_{\text{pop}}$.

## Where this leaves the method

PGBC's gains over zero-shot and ICL are **load-bearing on the affine user model with the identity-anchoring prior**. We retain the full Bayesian heteroscedastic formulation because:

1. The identity-anchoring prior gives an exact $K=0$ fallback to the FM prediction.
2. The closed-form posterior is hyperparameter-light and stable at $K=1$ — the regime where it most clearly outperforms ablations.
3. It provides a clean basis for the ICL+PGBC ensemble weighting and for future hierarchical extensions.

The $s_{\text{pop}}$ weighting is well-motivated as a principled noise model but is not where the empirical advantage comes from. PGBC-uniform is a defensible drop-in if heteroscedastic weighting is inconvenient.
