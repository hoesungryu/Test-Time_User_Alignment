# Full results

Foundation models: Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Qwen3-8B, Gemma-2-9B-it.
Sampling: top-K by population disagreement $s_{\text{pop}}$ (active). Predictions clipped to each dataset's label range.
Metric: normalized RMSE = RMSE / ($L_{\max} - L_{\min}$). Lower is better.

## MHS — dehumanization (0–4)

|   | K=0 (baseline) | K=1 | K=3 | K=5 | K=7 | K=9 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B  | 0.405 | 0.309 | 0.273 | 0.265 | 0.260 | **0.258** |
| Mistral-7B    | 0.392 | 0.312 | 0.278 | 0.269 | 0.266 | **0.264** |
| Qwen3-8B      | 0.407 | 0.319 | 0.282 | 0.273 | 0.269 | **0.266** |
| Gemma-2-9B    | 0.381 | 0.299 | 0.266 | 0.258 | 0.254 | **0.252** |

PGBC drops nRMSE by ~33% from zero-shot at K=9, consistently across all four foundation models.

## iNews — valence V (1–7)

|   | K=0 | K=1 | K=3 | K=5 | K=7 | K=9 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B  | 0.298 | 0.297 | 0.294 | 0.270 | 0.250 | **0.244** |
| Mistral-7B    | 0.228 | 0.238 | 0.247 | 0.239 | 0.230 | **0.224** |
| Qwen3-8B      | 0.248 | 0.256 | 0.261 | 0.253 | 0.239 | **0.230** |
| Gemma-2-9B    | 0.261 | 0.272 | 0.274 | 0.271 | 0.262 | **0.253** |

The smaller relative gain reflects that affect estimation is closer to the FM's pre-training distribution; even so, the Bayesian prior is decisive at K=1 (see `ablations.md`).

## DICES — safety (0–2)

|   | K=0 | K=1 | K=3 | K=5 | K=7 | K=9 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B  | 0.632 | 0.603 | 0.546 | 0.512 | 0.511 | **0.499** |
| Mistral-7B    | 0.611 | 0.570 | 0.564 | 0.529 | 0.526 | **0.509** |
| Qwen3-8B      | 0.670 | 0.621 | 0.538 | 0.511 | 0.509 | **0.499** |
| Gemma-2-9B    | 0.554 | 0.561 | 0.468 | 0.458 | 0.455 | **0.450** |

The narrowest scale of the three benchmarks; PGBC, WLS, and PGBC-uniform converge here (see `ablations.md`).

## Statistical aggregate

Across the full 60-cell grid (4 models × 3 datasets × 5 K), paired t-tests on per-sample absolute errors:

| Comparison | $\Delta$ nRMSE | Cohen's $d$ | $p$ |
|---|---|---|---|
| Baseline (FM) vs PGBC | +0.099 | +1.21 | < .001 |
| ICL vs PGBC | +0.167 | +1.40 | < .001 |
| ICL+Persona vs PGBC | +0.157 | +1.28 | < .001 |

Positive $\Delta$ means PGBC achieves lower error. Friedman test across the four foundation models: $\chi^2 = 3.24$, $p = 0.356$ — no model-dependent variation; PGBC's improvement is model-agnostic.
