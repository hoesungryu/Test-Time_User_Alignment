"""Self-contained demo of PGBC against simpler baselines.

Reproduces (at small scale) the kind of comparison Table 3 of the paper
reports, using the bundled MHS sample (20 annotators × ~24 comments each,
dehumanization label 0–4) and precomputed Llama-3.1-8B foundation-model
features.

MHS (Measuring Hate Speech, UC Berkeley D-Lab) is released under CC-BY-4.0
which permits redistribution. The bundled slice is the cleanest showcase for
PGBC: a wide ordinal scale (0–4) on a task where the foundation model
underperforms zero-shot — exactly the regime PGBC was designed for.

Run:
    cd release
    python -m examples.compare_methods                   # K ∈ {1,3,5,7,9}
    python -m examples.compare_methods --K 1 5 9         # subset
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pgbc import bias_only_fit, pgbc_fit, pgbc_uniform_fit, predict, wls_fit


HERE = Path(__file__).resolve().parent
LABEL_MIN, LABEL_MAX = 0.0, 4.0      # MHS dehumanization scale


# ───────────────────────────── data loading ─────────────────────────────────

def load_sample():
    ratings = pd.read_csv(HERE / "sample_ratings.csv")
    fm_raw = json.loads((HERE / "sample_fm_stats.json").read_text())
    fm = {k: v for k, v in fm_raw.items() if not str(k).startswith("_")}
    return ratings, fm


def per_item_pop_stats(ratings: pd.DataFrame):
    """Per-item (mu_pop, s_pop) over annotators in the slice. We recompute
    leave-one-out at eval time to remove the held-out rating's contribution,
    matching §3.3 of the paper.
    """
    stats = {}
    for item_id, vals in ratings.groupby("comment_id")["label"]:
        v = vals.to_numpy(dtype=float)
        stats[str(item_id)] = {
            "n": int(v.size),
            "mu": float(v.mean()),
            "sum_sq": float((v ** 2).sum()),
            "s": float(v.std(ddof=1)) if v.size >= 2 else 0.5,
        }
    return stats


def pop_minus_one(entry: dict, y_held: float) -> dict:
    n, mu, sum_sq = entry["n"], entry["mu"], entry["sum_sq"]
    n2 = n - 1
    if n2 <= 0:
        return {"n": 0, "mu": float("nan"), "s": float("nan")}
    mu2 = (n * mu - y_held) / n2
    sum_sq2 = sum_sq - y_held ** 2
    if n2 < 2:
        return {"n": n2, "mu": mu2, "s": float("nan")}
    var2 = max((sum_sq2 - n2 * mu2 ** 2) / (n2 - 1), 0.0)
    return {"n": n2, "mu": mu2, "s": float(np.sqrt(var2))}


def fm_mu(entry: dict) -> float:
    """MHS FM entries store mu_fm at the top level."""
    return float(entry["mu_fm"])


# ──────────────────────────── method definitions ────────────────────────────
#
# Seven methods. The two non-Bayesian baselines (User-mean and Pop-mean) act
# as proxies for two common failure modes of in-context learning on
# subjective tasks: copying support labels, and collapsing to population
# consensus. They are NOT real LLM ICL calls — they give a cheap,
# deterministic floor for personalized prediction. For a comparison against
# real LLM ICL, use the full pipeline (source available on request).

def predict_pgbc(mu_s, y_s, s_s, mu_target, fit_fn):
    if len(mu_s) == 0:
        return predict(1.0, 0.0, mu_target, LABEL_MIN, LABEL_MAX)
    alpha, beta = fit_fn(mu_s, y_s, s_s)
    return predict(alpha, beta, mu_target, LABEL_MIN, LABEL_MAX)


def predict_user_mean(mu_s, y_s, s_s, mu_target, mu_pop):
    if len(y_s) == 0:
        return float(np.clip(mu_target, LABEL_MIN, LABEL_MAX))
    return float(np.clip(np.mean(y_s), LABEL_MIN, LABEL_MAX))


def predict_pop_mean(mu_s, y_s, s_s, mu_target, mu_pop):
    if np.isnan(mu_pop):
        return float(np.clip(mu_target, LABEL_MIN, LABEL_MAX))
    return float(np.clip(mu_pop, LABEL_MIN, LABEL_MAX))


def predict_fm(mu_s, y_s, s_s, mu_target, mu_pop):
    return float(np.clip(mu_target, LABEL_MIN, LABEL_MAX))


METHODS = {
    "Baseline (FM zero-shot)":  lambda *a: predict_fm(*a[:5]),
    "User-mean (label-copy)":   lambda *a: predict_user_mean(*a[:5]),
    "Pop-mean (consensus)":     lambda *a: predict_pop_mean(*a[:5]),
    "Bias-only (α=1)":          lambda *a: predict_pgbc(a[0], a[1], a[2], a[3], fit_fn=bias_only_fit),
    "WLS (no prior)":           lambda *a: predict_pgbc(a[0], a[1], a[2], a[3], fit_fn=wls_fit),
    "PGBC-uniform (no W)":      lambda *a: predict_pgbc(a[0], a[1], a[2], a[3], fit_fn=pgbc_uniform_fit),
    "PGBC (ours)":              lambda *a: predict_pgbc(a[0], a[1], a[2], a[3], fit_fn=pgbc_fit),
}


# ───────────────────────────── evaluation loop ──────────────────────────────

def evaluate(K_list, seed=42):
    ratings, fm = load_sample()
    pop = per_item_pop_stats(ratings)
    by_user = {}
    for uid, sub in ratings.groupby("annotator_id"):
        rows = [r for r in sub.to_dict("records") if str(r["comment_id"]) in fm]
        if len(rows) >= max(K_list) + 1:
            by_user[uid] = rows
    print(f"loaded {len(by_user)} annotators × ~{int(np.median([len(v) for v in by_user.values()]))} comments "
          f"(MHS subset, dehumanization 0-4, CC-BY-4.0)")

    label_range = LABEL_MAX - LABEL_MIN
    all_records = []
    errors_by_K = {K: {m: [] for m in METHODS} for K in K_list}

    for K in K_list:
        truth = []
        preds_per_method = {m: [] for m in METHODS}
        for uid, items in by_user.items():
            for idx, held in enumerate(items):
                history = items[:idx] + items[idx + 1:]
                ranked = sorted(history,
                                key=lambda it: pop.get(str(it["comment_id"]), {}).get("s", 0.0),
                                reverse=True)
                support = ranked[:K]

                mu_s = np.array([fm_mu(fm[str(s["comment_id"])]) for s in support])
                y_s = np.array([s["label"] for s in support], dtype=float)
                s_pop_s = np.array([pop.get(str(s["comment_id"]), {}).get("s", 0.5) for s in support])

                mu_target = fm_mu(fm[str(held["comment_id"])])
                pop_target = pop_minus_one(pop[str(held["comment_id"])], held["label"])
                mu_pop_target = pop_target["mu"]

                y_true = float(held["label"])
                truth.append(y_true)
                for name, fn in METHODS.items():
                    pred = fn(mu_s, y_s, s_pop_s, mu_target, mu_pop_target)
                    preds_per_method[name].append(pred)
                    errors_by_K[K][name].append(abs(y_true - pred))

        truth_a = np.asarray(truth, dtype=float)
        for name, preds in preds_per_method.items():
            p = np.asarray(preds, dtype=float)
            mask = ~(np.isnan(truth_a) | np.isnan(p))
            err = np.abs(truth_a[mask] - p[mask])
            sq = (truth_a[mask] - p[mask]) ** 2
            all_records.append({
                "K": K, "method": name,
                "MAE": float(err.mean()),
                "nRMSE": float(np.sqrt(sq.mean())) / label_range,
                "n": int(mask.sum()),
            })

    return pd.DataFrame(all_records), errors_by_K


def paired_contrasts(errors_by_K):
    out = []
    for K, errs in errors_by_K.items():
        base = np.asarray(errs["PGBC (ours)"], dtype=float)
        for name in METHODS:
            if name == "PGBC (ours)":
                continue
            other = np.asarray(errs[name], dtype=float)
            diff = base - other
            sd = diff.std(ddof=1)
            d = float(diff.mean() / sd) if sd > 0 else float("nan")
            t, p = ttest_rel(base, other)
            out.append({
                "K": K, "other": name,
                "d (PGBC − other)": d,
                "Δ MAE": float(diff.mean()),
                "p": float(p),
            })
    return pd.DataFrame(out)


# ───────────────────────────── pretty printing ─────────────────────────────

def print_main(df: pd.DataFrame):
    method_order = list(METHODS.keys())
    piv = df.pivot_table(index="method", columns="K", values="nRMSE").reindex(method_order)
    piv.columns = [f"K={K}" for K in piv.columns]
    print("\nnRMSE (lower is better) — MHS sample slice, dehumanization 0-4")
    print("─" * 64)
    print(piv.round(3).to_string())


def print_contrasts(df: pd.DataFrame):
    if df.empty:
        return
    print("\nPaired contrast: PGBC vs OTHER (per K). d<0 = PGBC has lower error")
    print("─" * 72)
    df_ = df.copy()
    df_["d (PGBC − other)"] = df_["d (PGBC − other)"].round(3)
    df_["Δ MAE"] = df_["Δ MAE"].round(3)
    df_["p"] = df_["p"].apply(lambda v: "<.001" if v < 0.001 else f"{v:.3f}")
    print(df_.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, nargs="+", default=[1, 3, 5, 7, 9])
    args = ap.parse_args()
    df, errors = evaluate(args.K)
    print_main(df)
    print_contrasts(paired_contrasts(errors))


if __name__ == "__main__":
    main()
