"""End-to-end experiment: data -> split -> baseline -> GA / AGA -> test evaluation -> charts."""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import CRITERIA, split_dataset
from .model import predict, mae, rmse
from .aga import AGAConfig, run_aga

COLORS = {"Equal weights (baseline)": "#9aa5b1", "Standard GA": "#e0a458", "Adaptive GA (proposed)": "#2f6f9f"}


def run_experiment(df, config: AGAConfig = None, out_dir=None, seed=42):
    cfg = config or AGAConfig(seed=seed)
    t0 = time.time()
    train, val, test, dev = split_dataset(df, seed=cfg.seed)
    Xv, yv = val[CRITERIA].to_numpy(float), val["overall"].to_numpy(float)
    Xt, yt = test[CRITERIA].to_numpy(float), test["overall"].to_numpy(float)

    m = len(CRITERIA)
    equal_w = np.full(m, 1.0 / m)

    aga = run_aga(Xv, yv, cfg)
    ga_cfg = AGAConfig(**{**cfg.to_dict(), "adaptive": False})
    ga = run_aga(Xv, yv, ga_cfg)

    models = {
        "Equal weights (baseline)": equal_w,
        "Standard GA": ga.best_weights,
        "Adaptive GA (proposed)": aga.best_weights,
    }
    rows = []
    preds = {}
    for name, w in models.items():
        p = predict(Xt, w)
        preds[name] = p
        rows.append({"model": name,
                     "weights": {c: round(float(x), 4) for c, x in zip(CRITERIA, w)},
                     "val_mae": round(float(mae(yv, predict(Xv, w))), 4),
                     "test_mae": round(float(mae(yt, p)), 4),
                     "test_rmse": round(float(rmse(yt, p)), 4)})

    base = rows[0]
    for r in rows:
        r["mae_change_pct"] = round(100 * (r["test_mae"] - base["test_mae"]) / base["test_mae"], 2)
        r["rmse_change_pct"] = round(100 * (r["test_rmse"] - base["test_rmse"]) / base["test_rmse"], 2)

    results = {
        "config": cfg.to_dict(),
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "criteria": CRITERIA,
        "models": rows,
        "aga": {"generations_run": aga.generations_run, "converged_at": _converged_at(aga.history),
                "history": aga.history},
        "ga": {"generations_run": ga.generations_run, "converged_at": _converged_at(ga.history),
               "history": ga.history},
        "runtime_seconds": round(time.time() - t0, 2),
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        results["charts"] = make_charts(results, out_dir)
        sample = test[["UserID", "ItemID", "overall"] + CRITERIA].copy()
        for name, p in preds.items():
            sample["pred_" + name.split(" (")[0].lower().replace(" ", "_")] = np.round(p, 3)
        sample.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)
    return results


def _converged_at(history, tol=1e-6):
    h = history["best_mae"]
    return next(i for i, v in enumerate(h) if v - h[-1] < tol)


def make_charts(results, out_dir):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    files = {}

    # Convergence (best validation MAE by generation)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(results["aga"]["history"]["best_mae"], label="Adaptive GA", color=COLORS["Adaptive GA (proposed)"], lw=2)
    ax.plot(results["ga"]["history"]["best_mae"], label="Standard GA", color=COLORS["Standard GA"], lw=2, ls="--")
    ax.set_xlabel("Generation"); ax.set_ylabel("Best validation MAE")
    ax.set_title("Convergence of the genetic search"); ax.legend(frameon=False)
    files["convergence"] = _save(fig, out_dir, "convergence.png")

    # Adaptive mutation rate
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.step(range(len(results["aga"]["history"]["mutation_rate"])), results["aga"]["history"]["mutation_rate"],
            where="post", color=COLORS["Adaptive GA (proposed)"], lw=2)
    ax.set_xlabel("Generation"); ax.set_ylabel("Mutation rate")
    ax.set_title("Adaptive mutation rate by generation")
    files["mutation"] = _save(fig, out_dir, "mutation_rate.png")

    # MAE / RMSE comparison
    names = [r["model"] for r in results["models"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, label in [(axes[0], "test_mae", "MAE"), (axes[1], "test_rmse", "RMSE")]:
        vals = [r[key] for r in results["models"]]
        bars = ax.bar(range(len(names)), vals, color=[COLORS[n] for n in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
        ax.set_title(f"Test {label} (lower is better)")
        ax.set_ylim(min(vals) * 0.95, max(vals) * 1.03)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    files["comparison"] = _save(fig, out_dir, "error_comparison.png")

    # Criterion weights
    fig, ax = plt.subplots(figsize=(7, 4))
    crit = results["criteria"]
    x = np.arange(len(crit)); wdt = 0.27
    for k, r in enumerate(results["models"]):
        ax.bar(x + (k - 1) * wdt, [r["weights"][c] for c in crit], wdt, label=r["model"], color=COLORS[r["model"]])
    ax.set_xticks(x); ax.set_xticklabels(crit); ax.set_ylabel("Weight")
    ax.set_title("Criterion weights by model"); ax.legend(frameon=False, fontsize=8)
    files["weights"] = _save(fig, out_dir, "criterion_weights.png")
    return files


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=140)
    plt.close(fig)
    return name


def run_multi_seed(df, seeds=(1, 7, 21, 42, 99), base_config: AGAConfig = None):
    """Repeat the experiment over several random splits to check the result is stable."""
    rows = []
    for s in seeds:
        cfg = AGAConfig(**{**(base_config or AGAConfig()).to_dict(), "seed": s})
        res = run_experiment(df, cfg)
        for r in res["models"]:
            rows.append({"seed": s, "model": r["model"], "test_mae": r["test_mae"], "test_rmse": r["test_rmse"]})
    table = pd.DataFrame(rows)
    summary = table.groupby("model")[["test_mae", "test_rmse"]].agg(["mean", "std"]).round(4)
    return table, summary
