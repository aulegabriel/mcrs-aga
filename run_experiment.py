"""Run the full experiment from the command line.

    python run_experiment.py                 # one run, results saved to results/
    python run_experiment.py --seeds 1 7 21 42 99   # also repeat over several splits
"""
import argparse
import shutil
import os

from mcrs.data import load_dataset
from mcrs.aga import AGAConfig
from mcrs.experiment import run_experiment, run_multi_seed

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "yahoo_movies_multicriteria.csv"))
    ap.add_argument("--population", type=int, default=50)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--crossover", type=float, default=0.8)
    ap.add_argument("--mutation", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()

    df, report = load_dataset(a.data)
    print("Dataset:", report)
    cfg = AGAConfig(population_size=a.population, generations=a.generations, crossover_rate=a.crossover,
                    mutation_rate=a.mutation, threshold=a.threshold, seed=a.seed)
    out = os.path.join(HERE, "results")
    res = run_experiment(df, cfg, out_dir=out)

    # copy charts where the website serves them
    static = os.path.join(HERE, "static", "results")
    os.makedirs(static, exist_ok=True)
    for f in os.listdir(out):
        if f.endswith(".png"):
            shutil.copy(os.path.join(out, f), static)

    print(f"\nSplit: {res['split']}")
    print(f"{'Model':28s} {'MAE':>8s} {'RMSE':>8s}  weights")
    for r in res["models"]:
        print(f"{r['model']:28s} {r['test_mae']:8.4f} {r['test_rmse']:8.4f}  {r['weights']}")
    print(f"AGA generations: {res['aga']['generations_run']}, runtime {res['runtime_seconds']}s")

    if a.seeds:
        table, summary = run_multi_seed(df, a.seeds, cfg)
        table.to_csv(os.path.join(out, "multi_seed_runs.csv"), index=False)
        summary.to_csv(os.path.join(out, "multi_seed_summary.csv"))
        print("\nRepeated over seeds", a.seeds)
        print(summary)


if __name__ == "__main__":
    main()
