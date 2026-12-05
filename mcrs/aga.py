"""Adaptive Genetic Algorithm for criterion-weight optimisation (Section 3.7, Algorithm 1).

Set adaptive=False to get a standard GA with a fixed mutation rate, which is used
as a comparison to show the effect of the adaptive mechanism."""
from dataclasses import dataclass, asdict, field
import numpy as np

from .model import normalise, predict, mae, fitness_from_mae


@dataclass
class AGAConfig:
    population_size: int = 50          # P
    generations: int = 150             # G
    crossover_rate: float = 0.8        # Cr
    mutation_rate: float = 0.1         # initial / normal Mr
    mutation_rate_max: float = 0.5     # upper limit for Mr
    mutation_step: float = 0.1         # std-dev of Gaussian gene change
    threshold: float = 1e-4            # T: minimum fitness improvement
    patience: int = 5                  # generations below T before Mr is raised
    increase_factor: float = 1.5
    decay_factor: float = 0.9
    elitism: int = 2
    tournament_size: int = 3
    stall_limit: int = 40              # stop early after this many gens with no improvement
    seed: int = 42
    adaptive: bool = True

    def to_dict(self):
        return asdict(self)


@dataclass
class AGAResult:
    best_weights: np.ndarray
    best_mae: float
    best_fitness: float
    generations_run: int
    history: dict = field(default_factory=dict)


def _evaluate(pop, X, y):
    errors = mae(y, predict(X, pop))
    return errors, fitness_from_mae(errors)


def _tournament(rng, fitness, k):
    idx = rng.integers(0, len(fitness), size=k)
    return idx[np.argmax(fitness[idx])]


def run_aga(X, y, config: AGAConfig = None, callback=None):
    """Optimise criterion weights on (X, y).

    X: (N, m) criterion ratings, y: (N,) overall ratings (validation data)."""
    cfg = config or AGAConfig()
    rng = np.random.default_rng(cfg.seed)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m = X.shape[1]
    P = cfg.population_size

    # Steps 3-4: initial population of normalised non-negative weight vectors
    pop = normalise(rng.dirichlet(np.ones(m), size=P))
    errors, fit = _evaluate(pop, X, y)

    mr = cfg.mutation_rate
    best_i = int(np.argmax(fit))
    best_w, best_fit, best_err = pop[best_i].copy(), float(fit[best_i]), float(errors[best_i])
    history = {"best_mae": [best_err], "mean_mae": [float(errors.mean())],
               "mutation_rate": [mr], "best_weights": [best_w.tolist()]}
    low_improvement, stall, prev_best = 0, 0, best_fit
    gen = 0

    for gen in range(1, cfg.generations + 1):
        # Step 7: elitism + selection
        order = np.argsort(-fit)
        new_pop = [pop[i].copy() for i in order[:cfg.elitism]]

        while len(new_pop) < P:
            p1 = pop[_tournament(rng, fit, cfg.tournament_size)]
            p2 = pop[_tournament(rng, fit, cfg.tournament_size)]
            # Step 8: arithmetic (blend) crossover
            if rng.random() < cfg.crossover_rate:
                a = rng.random(m)
                c1, c2 = a * p1 + (1 - a) * p2, a * p2 + (1 - a) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()
            # Step 9: Gaussian mutation at the current rate
            for c in (c1, c2):
                mask = rng.random(m) < mr
                c[mask] += rng.normal(0, cfg.mutation_step, mask.sum())
                new_pop.append(c)
        # Step 10: re-normalise and evaluate
        pop = normalise(np.array(new_pop[:P]))
        errors, fit = _evaluate(pop, X, y)

        gi = int(np.argmax(fit))
        if fit[gi] > best_fit:
            best_w, best_fit, best_err = pop[gi].copy(), float(fit[gi]), float(errors[gi])

        # Steps 11-12: adaptive mutation control
        improvement = best_fit - prev_best
        prev_best = best_fit
        stall = stall + 1 if improvement <= 0 else 0
        if cfg.adaptive:
            if improvement < cfg.threshold:
                low_improvement += 1
                if low_improvement >= cfg.patience:
                    mr = min(mr * cfg.increase_factor, cfg.mutation_rate_max)
                    low_improvement = 0
            else:
                low_improvement = 0
                mr = max(cfg.mutation_rate, mr * cfg.decay_factor)

        history["best_mae"].append(best_err)
        history["mean_mae"].append(float(errors.mean()))
        history["mutation_rate"].append(mr)
        history["best_weights"].append(best_w.tolist())
        if callback:
            callback(gen, best_err, mr)

        # Step 14: termination
        if stall >= cfg.stall_limit:
            break

    return AGAResult(best_weights=best_w, best_mae=best_err, best_fitness=best_fit,
                     generations_run=gen, history=history)
