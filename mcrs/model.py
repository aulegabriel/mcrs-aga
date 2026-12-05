"""Multi-criteria prediction model and evaluation metrics (Sections 3.7 and 3.9)."""
import numpy as np

EPS = 1e-6


def normalise(w):
    """Enforce Equation (2): non-negative weights that sum to 1."""
    w = np.clip(np.asarray(w, dtype=float), 0, None)
    s = w.sum(axis=-1, keepdims=True)
    m = w.shape[-1]
    return np.where(s > 0, w / np.where(s > 0, s, 1), 1.0 / m)


def predict(criteria_ratings, weights):
    """Equation (1): r_hat_ui = sum_c w_c * r_uic.

    criteria_ratings: (N, m) array. weights: (m,) or (P, m) for a whole population.
    Returns (N,) or (N, P)."""
    X = np.asarray(criteria_ratings, dtype=float)
    W = np.asarray(weights, dtype=float)
    return X @ W.T


def mae(actual, predicted):
    """Equation (3). Works column-wise when predicted is (N, P)."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if p.ndim == 2:
        a = a[:, None]
    return np.mean(np.abs(a - p), axis=0)


def rmse(actual, predicted):
    """Equation (5)."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if p.ndim == 2:
        a = a[:, None]
    return np.sqrt(np.mean((a - p) ** 2, axis=0))


def fitness_from_mae(error):
    """Equation (4): F = 1 / (MAE + epsilon)."""
    return 1.0 / (np.asarray(error) + EPS)
