"""Registered scalar anchor and local logistic baselines."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def solve(history, anchor, ridge, *, curvature=None, kappa=0., eta=0.):
    x, y = map(np.asarray, history)
    anchor = np.asarray(anchor, dtype=float)
    if (anchor.ndim != 1 or y.ndim != 1 or not len(y) or x.shape != (len(y), len(anchor))
            or not np.isfinite(x).all() or not np.isfinite(anchor).all() or not np.isin(y, [0, 1]).all()
            or not np.isfinite([ridge, kappa, eta]).all() or ridge <= 0 or kappa < 0 or not 0 <= eta <= 1):
        raise ValueError("Local optimization requires finite inputs, binary labels and positive ridge")
    margin = (1 - 2 * y.astype(float))
    residual_ridge = ridge
    if curvature is not None:
        residual_ridge += kappa * (1 - eta) * curvature.mean_diagonal(anchor.size)

    def objective(delta):
        scores = x @ (anchor + delta)
        precision_delta = residual_ridge * delta
        if curvature is not None:
            precision_delta += kappa * eta * curvature.apply(delta)
        loss = np.logaddexp(0, margin * scores).mean() + delta @ precision_delta / 2
        grad = x.T @ (margin * expit(margin * scores)) / len(y) + precision_delta
        return loss, grad

    result = minimize(objective, np.zeros_like(anchor), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1000})
    residual = float(np.linalg.norm(objective(result.x)[1]))
    if not np.isfinite(result.x).all() or not np.isfinite(residual) or residual > 1e-7:
        raise RuntimeError(f"Local residual solve failed stationarity check ({residual:.3g})")
    return anchor + result.x, residual
