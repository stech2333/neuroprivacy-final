"""The registered offset calibration evaluated directly on logits."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def residual_offset(fit_x, y, fit_logits, test_x, test_logits, penalty):
    y, fit_logits, test_logits = map(np.asarray, (y, fit_logits, test_logits))
    fit_x, test_x = map(np.asarray, (fit_x, test_x))
    if (y.ndim != 1 or test_logits.ndim != 1 or y.shape != fit_logits.shape or not len(y)
            or fit_x.ndim != 2 or fit_x.shape[0] != y.size
            or test_x.shape != (len(test_logits), fit_x.shape[1])
            or not np.isin(y, [0, 1]).all() or not np.isfinite(penalty) or penalty <= 0
            or any(not np.isfinite(a).all() for a in (fit_x, test_x, fit_logits, test_logits))):
        raise ValueError("Invalid registered calibration inputs")
    counts = np.bincount(y.astype(int), minlength=2)
    delta = np.zeros(fit_x.shape[1])
    if counts.min() >= 4:
        weights = 0.5 / counts[y.astype(int)]
        signs = 1 - 2 * y.astype(float)

        def objective(coefficients):
            wrong_margin = signs * (fit_logits + fit_x @ coefficients)
            loss = weights @ np.logaddexp(0, wrong_margin) + 0.5 * penalty * (coefficients @ coefficients)
            grad = fit_x.T @ (weights * signs * expit(wrong_margin)) + penalty * coefficients
            return loss, grad

        result = minimize(objective, delta, jac=True, method="L-BFGS-B",
                          options={"gtol": 1e-10, "ftol": 1e-14, "maxiter": 500})
        delta = result.x
        if not np.isfinite(delta).all() or np.linalg.norm(objective(delta)[1], ord=np.inf) > 1e-7:
            raise RuntimeError("Residual calibration failed the registered stationarity check")
    shift = test_x @ delta
    calibrated = test_logits + shift
    if not np.isfinite(calibrated).all():
        raise RuntimeError("Nonfinite calibrated logits")
    return calibrated, {
        "calibration_slope": 1.,
        "calibration_intercept": float(delta[-1]) if np.all(fit_x[:, -1] == 1.) else None,
        "calibration_coefficient_l2": float(np.linalg.norm(delta)),
        "calibration_offset_mean": float(np.mean(shift)),
        "calibration_fallback": float(counts.min() < 4)
    }


def predict(logits):
    return expit(logits)
