"""Confidence intervals and aggregation over the fixed analysis units."""
import numpy as np
from scipy.stats import t, ttest_1samp


def summarize(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    length = len(values)
    if values.shape != (length,) or length < 2 or not np.isfinite(values).all():
        raise ValueError("Expected one finite value per registered statistical unit")
    half = float(t.ppf(.9875, length - 1) * np.std(values, ddof=1) / np.sqrt(length))
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "n": length}


def units(values, paired):
    values = np.asarray(values, dtype=float)
    return values.reshape(-1, 2).mean(axis=1) if paired else values


def one_sided(values, margin):
    values = np.asarray(values)
    if np.ptp(values) == 0:
        return 0. if values[0] > margin else 1.
    return float(ttest_1samp(values, margin, alternative="greater").pvalue)


def holm(probabilities):
    ordered = sorted(probabilities, key=probabilities.get)
    result = {}
    running = 0.
    for index, key in enumerate(ordered):
        running = max(running, min(1., probabilities[key] * (len(ordered) - index)))
        result[key] = running
    return result
