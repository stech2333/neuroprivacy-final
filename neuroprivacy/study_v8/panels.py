"""Data interface for frozen features supplied by an authorized caller."""
from dataclasses import dataclass, replace

import numpy as np

from neuroprivacy.fed_spbnp.calibration import residual_offset


@dataclass(frozen=True)
class Current:
    x_cal: np.ndarray
    y_cal: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    residual_cal: np.ndarray
    residual_test: np.ndarray
    penalty: float

    def score(self, head, project=None):
        cal, test = self.x_cal, self.x_test
        if project is not None:
            cal, test = project(cal), project(test)
        test_logits = test @ head
        logits, info = residual_offset(
            self.residual_cal, self.y_cal, cal @ head,
            self.residual_test, test_logits, self.penalty,
        )
        return logits, test_logits, info


def select_balanced(labels, n):
    take = np.sort(np.concatenate([np.flatnonzero(labels == k)[:n // 2] for k in (0, 1)]))
    if n <= 0 or n % 2 or len(take) != n:
        raise ValueError("Insufficient balanced records in the frozen eligible block")
    return take


def dose(group, n):
    x, y = group
    take = select_balanced(y, n)
    return x[take], y[take]


def calibration(current, n):
    if n == len(current.y_cal):
        return current
    take = select_balanced(current.y_cal, n)
    return replace(current, x_cal=current.x_cal[take], y_cal=current.y_cal[take],
                   residual_cal=None if current.residual_cal is None else current.residual_cal[take])
