"""Solve a local logistic update from a fixed background knowledge package."""

import numpy as np
from scipy.optimize import brentq, least_squares, root
from scipy.special import expit

from .background import KnowledgePackage


class LocalUpdater:
    def __init__(self, package: KnowledgePackage, *, legacy_optimum=False,
                 background_weight=1., geometry_weight=1.):
        self.package = package
        background = package.participants
        penalty = package.penalty
        if not 0 <= background_weight <= 1 or not 0 <= geometry_weight <= 1:
            raise ValueError("Knowledge weights must be in [0, 1]")
        d = len(package.head)
        expected_curvature = package.curvature.mean_diagonal(d) + penalty
        self._curved_count = background * background_weight * geometry_weight
        self._ridge = penalty + background * background_weight * (
            geometry_weight * penalty + (1 - geometry_weight) * expected_curvature
        )
        self._inverse = package.curvature.inverse(d, self._curved_count, self._ridge)
        if legacy_optimum:
            if background_weight != 1 or geometry_weight != 1:
                raise ValueError("The legacy method uses the full background objective")
            self._linear = penalty * package.head
        else:
            self._linear = penalty * package.head + background * background_weight * (
                package.gradient + penalty * package.head
            )

    def metric_norm(self, head):
        delta = head - self.package.head
        norm_squared = self.package.curvature.quadratic(delta) + self.package.penalty * np.dot(delta, delta)
        return float(np.sqrt(max(0., norm_squared)))

    def gradient(self, features, labels, head):
        delta = head - self.package.head
        local = features.T @ (expit(features @ head) - labels) / len(labels)
        return local + self._linear + self._curved_count * self.package.curvature.apply(delta) + self._ridge * delta

    def fit(self, features, labels, *, radius=None):
        """Optimize in the history logit space, keeping the background fixed."""
        x, y = np.asarray(features), np.asarray(labels)
        if y.ndim != 1 or not len(y) or x.shape != (len(y), len(self.package.head)):
            raise ValueError("Invalid history features or labels")
        if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
            raise ValueError("The local logistic objective requires finite features and binary labels")

        head = self._solve(self._inverse, x, y)
        if radius is None:
            return head
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Trust region radius must be finite and nonnegative")
        if radius == 0:
            return self.package.head
        if self.metric_norm(head) <= radius:
            return head

        def penalized(multiplier):
            inverse = self.package.curvature.inverse(
                len(self.package.head), self._curved_count + multiplier,
                self._ridge + multiplier * self.package.penalty,
            )
            return self._solve(inverse, x, y)

        def active(multiplier):
            return self.metric_norm(penalized(multiplier)) - radius

        upper = 1.
        while active(upper) > 0:
            upper *= 2
            if not np.isfinite(upper):
                raise RuntimeError("Could not bracket a finite trust constraint multiplier")
        multiplier = brentq(active, 0., upper, xtol=1e-11)
        return penalized(multiplier)

    def _solve(self, inverse, x, y):
        parts = inverse(np.column_stack([self._linear, x.T]))
        center = self.package.head - parts[:, 0]
        projected = parts[:, 1:]
        anchor = x @ center
        kernel = (x @ projected) / len(y)

        def residual(logits):
            return logits - anchor + kernel @ (expit(logits) - y)

        def jacobian(logits):
            p = expit(logits)
            return np.eye(len(y)) + kernel * (p * (1 - p))[None, :]

        result = root(residual, anchor, jac=jacobian, options={"xtol": 1e-11, "maxfev": 600})
        if np.linalg.norm(residual(result.x), ord=np.inf) > 1e-8:
            result = least_squares(residual, result.x, jac=jacobian, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        if not np.isfinite(result.x).all() or np.linalg.norm(residual(result.x), ord=np.inf) > 1e-8:
            raise RuntimeError("Local update did not converge")
        return center - projected @ (expit(result.x) - y) / len(y)
