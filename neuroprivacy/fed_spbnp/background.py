"""Participant-weighted logistic losses and structured background curvature."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.special import expit


def loss_gradient(group, head):
    x, y = group
    logits = x @ head
    loss = np.mean(np.logaddexp(0, logits) - y * logits)
    gradient = x.T @ (expit(logits) - y) / len(y)
    return loss, gradient


def hessian(group, head):
    x, y = group
    p = expit(x @ head)
    value = (x.T * (p * (1 - p) / len(y))) @ x
    return (value + value.T) / 2


def fit(groups, penalty, *, pool_equal_sizes=True):
    """Fit the equal-participant objective at the registered regularization."""
    if not groups or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("A nonempty cohort and finite positive regularization are required")
    first_x, _ = groups[0]
    for x, y in groups:
        if x.ndim != 2 or y.ndim != 1 or not len(y) or x.shape != (len(y), first_x.shape[1]):
            raise ValueError("Invalid participant feature/label shape")
        if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
            raise ValueError("The binary objective requires finite features and binary labels")

    if pool_equal_sizes and len({len(y) for _, y in groups}) == 1:
        pooled = tuple(np.concatenate(col) for col in zip(*groups, strict=True))

        def average(head):
            return loss_gradient(pooled, head)
    else:
        def average(head):
            local = [loss_gradient(group, head) for group in groups]
            losses, gradients = zip(*local, strict=True)
            return np.mean(losses), np.mean(gradients, axis=0)

    def objective(head):
        loss, grad = average(head)
        return loss + 0.5 * penalty * (head @ head), grad + penalty * head

    result = minimize(
        objective, np.zeros(first_x.shape[1]), jac=True, method="L-BFGS-B",
        options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1200},
    )
    residual = np.linalg.norm(objective(result.x)[1])
    if not np.isfinite(residual) or residual > 1e-6:
        raise RuntimeError(f"Background objective did not converge (residual {residual:.3g})")
    return result.x


def immutable(array):
    data = np.ascontiguousarray(array, dtype=np.float64)
    return np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)


@dataclass(frozen=True)
class Curvature:
    kind: str
    diagonal: np.ndarray | None = None
    basis: np.ndarray | None = None
    eigenvalues: np.ndarray | None = None
    full: np.ndarray | None = None

    def __post_init__(self):
        for name in ("diagonal", "basis", "eigenvalues", "full"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, immutable(value))

    @property
    def arrays(self):
        return tuple(x for x in (self.diagonal, self.basis, self.eigenvalues, self.full) if x is not None)

    @property
    def array_bytes(self):
        return sum(x.nbytes for x in self.arrays)

    def dense(self, dimension):
        if self.full is not None:
            return self.full
        result = np.diag(np.broadcast_to(self.diagonal, (dimension,)))
        if self.basis is not None:
            result += (self.basis * self.eigenvalues) @ self.basis.T
        return result

    def inverse(self, dimension, count, ridge):
        if self.full is not None:
            factor = cho_factor(count * self.full + ridge * np.eye(dimension), check_finite=False)
            return lambda rhs: cho_solve(factor, rhs, check_finite=False)
        inv_diag = 1 / (count * np.broadcast_to(self.diagonal, (dimension,)) + ridge)
        if self.basis is None:
            return lambda rhs: inv_diag[:, None] * rhs

        u = self.basis * np.sqrt(count * self.eigenvalues)
        scaled = inv_diag[:, None] * u
        factor = cho_factor(np.eye(u.shape[1]) + u.T @ scaled, check_finite=False)

        def solve(rhs):
            initial = inv_diag[:, None] * rhs
            return initial - scaled @ cho_solve(factor, u.T @ initial, check_finite=False)

        return solve

    def quadratic(self, vector):
        return float(vector @ self.apply(vector))

    def apply(self, vector):
        if self.full is not None:
            return self.full @ vector
        result = self.diagonal * vector
        if self.basis is not None:
            result += self.basis @ (self.eigenvalues * (self.basis.T @ vector))
        return result

    def mean_diagonal(self, dimension):
        if self.full is not None:
            return float(np.trace(self.full) / dimension)
        trace = float(np.sum(np.broadcast_to(self.diagonal, (dimension,))))
        if self.basis is not None:
            trace += float(self.eigenvalues @ np.sum(self.basis**2, axis=0))
        return trace / dimension


def curvature_candidates(matrix, ranks, *, eigen_window=None):
    """Produce the registered scalar, diagonal, dense and low-rank summaries."""
    diag = np.diag(matrix)
    dimension = len(diag)
    ranks = tuple(sorted(set(ranks)))
    if any(rank < 1 or rank > dimension for rank in ranks):
        raise ValueError("Each rank must be positive and no larger than the head dimension")
    options = {
        "isotropic": Curvature("isotropic", diagonal=np.array([diag.mean()])),
        "diagonal": Curvature("diagonal", diagonal=diag),
        "full": Curvature("full", full=matrix),
    }
    if ranks:
        window = min(dimension, max(ranks[-1], eigen_window or 0))
        values, vectors = eigh(matrix, subset_by_index=(dimension - window, dimension - 1),
                               check_finite=False)
        for rank in ranks:
            basis = vectors[:, -rank:]
            strength = np.maximum(values[-rank:], 0)
            remainder = np.maximum(diag - (basis ** 2) @ strength, 0)
            name = f"rank_{rank}"
            options[name] = Curvature(name, diagonal=remainder, basis=basis, eigenvalues=strength)
    return options


@dataclass(frozen=True)
class KnowledgePackage:
    head: np.ndarray
    gradient: np.ndarray
    curvature: Curvature
    participants: int
    penalty: float

    def __post_init__(self):
        if self.head.ndim != 1 or self.gradient.shape != self.head.shape:
            raise ValueError("Head and gradient must have the same vector shape")
        if not np.isfinite(self.head).all() or not np.isfinite(self.gradient).all():
            raise ValueError("Head and gradient must be finite")
        if self.participants < 1 or not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("The background package requires participants and positive regularization")
        object.__setattr__(self, "head", immutable(self.head))
        object.__setattr__(self, "gradient", immutable(self.gradient))
