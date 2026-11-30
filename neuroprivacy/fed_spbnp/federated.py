"""Role-gated participant statistics and a reference federated coordinator."""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np

from .background import hessian, immutable, loss_gradient


class Role(str, Enum):
    BACKGROUND = "background"
    DEVELOPMENT = "development"
    TARGET = "target"


@dataclass(frozen=True)
class Registry:
    background: tuple[str, ...]
    development: tuple[str, ...]
    target: tuple[str, ...]

    def __post_init__(self):
        entries = []
        for role in Role:
            ids = tuple(getattr(self, role.value))
            object.__setattr__(self, role.value, ids)
            entries.extend(ids)
        if not self.background or any(not isinstance(key, str) or not key for key in entries):
            raise ValueError("At least one background client and nonempty string IDs are required")
        if len(entries) != len(set(entries)):
            raise ValueError("Participant roles must be disjoint and contain no duplicates")

    def permit(self, identity: str, role: Role):
        if identity not in getattr(self, role.value):
            raise PermissionError(f"Participant is not authorized for the {role.value} role")


@dataclass(frozen=True)
class BackgroundClient:
    identity: str
    registry: Registry
    features: np.ndarray
    labels: np.ndarray

    def __post_init__(self):
        self.registry.permit(self.identity, Role.BACKGROUND)
        x, y = np.asarray(self.features), np.asarray(self.labels)
        if x.ndim != 2 or y.ndim != 1 or not y.size or x.shape[0] != y.size or not x.shape[1]:
            raise ValueError("Invalid background client features or labels")
        if not np.isfinite(x).all() or not np.isin(y, (0, 1)).all():
            raise ValueError("Nonfinite features or nonbinary labels")
        object.__setattr__(self, "features", immutable(x))
        object.__setattr__(self, "labels", immutable(y))

    def statistic(self, query, head):
        records = self.features, self.labels
        if query == "gradient":
            return loss_gradient(records, head)[1]
        if query == "hessian":
            return hessian(records, head)
        raise ValueError("Unsupported background statistic")


class Aggregate(Protocol):
    registry: Registry

    def mean(self, query: str, head: np.ndarray) -> np.ndarray:
        """Return the fixed-roster mean of the specified statistic."""


class InProcessAggregate:
    """Plaintext reference simulation scoped to a single research process."""

    def __init__(self, registry: Registry, clients):
        by_id = {}
        for client in clients:
            registry.permit(client.identity, Role.BACKGROUND)
            if client.registry != registry or client.identity in by_id:
                raise ValueError("Client registry mismatch or duplicate contribution")
            by_id[client.identity] = client
        if set(by_id) != set(registry.background):
            raise ValueError("All registered background clients must contribute")
        self.registry = registry
        self._clients = tuple(by_id[key] for key in registry.background)

    def mean(self, query, head):
        return np.mean([client.statistic(query, head) for client in self._clients], axis=0)


@dataclass(frozen=True)
class AggregateSummary:
    head: np.ndarray
    gradient: np.ndarray
    curvature: np.ndarray


def train_head(aggregate: Aggregate, *, dimension, penalty, rounds, learning_rate, momentum=0.):
    """Apply the fixed full-roster gradient schedule to a frozen representation."""
    if not isinstance(dimension, int) or dimension <= 0 or not isinstance(rounds, int) or rounds <= 0:
        raise ValueError("Head dimension and round count must be positive integers")
    if not np.isfinite([penalty, learning_rate]).all() or min(penalty, learning_rate) <= 0:
        raise ValueError("Regularization and learning rate must be finite and positive")
    if not np.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("Momentum must be in [0, 1)")
    head = np.zeros(dimension)
    lookahead = head
    for _ in range(rounds):
        gradient = aggregate.mean("gradient", lookahead)
        if gradient.shape != head.shape or not np.isfinite(gradient).all():
            raise ValueError("Invalid aggregate gradient")
        updated = lookahead - learning_rate * (gradient + penalty * lookahead)
        lookahead = updated + momentum * (updated - head)
        head = updated
    gradient = aggregate.mean("gradient", head)
    curvature = aggregate.mean("hessian", head)
    if gradient.shape != head.shape or curvature.shape != (dimension, dimension):
        raise ValueError("Background summary shape mismatch")
    if not np.isfinite(gradient).all() or not np.isfinite(curvature).all():
        raise ValueError("Invalid background summary")
    return AggregateSummary(immutable(head), immutable(gradient), immutable(curvature))
