"""Fed-S-PBNP background training, packaging and local optimization."""

from dataclasses import dataclass
from io import BytesIO
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from .background import KnowledgePackage, curvature_candidates, hessian, loss_gradient
from .federated import BackgroundClient, train_head
from .flower_secagg import LocalSecAggPlus
from .personalization import LocalUpdater


@dataclass(frozen=True)
class FixedBackground:
    package: KnowledgePackage
    dense: np.ndarray


def fixed_package(head, dense, count, penalty, rank):
    dense = (dense + dense.T) / 2
    # The structured decomposition takes the top rank terms and clips the remaining diagonal.
    curve = curvature_candidates(dense, [rank], eigen_window=64)[f"rank_{rank}"]
    # Local personalization expands at a background optimum and does not use a separately released gradient.
    return FixedBackground(KnowledgePackage(head, np.zeros_like(head), curve, count, penalty), dense)


def serialize(package):
    buffer = BytesIO()
    curve = package.curvature
    np.savez(buffer, head=package.head, participants=package.participants, penalty=package.penalty,
             diagonal=curve.diagonal, basis=curve.basis, eigenvalues=curve.eigenvalues)
    return buffer.getvalue()


def restore(data):
    from .background import Curvature
    with np.load(BytesIO(data), allow_pickle=False) as fields:
        curve = Curvature(f"rank_{len(fields['eigenvalues'])}", diagonal=fields["diagonal"],
                          basis=fields["basis"], eigenvalues=fields["eigenvalues"])
        return KnowledgePackage(fields["head"], np.zeros_like(fields["head"]), curve,
                                int(fields["participants"]), float(fields["penalty"]))


def secure_background(registry, groups, penalty, rank, rounds=320, bound=1.0):
    if any(np.any(np.linalg.norm(x, axis=1) > bound + 1e-12) for x, _ in groups):
        raise ValueError("Background features exceed the fixed norm bound")
    clients = [BackgroundClient(key, registry, *group)
               for key, group in zip(registry.background, groups, strict=True)]
    aggregate = LocalSecAggPlus(registry, clients, clipping_range=bound + 1e-12)
    smoothness = bound**2 / 4 + penalty
    q = np.sqrt(penalty / smoothness)
    start = perf_counter()
    result = train_head(aggregate, dimension=groups[0][0].shape[1], penalty=penalty, rounds=rounds,
                        learning_rate=1 / smoothness, momentum=(1 - q) / (1 + q))
    background = fixed_package(result.head, result.curvature, len(groups), penalty, rank)
    return background, {
        "background_seconds": perf_counter() - start,
        "protocol": "Flower SecAgg+ four stages, full roster, single-process serialized transport",
        "queries": aggregate.completed_queries,
        "communication_bytes": aggregate.serialized_bytes,
        "protocol_robust_gradient_residual_l2": float(np.linalg.norm(result.gradient + penalty * result.head)),
        "fixed_point_step": aggregate.quantization_step,
        "curvature_array_bytes": background.package.curvature.array_bytes,
        "head_package_bytes": len(serialize(background.package)),
    }


def central_background(groups, head, penalty, rank):
    dense = np.mean([hessian(group, head) for group in groups], axis=0)
    return fixed_package(head, dense, len(groups), penalty, rank)


def compare_background(central, federated, groups):
    a, b = central.package, federated.package
    return {
        "head_l2": float(np.linalg.norm(b.head - a.head)),
        "head_norm": float(np.linalg.norm(b.head)),
        "hessian_spectral_delta": spectral_norm(federated.dense - central.dense),
        "summary_spectral_delta": spectral_norm(b.curvature.dense(len(b.head)) - a.curvature.dense(len(a.head))),
        "hessian_min_eigenvalue": float(eigh(federated.dense, eigvals_only=True, subset_by_index=(0, 0))[0]),
        "true_gradient_residual_l2": float(np.linalg.norm(
            np.mean([loss_gradient(group, b.head)[1] for group in groups], axis=0) + b.penalty * b.head)),
    }


def spectral_norm(matrix):
    lo, hi = 0, len(matrix) - 1
    return float(max(abs(eigh(matrix, eigvals_only=True, subset_by_index=(idx, idx))[0]) for idx in (lo, hi)))


def updater(package):
    return LocalUpdater(package, legacy_optimum=True)
