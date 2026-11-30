"""Exercise the frozen Fed-S-PBNP workflow using generated records."""

import json
import logging

import numpy as np

from . import Registry, local_probabilities, restore, secure_background, serialize, shared_probabilities


def simulated_trials(random, length, direction):
    labels = np.repeat([0, 1], length // 2)
    features = random.normal(scale=0.18, size=(length, direction.size))
    features += (2 * labels[:, None] - 1) * direction
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1.0)
    return features, labels


def main():
    logging.getLogger("flwr").setLevel(logging.WARNING)
    random = np.random.default_rng(20261127)
    background_direction = np.array([0.4, 0.0, 0.2, 0.0, 0.0, 0.0])
    own_direction = np.array([0.0, 0.4, 0.2, 0.0, 0.0, 0.0])
    other_direction = np.array([0.0, -0.4, 0.2, 0.0, 0.0, 0.0])
    roster = Registry(tuple(f"background-{i + 1}" for i in range(4)), (), ("target",))
    clients = [simulated_trials(random, 40, background_direction) for _ in roster.background]
    own_history = simulated_trials(random, 40, own_direction)
    other_history = simulated_trials(random, 40, other_direction)
    calibration = simulated_trials(random, 8, own_direction)
    score_features, _ = simulated_trials(random, 20, own_direction)
    probes = random.normal(size=(64, score_features.shape[1]))
    probes /= np.linalg.norm(probes, axis=1, keepdims=True)

    background, measurements = secure_background(roster, clients, penalty=0.01, rank=4)
    publication = serialize(background.package)
    before = shared_probabilities(background.package, probes)
    package = restore(publication)
    own = local_probabilities(package, own_history, calibration, score_features, calibration_penalty=0.01)
    other = local_probabilities(package, other_history, calibration, score_features, calibration_penalty=0.01)
    after = shared_probabilities(background.package, probes)

    package_invariant = publication == serialize(package) == serialize(background.package)
    probes_invariant = np.array_equal(before, after)
    local_mae = float(np.mean(np.abs(own - other)))
    if not (package_invariant and probes_invariant and local_mae > 0 and measurements["queries"] == 322):
        raise RuntimeError("The synthetic Fed-S-PBNP end-to-end checks did not pass")
    print(json.dumps({
        "background_clients": len(roster.background),
        "aggregation_queries": measurements["queries"],
        "shared_probe_count": len(probes),
        "shared_package_identical": package_invariant,
        "shared_probabilities_identical": probes_invariant,
        "local_history_substitution_mae": local_mae,
    }, indent=2))


if __name__ == "__main__":
    main()
