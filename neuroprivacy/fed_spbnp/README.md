# Fed-S-PBNP

Federated Structured Privacy-Bounded Neural Personalization (Fed-S-PBNP) is the final framework for local personalization with a fixed background decoder. The implementation accepts fixed EEG feature matrices and binary labels. The package includes the background logistic head, a low-rank plus diagonal Hessian approximation, the background participant count and the head penalty.

## Run the synthetic example

From the repository root, use Python 3.10 or 3.11.

```sh
python -m pip install -r requirements-fed-spbnp.txt
python -m neuroprivacy.fed_spbnp.demo
```

The example generates four background clients and two histories for a target, with separate synthetic calibration and scoring trials. It runs the full 320-step background schedule with Flower SecAgg+, checks the 322 resulting aggregation queries, and verifies that swapping local histories leaves the published bytes and all 64 shared probe probabilities identical. It also reports the mean absolute change in local probabilities.

## Interfaces

```python
from neuroprivacy.fed_spbnp import (
    Registry,
    local_probabilities,
    restore,
    secure_background,
    serialize,
    shared_probabilities,
)

# Background environment. One (X, y) pair per registered background client.
registry = Registry(("b1", "b2", "b3"), (), ("target",))
background, measurements = secure_background(
    registry, background_groups, penalty=0.01, rank=4
)
publication = serialize(background.package)
shared_scores = shared_probabilities(background.package, shared_features)

# Target environment. History, calibration and scoring inputs stay on device.
package = restore(publication)
local_scores = local_probabilities(
    package, (history_x, history_y), (calibration_x, calibration_y),
    score_x, calibration_penalty=0.01,
    offset_features=(calibration_offset_x, score_offset_x),
)
```

Background groups are in roster order and receive equal weight even when their trial counts differ. Arrays have one row per trial. Background task features use a fixed, common coordinate system and row norms at most 1. History, calibration and scoring task features use the same coordinates. Supply the pair of cohort-specific offset matrices when those coordinates differ from the task features. Omit `offset_features` when the task features also serve as offset features. Calibration fits a class-balanced, ridge-regularized logit offset. If either class has fewer than four trials, calibration uses a zero offset.

## Registered configuration

| Cohort | Fixed task representation | Curvature rank | Head penalty | Offset penalty | H / C / U in common-budget scoring |
| --- | --- | ---: | ---: | ---: | --- |
| OpenBMI | CBraMod | 8 | 0.001 | 0.1 | 40 / 8 / 20 |
| Stieger | covariance tangent space | 16 | 0.001 | 0.1 | 40 / 8 / 40 |
| NETBCI | covariance tangent space | 4 | 0.01 | 0.01 | 40 / 8 / 20 per scoring day |

The code uses the frozen full-roster schedule with a unit feature norm bound. Each round aggregates the mean of per-client logistic gradients. The final gradient and Hessian add two queries. The target downloads the serialized background package and uses the structured quadratic objective to fit its personalized head locally. The Flower transport in this repository is an offline, single-process protocol harness. The process hosts all simulated nodes. The sharing claim applies to the target history under fixed background inputs and to the tested shared package and prediction interface.

## Data sources

Original recordings are available from their dataset providers. The study-specific feature matrices, splits, learned packages and participant-level results are held in the controlled analysis workspace. The synthetic example is generated from source and has no dataset dependency.

- [OpenBMI at GigaDB](https://doi.org/10.5524/100542)
- [Stieger dataset descriptor](https://doi.org/10.1038/s41597-021-00883-1)
- [Dreyer dataset descriptor](https://doi.org/10.1038/s41597-023-02445-z)
- [NETBCI at NEMAR](https://doi.org/10.82901/nemar.nm000305)
