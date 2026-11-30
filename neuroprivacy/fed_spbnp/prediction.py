"""Compute shared or personalized predictions from fixed decoder features."""

import numpy as np

from .calibration import predict, residual_offset
from .framework import updater


def shared_probabilities(package, features):
    """Evaluate the released background head on fixed, shared feature vectors."""
    return predict(np.asarray(features) @ package.head)


def local_probabilities(package, history, calibration, score_features, *,
                        calibration_penalty, offset_features=None):
    """Fit an on-device head and return calibrated probabilities for held-out trials.

    History and calibration are (feature matrix, binary label vector) pairs.
    The optional offset_features is a (calibration matrix, scoring matrix) pair
    in a fixed calibration feature space. It defaults to the task features.
    """
    head = updater(package).fit(*history)
    calibration_features, labels = calibration
    calibration_features = np.asarray(calibration_features)
    score_features = np.asarray(score_features)
    fit_offset, score_offset = (
        (calibration_features, score_features) if offset_features is None else offset_features
    )
    logits, _ = residual_offset(
        fit_offset, labels, calibration_features @ head,
        score_offset, score_features @ head, calibration_penalty,
    )
    return predict(logits)
