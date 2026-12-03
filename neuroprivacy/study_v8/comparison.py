"""Development selection and evaluation on caller-supplied, frozen feature panels.

A panel is (background, histories, currents). Targets are in adjacent pairs.
The input cohorts and registry are the caller's responsibility.
"""
from hashlib import sha256

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from neuroprivacy.fed_spbnp.background import KnowledgePackage, curvature_candidates, fit, hessian
from neuroprivacy.fed_spbnp.federated import Registry
from neuroprivacy.fed_spbnp.framework import restore, secure_background, serialize, updater

from .local_residual import solve
from .panels import calibration
from .statistics import summarize, units

LAMBDAS = (.001, .01, .1)
GAMMAS = (.003, .01, .03, .1, .3, 1., 3., 10., 30.)
RANKS = (2, 4, 8, 16, 32, 64)
METRICS = ("BA", "Brier", "AUROC")
POLICY = {
    "shared_probe_seed": 204218,
    "shared_probe_trials": 64,
    "inference": {"ba_noninferiority": -.03, "brier_noninferiority": .005, "mae_upper": .01},
}


def metrics(logits, labels):
    probability = expit(logits)
    return {
        "BA": float(np.mean([np.mean((probability[labels == k] >= .5) == bool(k)) for k in (0, 1)])),
        "Brier": float(np.mean((probability-labels)**2)),
        "AUROC": float(roc_auc_score(labels, probability)),
    }


def evaluate_head(head, days, budget):
    result, probabilities = [], []
    for day in days:
        logits, _, _ = calibration(day, budget).score(head, None)
        result.append(metrics(logits, day.y_test))
        probabilities.append(expit(logits))
    return np.array([np.mean([row[m] for row in result]) for m in METRICS]), np.concatenate(probabilities)


def score_delta(head, exact, days):
    metric, probability = evaluate_head(head, days, 8)
    return [*(metric - exact[0])[:2], float(np.mean(np.abs(probability - exact[1])))]


def development_grid(development_panels):
    tables = []
    for panel in development_panels:
        background, histories, currents = panel
        if len(background) != 12 or len(histories) != 6 or len(currents) != 6:
            raise ValueError('Development must use six registered development targets and twelve background participants')
        estimates = []
        for penalty in LAMBDAS:
            base = fit(background, penalty)
            dense = np.mean([hessian(group, base) for group in background], axis=0)
            curves = curvature_candidates(dense, RANKS, eigen_window=max(RANKS))
            updates = {r: updater(KnowledgePackage(base, np.zeros_like(base), curves[f'rank_{r}'],
                                                  len(background), penalty)) for r in RANKS}
            exact_scores, rank_scores, scalar_scores = [], [], []
            for history, days in zip(histories, currents, strict=True):
                exact = evaluate_head(fit([*background, history], penalty), days, 8)
                exact_scores.append(exact[0][1])
                rank_scores.append([score_delta(updates[r].fit(*history), exact, days) for r in RANKS])
                scalar_scores.append([score_delta(solve(history, base, g)[0], exact, days) for g in GAMMAS])
            estimates.append((float(np.mean(exact_scores)), np.mean(rank_scores, axis=0), np.mean(scalar_scores, axis=0)))
        tables.append(estimates)
    if not tables:
        raise ValueError('At least one development panel is required')
    exact, ranks, gammas = [np.mean([np.array([row[i] for row in table]) for table in tables], axis=0)
                            for i in range(3)]
    penalty_idx = min(range(len(LAMBDAS)), key=lambda i: (exact[i], -LAMBDAS[i]))
    rank_scores, gamma_scores = ranks[penalty_idx], gammas[penalty_idx]
    gates = POLICY['inference']

    def task(values):
        return values[0] > gates['ba_noninferiority'] and values[1] < gates['brier_noninferiority']

    eligible = [i for i, row in enumerate(rank_scores) if task(row) and row[2] <= gates['mae_upper']]
    rank_idx = eligible[0] if eligible else min(range(len(RANKS)), key=lambda i: (rank_scores[i, 2], RANKS[i]))
    scalar_eligible = [i for i, row in enumerate(gamma_scores) if task(row)]
    gamma_idx = min(scalar_eligible or range(len(GAMMAS)), key=lambda i: (gamma_scores[i, 2], GAMMAS[i]))
    selection = {'lambda': LAMBDAS[penalty_idx], 'rank': RANKS[rank_idx], 'gamma': GAMMAS[gamma_idx]}
    diagnostics = {'development_people': 6, 'background_people': 12, 'panels': len(tables),
                   'lambda_exact_C8_brier': dict(zip(map(str, LAMBDAS), exact.tolist(), strict=True)),
                   'candidate_fields': ['BA_delta', 'Brier_delta', 'probability_MAE'],
                   'rank_scores': dict(zip(map(str, RANKS), rank_scores.tolist(), strict=True)),
                   'scalar_scores': dict(zip(map(str, GAMMAS), gamma_scores.tolist(), strict=True)),
                   'rank_passed_development_point_gates': bool(eligible),
                   'scalar_passed_development_task_point_gates': bool(scalar_eligible)}
    return selection, diagnostics


def evaluate_panel(panel, selection, *, rounds=320):
    background, histories, currents = panel
    penalty = selection['lambda']
    if len(histories) != len(currents) or len(histories) < 4 or len(histories) % 2:
        raise ValueError('Evaluation requires complete reciprocal pairs and aligned sessions')
    registry = Registry(tuple(f'background-{i}' for i in range(len(background))), (),
                        tuple(f'target-{i}' for i in range(len(histories))))
    fixed, engineering = secure_background(registry, background, penalty, selection['rank'],
                                           rounds=rounds)
    package = fixed.package
    wire = serialize(package)
    deployed = restore(wire)
    update = updater(deployed)
    policy = POLICY
    rng = np.random.default_rng(policy['shared_probe_seed'])
    probe = rng.normal(size=(policy['shared_probe_trials'], len(deployed.head)))
    probe /= np.linalg.norm(probe, axis=1, keepdims=True)
    probe_probs = expit(probe @ deployed.head)
    exact_heads = [fit([*background, history], penalty) for history in histories]
    rows, exact_probe_mae, local_history_mae = [], [], []
    for index, (history, days) in enumerate(zip(histories, currents, strict=True)):
        partner = index ^ 1
        base = deployed.head
        heads = {'No History': base, 'Local-LR': solve(history, np.zeros_like(base), penalty)[0],
                 'Exact Shared': exact_heads[index], 'Scalar Anchor': solve(history, base, selection['gamma'])[0],
                 'Fed-S-PBNP': update.fit(*history), 'Matched History': update.fit(*histories[partner])}
        scored = {key: evaluate_head(head, days, 8) for key, head in heads.items()}
        exact = scored['Exact Shared'][1]
        rows.append({key: np.r_[metric, np.mean(np.abs(probability - exact))]
                     for key, (metric, probability) in scored.items()} | {
                         'No History C20': np.r_[evaluate_head(base, days, 20)[0], 0.]})
        local_history_mae.append(float(np.mean(np.abs(scored['Fed-S-PBNP'][1] - scored['Matched History'][1]))))
        exact_probe_mae.append(float(np.mean(np.abs(expit(probe @ exact_heads[index]) - expit(probe @ exact_heads[partner])))))
        if serialize(deployed) != wire or not np.array_equal(expit(probe @ deployed.head), probe_probs):
            raise RuntimeError('The shared artifact changed under target-history substitution')
    d = len(deployed.head)
    return rows, engineering | {'shared_package_sha256': sha256(wire).hexdigest(), 'package_invariant': True,
                                'shared_probe_max_delta': 0., 'shared_probe_count': len(probe),
                                'exact_shared_mean_probe_MAE': float(np.mean(exact_probe_mae)),
                                'own_vs_matched_local_MAE': float(np.mean(local_history_mae)),
                                'background_queries_during_target_fitting': 0,
                                'dimension': d, 'dense_curvature_bytes': d * d * 8,
                                'curvature_storage_reduction': 1 - engineering['curvature_array_bytes'] / (d * d * 8)}


def aggregate(rows):
    gates = POLICY['inference']

    def block(arm):
        return np.mean([[person[arm] for person in panel] for panel in rows], axis=0)

    def stats(array, names=METRICS):
        return {metric: summarize(units(array[:, i], True)) for i, metric in enumerate(names)}

    def task_gate(effects):
        return (effects['BA']['ci_low'] > gates['ba_noninferiority']
                and effects['Brier']['ci_high'] < gates['brier_noninferiority'])

    own, matched, none = map(block, ('Fed-S-PBNP', 'Matched History', 'No History'))
    scalar, exact, full_cal = map(block, ('Scalar Anchor', 'Exact Shared', 'No History C20'))
    names = (*METRICS, 'MAE_vs_Exact_Shared')
    arms = {key: stats(block(key), METRICS if key == 'No History C20' else names) for key in rows[0][0]}
    method = {key: stats(block(key) - exact, names) for key in ('Fed-S-PBNP', 'Scalar Anchor', 'Local-LR')}
    decisions = {key: {'task_noninferiority': task_gate(effect),
                       'prediction_fidelity': effect['MAE_vs_Exact_Shared']['ci_high'] <= gates['mae_upper']}
                 for key, effect in method.items()}
    calibration_effect = stats(own - full_cal)
    control = arms['No History C20']
    control_active = control['BA']['mean'] >= .55 and control['BA']['ci_low'] > .5 and control['Brier']['ci_high'] < .25
    return {'people': len(own), 'pairs': len(own) // 2, 'arms': arms, 'method_vs_exact': method, 'gates': decisions,
            'history': {'own_minus_no_history': stats(own - none), 'own_minus_matched_history': stats(own - matched),
                        'own_Brier_skill_vs_no_history': float(1 - own[:, 1].mean() / none[:, 1].mean()),
                        'own_Brier_skill_vs_matched_history': float(1 - own[:, 1].mean() / matched[:, 1].mean()),
                        'own_improved_fraction_vs_no_history': float(np.mean(own[:, 1] < none[:, 1])),
                        'own_improved_fraction_vs_matched_history': float(np.mean(own[:, 1] < matched[:, 1])),
                        'C8_own_minus_C20_no_history': calibration_effect,
                        'C20_control_active': control_active,
                        'calibration_substitution_pass': control_active and task_gate(calibration_effect)},
            'scalar_minus_structured_MAE': summarize(units(scalar[:, 3] - own[:, 3], True))}
