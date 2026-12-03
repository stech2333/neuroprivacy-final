"""Calibration, history dose, effective prior and covariance controls."""
from dataclasses import replace

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit

from neuroprivacy.fed_spbnp.background import curvature_candidates, fit, hessian
from neuroprivacy.fed_spbnp.framework import updater

from .local_residual import solve
from .panels import calibration, dose
from .sketch import nystrom_sketch
from .statistics import summarize, units

BUDGETS = (0, 4, 8, 12, 16, 20)
WEIGHTS = (1, 3, 6, 12, 50, 200)
COVERAGES = (.4, .6, .8, 1.)


def regular_cov(cov):
    d = cov.shape[-1]
    cov = cov / np.maximum(np.trace(cov, axis1=-2, axis2=-1)[:, None, None], 1e-12)
    return .9*cov + .1*np.eye(d)/d


def nll(logits, labels):
    return float(np.mean(np.logaddexp(0, logits) - labels * logits))


def metrics(logits, labels):
    prob = expit(logits)
    ba = np.mean([np.mean((prob[labels == k] >= .5) == bool(k)) for k in range(2)])
    return np.array([ba, np.mean((prob - labels)**2), nll(logits, labels)])


def local_head(update, package, history, current, k):
    x, y = history
    if k:
        c = calibration(current, k)
        x, y = np.concatenate((x,c.x_cal)), np.concatenate((y,c.y_cal))
    return update.fit(x,y) if len(y) else package.head


def selective(logits, labels):
    prob = expit(logits)
    confidence = np.abs(prob-.5)
    rank = np.argsort(-confidence,kind="stable")
    report = {}
    for fraction in COVERAGES:
        take = rank[:round(len(rank)*fraction)]
        report[str(fraction)] = {"BA": float(metrics(logits[take],labels[take])[0]),
                                  "coverage": len(take)/len(rank)}
    ids = np.minimum((10 * prob).astype(int),9)
    report["ECE"] = float(sum(abs(np.sum((prob-labels)[ids==k])) for k in range(10))/len(labels))
    return report


def calibration_controls(panel, package, gamma):
    groups, histories, currents = panel
    base = updater(package)
    scaled = {t: updater(replace(package, participants=t)) for t in WEIGHTS}
    smaller, coordinates, _ = nystrom_sketch(groups,package)
    sketch_update = updater(smaller)
    local_scores, changes, probabilities = [], [], []
    for own, days in zip(histories,currents,strict=True):
        if len(days)!=1:
            raise ValueError("This analysis expects one scoring session per return")
        day, = days
        labels = day.y_test
        empty = (own[0][:0],own[1][:0])
        score = {}
        for label, history in (("history",own),("no_history",empty)):
            for k in BUDGETS:
                head = local_head(base,package,history,day,k)
                score[f"{label}_{k}"] = metrics(day.x_test@head,labels)
        c8 = calibration(day,8)
        full = base.fit(*own)
        structured, *_ = c8.score(full,None)
        scalar, *_ = c8.score(solve(own,package.head,gamma)[0],None)
        approximate, *_ = c8.score(sketch_update.fit(*own),None)
        exact, *_ = c8.score(fit([*groups,own],package.penalty),None)
        score["v7_C8"] = metrics(structured,labels)
        score["v7_C20_no_history"] = metrics(calibration(day,20).score(package.head,None)[0],labels)
        score["v7_C8_no_history"] = metrics(c8.score(package.head,None)[0],labels)
        score["sketch_C8"] = metrics(approximate,labels)
        score["sketch_delta_vs_structured"] = np.array([np.mean(abs(expit(approximate)-expit(structured)))])
        score["sketch_mae_to_joint"] = np.array([np.mean(abs(expit(approximate)-expit(exact)))])
        head_moves = []
        for t, fit_t in scaled.items():
            new = fit_t.fit(*own)
            score[f"tau_{t}"] = metrics(c8.score(new,None)[0],labels)
            head_moves.append(np.linalg.norm(new-package.head))
        changes.append(head_moves)
        local_scores.append(score)
        probabilities.append((structured,scalar,labels))
    arms = {key: stats(np.asarray([row[key] for row in local_scores]))
            for key in local_scores[0]}
    a, b, labels = np.concatenate([np.stack(row) for row in probabilities], axis=1)
    return {"arms": arms, "head_change": np.mean(changes, axis=0).tolist(),
            "prior_weights": WEIGHTS, "sketch_coordinates": coordinates,
            "selective": {"structured": selective(a, labels), "scalar": selective(b, labels)}}


def stats(rows):
    labels = ("probability_MAE",) if rows.shape[1] == 1 else ("BA","Brier","NLL")
    return {label: summarize(units(rows[:,i],True)) for i,label in enumerate(labels)}


def history_controls(panel, package):
    groups,histories,currents=panel
    update=updater(package)
    dense=np.mean([hessian(x,package.head) for x in groups],axis=0)
    ranks=(2,4,8,16,32,64)
    variants=curvature_candidates(dense,ranks)
    ranked={r: updater(replace(package,curvature=variants[f"rank_{r}"])) for r in ranks}
    rows=[]
    for own,days in zip(histories,currents,strict=True):
        day,=days
        c8=calibration(day,8)
        labels=day.y_test
        head=update.fit(*own)
        exact=fit([*groups,own],package.penalty)
        joint=expit(c8.score(exact,None)[0])
        candidates=tuple(np.linspace(0,1,5))
        blend=lambda alpha:package.head+alpha*(head-package.head)
        alpha=min(candidates,key=lambda a:np.mean((expit(c8.x_cal@blend(a))-c8.y_cal)**2)+.001*a*a)
        score=lambda c,h:metrics(c.score(h,None)[0],labels)
        values={"gate_minus_full":score(c8,blend(alpha))-score(c8,head),
                "gate_disabled":np.array([float(alpha==0)])}
        for k in (8,12,16,20):
            ck=calibration(day,k)
            values[f"H0_C{k}"]=score(ck,package.head)
            values[f"H40_C{k}"]=score(ck,head)
        for size in (20,40):
            values[f"H{size}_minus_H0_C8"]=score(c8,update.fit(*dose(own,size)))-values["H0_C8"]
        for rank,var in ranked.items():
            p=expit(c8.score(var.fit(*own),None)[0])
            values[f"rank_{rank}_MAE"]=np.array([np.mean(abs(p-joint))])
        rows.append(values)
    return {key: (float(np.mean([row[key] for row in rows])) if key == 'gate_disabled'
                  else stats(np.asarray([row[key] for row in rows]))) for key in rows[0]}


def power(c,m):
    values,vec=eigh(c)
    return (vec * np.maximum(values,1e-10)**m) @ vec.T


def align(cal,test,ref):
    def norm_cov(matrices):
        return matrices / np.trace(matrices,axis1=1,axis2=2)[:,None,None]
    anchor = regular_cov(cal).mean(axis=0)
    a = power(ref,.5) @ power(anchor,-.5)
    return tuple(a @ norm_cov(x) @ a.T for x in (cal,test))


def scores_with_alignment(package, histories, currents, covariance, encode, reference, paired):
    fit=updater(package)
    changes=[]
    for own,days,covdays in zip(histories,currents,covariance,strict=True):
        heads=fit.fit(*own)
        people=[]
        for current,(c,u) in zip(days,covdays,strict=True):
            a,b=align(c,u,reference)
            (xc,rc),(xu,ru)=encode(a),encode(b)
            centered=replace(current,x_cal=xc,x_test=xu,residual_cal=rc,residual_test=ru)
            old=metrics(current.score(heads,None)[0],current.y_test)
            new=metrics(centered.score(heads,None)[0],current.y_test)
            people.append(new-old)
        changes.append(np.mean(people,axis=0))
    rows=np.asarray(changes)
    if paired:
        return stats(rows)
    return {key:summarize(rows[:,i]) for i,key in enumerate(("BA","Brier","NLL"))}


def rolling_history_scores(package, initial_history, sessions, budget=8):
    """Score fixed and rolling policies in chronological order for one local user.

    Each session supplies its eligible labeled calibration block and held-out
    block. Labels from a scoring block enter rolling history only after that
    session has been scored. BA, Brier and NLL are returned for each policy.
    """
    personalize = updater(package)
    initial_x, initial_y = initial_history
    fixed = personalize.fit(initial_x, initial_y)
    rolling_x, rolling_y = initial_x, initial_y
    scores = []
    for day in sessions:
        c = calibration(day, budget)
        rolling = personalize.fit(rolling_x, rolling_y)
        scores.append((metrics(c.score(fixed)[0], day.y_test),
                       metrics(c.score(rolling)[0], day.y_test)))
        rolling_x = np.vstack((rolling_x, day.x_cal, day.x_test))
        rolling_y = np.concatenate((rolling_y, day.y_cal, day.y_test))
    return np.asarray(scores)


def scalp_sensitivity(covariance, encode, directions, step=1e-4):
    """Normalized sensor sensitivity of fixed directions at a reference covariance."""
    covariance = np.asarray(covariance)
    directions = np.atleast_2d(directions)
    sensitivities = []
    for sensor in range(len(covariance)):
        gain = np.ones(len(covariance))
        gain[sensor] = np.exp(step)
        plus = encode((gain[:, None] * covariance * gain)[None, :, :])
        inverse = 1 / gain
        minus = encode((inverse[:, None] * covariance * inverse)[None, :, :])
        derivative = (np.asarray(plus)[0] - np.asarray(minus)[0]) / (2 * step)
        sensitivities.append(np.abs(directions @ derivative))
    values = np.asarray(sensitivities).T
    totals = values.sum(axis=1, keepdims=True)
    return np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)


def fit_matched_projection(development_groups, rank=128):
    """Fit PCA on development rows in the original intercept-augmented coordinates."""
    rows = np.concatenate([x[:, :-1] / x[:, -1, None] for x, _ in development_groups])
    mean = rows.mean(axis=0)
    _, singular, directions = np.linalg.svd(rows - mean, full_matrices=False)
    if rank <= 0 or np.sum(singular > singular[0] * 1e-10) < rank:
        raise ValueError("Requested dimension exceeds the development data rank")

    def project(x):
        features = (x[:, :-1] / x[:, -1, None] - mean) @ directions[:rank].T
        augmented = np.column_stack((features, np.ones(len(features))))
        return augmented / np.maximum(1., np.linalg.norm(augmented, axis=1, keepdims=True))

    return project
