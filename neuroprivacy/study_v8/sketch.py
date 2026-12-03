"""Curvature sketches, single-query wire measurement and optimizer diagnostics."""
from dataclasses import replace

import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import minimize
from scipy.special import expit

from neuroprivacy.fed_spbnp.background import Curvature, fit
from neuroprivacy.fed_spbnp.federated import BackgroundClient, Registry
from neuroprivacy.fed_spbnp.flower_secagg import LocalSecAggPlus
from neuroprivacy.fed_spbnp.framework import central_background, updater

from .panels import calibration
from .statistics import summarize, units

SEED = 204820


def nystrom_sketch(background, package, oversample=8, power_iters=0, seed=SEED):
    """Nystrom sketch with optional subspace power iterations (Tropp et al., 2017)."""
    d, r = package.curvature.basis.shape
    l = r + oversample
    omega = np.random.default_rng(seed).normal(size=(d, l))

    def matmul_H(M):
        y = np.zeros_like(M)
        for x, _ in background:
            p = expit(x @ package.head)
            w = p * (1.0 - p) / len(x)
            y += x.T @ (w[:, None] * (x @ M))
        return y / len(background)

    diagonal = np.zeros(d)
    for x, _ in background:
        p = expit(x @ package.head)
        w = p * (1.0 - p) / len(x)
        diagonal += (x * x).T @ w
    diagonal /= len(background)

    # Power iterations: each round multiplies H_B * Q (1 SecAgg query of d*l coords)
    Q = omega
    queries = 0
    for _ in range(power_iters):
        Y_tmp = matmul_H(Q)
        queries += 1
        Q, _ = qr(Y_tmp, mode="economic")
    # Final Nystrom query: Y = H_B * Q (plus diagonal on the same query)
    Y = matmul_H(Q)
    queries += 1
    B = Q.T @ Y
    vals, vec = eigh(0.5 * (B + B.T), check_finite=False)
    keep = vals > vals[-1] * 1e-10
    factor = (Y @ vec[:, keep]) / np.sqrt(vals[keep])
    u, sigma, _ = np.linalg.svd(factor, full_matrices=False)
    u, value = u[:, :r], sigma[:r] ** 2
    curve = Curvature(
        f"sketch_p{oversample}_q{power_iters}",
        diagonal=np.maximum(diagonal - (u * u) @ value, 0.0),
        basis=u,
        eigenvalues=value,
    )
    coords = queries * d * l + d
    return replace(package, curvature=curve), coords, queries


def payload(client, head, omega):
    x = client.features
    p = expit(x @ head)
    w = p * (1-p) / len(x)
    return np.column_stack((x.T @ (w[:,None] * (x @ omega)), (x*x).T @ w))


def compare_sketches(panel, penalty, rank):
    """Power-iterated vs oversampled curvature sketch comparison."""
    configs = [
        ("sketch_p8_q0", 8, 0),
        ("sketch_p32_q0", 32, 0),
        ("sketch_p8_q1", 8, 1),
    ]
    lam = penalty
    groups, histories, currents = panel
    head = fit(groups, lam)
    pkg = central_background(groups, head, lam, rank).package
    exact_upd = updater(pkg)
    d = len(head)

    variants = {}
    for vname, ov, q in configs:
        sk_pkg, coords, queries = nystrom_sketch(groups, pkg, oversample=ov, power_iters=q)
        variants[vname] = (updater(sk_pkg), coords, queries)

    rows_exact_ba, rows_exact_br = [], []
    rows_struct_ba, rows_struct_br, rows_struct_mae = [], [], []
    v_rows = {vname: {"ba": [], "br": [], "mae_joint": [], "mae_struct": []} for vname, _, _ in configs}

    for own, days in zip(histories, currents, strict=True):
        day, = days
        c8 = calibration(day, 8)
        y = day.y_test
        p_joint = expit(c8.score(fit([*groups, own], lam), None)[0])
        p_struct = expit(c8.score(exact_upd.fit(*own), None)[0])

        def sc(prob):
            ba = float(np.mean([np.mean((prob[y == k] >= 0.5) == bool(k)) for k in range(2)]))
            br = float(np.mean((prob - y) ** 2))
            return ba, br

        j_ba, j_br = sc(p_joint)
        s_ba, s_br = sc(p_struct)
        rows_exact_ba.append(j_ba)
        rows_exact_br.append(j_br)
        rows_struct_ba.append(s_ba - j_ba)
        rows_struct_br.append(s_br - j_br)
        rows_struct_mae.append(float(np.mean(np.abs(p_struct - p_joint))))

        for vname, (v_upd, _, _) in variants.items():
            p_sk = expit(c8.score(v_upd.fit(*own), None)[0])
            v_ba, v_br = sc(p_sk)
            v_rows[vname]["ba"].append(v_ba - j_ba)
            v_rows[vname]["br"].append(v_br - j_br)
            v_rows[vname]["mae_joint"].append(float(np.mean(np.abs(p_sk - p_joint))))
            v_rows[vname]["mae_struct"].append(float(np.mean(np.abs(p_sk - p_struct))))

    res = {
        "head_dimension": d,
        "rank": rank,
        "dense_coordinates": d * d,
        "exact_structured": {
            "queries": 1,
            "coordinates": d * d,
            "ba_minus_joint": summarize(units(np.asarray(rows_struct_ba), True)),
            "brier_minus_joint": summarize(units(np.asarray(rows_struct_br), True)),
            "mae_to_joint": summarize(units(np.asarray(rows_struct_mae), True)),
        },
    }
    for vname, (_, coords, queries) in variants.items():
        vr = v_rows[vname]
        res[vname] = {
            "queries": queries,
            "coordinates": int(coords),
            "compression_vs_dense": float(1.0 - coords / (d * d)),
            "ba_minus_joint": summarize(units(np.asarray(vr["ba"]), True)),
            "brier_minus_joint": summarize(units(np.asarray(vr["br"]), True)),
            "mae_to_joint": summarize(units(np.asarray(vr["mae_joint"]), True)),
            "mae_to_structured": summarize(units(np.asarray(vr["mae_struct"]), True)),
        }
    return res


def compare_optimizers(panel, penalty, rank):
    """Communication-efficient background optimization: L-BFGS vs 320-round AGD."""
    lam = penalty
    groups, histories, currents = panel
    d = groups[0][0].shape[1]
    m = len(groups)

    def loss_and_grad(w):
        val = 0.5 * lam * float(np.dot(w, w))
        g = lam * w.copy()
        for x, y in groups:
            z = x @ w
            val += float(np.mean(np.logaddexp(0.0, z) - y * z)) / m
            g += (x.T @ (expit(z) - y)) / (len(y) * m)
        return val, g

    # Reference exact solution (high precision)
    w_ref = fit(groups, lam)

    # Original 320-round strongly-convex Nesterov AGD (matching fed_spbnp.py)
    L = 0.25 + lam
    step = 1.0 / L
    q_sc = np.sqrt(lam / L)
    mom = (1.0 - q_sc) / (1.0 + q_sc)
    w = np.zeros(d)
    y_acc = np.zeros(d)
    agd_trace = []
    for _ in range(320):
        _, g = loss_and_grad(y_acc)
        w_next = y_acc - step * g
        y_acc = w_next + mom * (w_next - w)
        w = w_next
        _, g_w = loss_and_grad(w)
        agd_trace.append(float(np.linalg.norm(g_w)))
    w_agd = w.copy()
    agd_final_res = agd_trace[-1]

    # Server-side L-BFGS using ONLY the exact same mean-gradient oracle
    eval_count = [0]
    lbfgs_rounds_to_tol = {}
    tolerances = (1e-5, 2.61e-6, 1e-6)
    w_at_tol = {}

    def fun_counted(wv):
        eval_count[0] += 1
        v, g = loss_and_grad(wv)
        gnorm = float(np.linalg.norm(g))
        for tol in tolerances:
            if tol not in lbfgs_rounds_to_tol and gnorm <= tol:
                lbfgs_rounds_to_tol[tol] = eval_count[0]
                w_at_tol[tol] = wv.copy()
        return v, g

    sol = minimize(
        fun_counted,
        np.zeros(d),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-7, "ftol": 0.0, "maxiter": 200, "maxcor": 10},
    )
    w_lbfgs = w_at_tol.get(2.61e-6, sol.x)
    rounds_match = lbfgs_rounds_to_tol.get(2.61e-6, eval_count[0])

    # Downstream probability difference at C8 between L-BFGS (at matched residual) and AGD-320
    pkg_agd = central_background(groups, w_agd, lam, rank).package
    pkg_lbfgs = central_background(groups, w_lbfgs, lam, rank).package
    u_agd, u_lbfgs = updater(pkg_agd), updater(pkg_lbfgs)
    maes = []
    for own, days in zip(histories, currents, strict=True):
        day, = days
        c8 = calibration(day, 8)
        p1 = expit(c8.score(u_agd.fit(*own), None)[0])
        p2 = expit(c8.score(u_lbfgs.fit(*own), None)[0])
        maes.append(float(np.mean(np.abs(p1 - p2))))

    return {
        "head_dimension": d,
        "lambda": lam,
        "agd_320_stationarity_residual": agd_final_res,
        "agd_320_head_dist_to_ref": float(np.linalg.norm(w_agd - w_ref)),
        "lbfgs_queries_to_1e-5": int(lbfgs_rounds_to_tol.get(1e-5, eval_count[0])),
        "lbfgs_queries_to_2.61e-6": int(rounds_match),
        "lbfgs_queries_to_1e-6": int(lbfgs_rounds_to_tol.get(1e-6, eval_count[0])),
        "query_reduction_factor_vs_320": float(320.0 / rounds_match),
        "head_dist_lbfgs_vs_agd": float(np.linalg.norm(w_lbfgs - w_agd)),
        "downstream_C8_prob_MAE": float(np.mean(maes)),
        "downstream_C8_prob_MAE_max": float(np.max(maes)),
    }


def measure_sketch_query(groups, package):
    """Serialize and measure one full-roster offline Flower curvature query."""
    d, r = package.curvature.basis.shape
    omega = np.random.default_rng(SEED).normal(size=(d, r+8))

    class SketchClient(BackgroundClient):
        def statistic(self, query, head):
            if query == "hessian":
                return payload(self, head, omega)
            return super().statistic(query, head)

    registry = Registry(tuple(f"background-{i}" for i in range(len(groups))), (), ())
    clients = [SketchClient(key, registry, *group)
               for key, group in zip(registry.background, groups, strict=True)]
    protocol = LocalSecAggPlus(registry, clients, clipping_range=1+1e-12)
    head = package.head
    estimated = protocol.mean("hessian", head)
    reference = np.mean([payload(client, head, omega) for client in clients], axis=0)
    error = float(np.max(np.abs(estimated-reference)))
    if error > protocol.quantization_step or protocol.completed_queries != 1:
        raise RuntimeError("Sketch query did not match the reference")
    return {"wire_bytes": protocol.serialized_bytes, "queries": protocol.completed_queries,
            "max_absolute_quantization_error": error, "sketch_coordinates": estimated.size,
            "dense_coordinates": d*d}
