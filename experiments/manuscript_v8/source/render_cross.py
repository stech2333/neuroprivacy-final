"""Typeset the cross-representation study from frozen aggregate results."""
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FixedLocator, FixedFormatter
from make_figures import (PAPER, BLUE, OCHRE, TEAL, GREY, PURPLE, INK, SLATE, MUTED, LINE, ZEBRA,
                          BORDER, save, series, study, architecture, read_json, interval, title, zebra_rows)
from make_tables import write

DATA = PAPER / "source_data/cross_encoder"
KEYS = ["OpenBMI_CBraMod", "OpenBMI_EEGPT", "Stieger_TS", "Stieger_EEGPT"]
NAMES = [name.replace("_", " / ") for name in KEYS]
COLORS = [BLUE, PURPLE, TEAL, OCHRE]
METHOD = "Fed-S-PBNP"
MAE = "MAE_vs_Exact_Shared"


def inputs():
    results, configs, exposure = [], [], []
    for key in KEYS:
        cohort, encoder = key.split("_")
        file = DATA / f"{key}_freeze.json"
        cfg = read_json(file)
        result = read_json(DATA / f"{key}_result.json")
        pair = read_json(DATA / f"{cohort}_paired_privacy_comparison.json")
        fingerprint = hashlib.sha256(file.read_bytes()).hexdigest()
        if result["freeze_sha256"] != fingerprint or pair["freezes"][encoder] != fingerprint:
            raise ValueError(f"Freeze mismatch for {key}")
        if result["selection"] != cfg["selection"]:
            raise ValueError(f"Selection mismatch for {key}")
        results.append(result)
        configs.append(cfg)
        exposure.append(pair["EEGPT" if encoder == "EEGPT" else "comparator"]["mean_and_97_5pct_pair_bootstrap"])
    return results, configs, exposure


def labels(ax, names=NAMES):
    zebra_rows(ax, len(names))
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - .48, -.52)
    ax.grid(axis="x", color=LINE, linewidth=.5, zorder=0)


def forest(ax, rows, xlabel, scale=1, boundary=None, flip=False, names=NAMES, color=TEAL):
    labels(ax, names)
    for i, row in enumerate(rows):
        if flip:
            row = dict(mean=-row["mean"], ci_low=-row["ci_high"], ci_high=-row["ci_low"])
        interval(ax, row, i, color, scale)
    ax.set_xlabel(xlabel)
    if boundary is not None:
        ax.axvline(boundary, color=OCHRE if boundary else "#94A3B8", ls="--", lw=.95, zorder=2)


def boot(row):
    lo, hi = row["pair_bootstrap_ci"]
    return dict(mean=row["mean"], ci_low=lo, ci_high=hi)


def history_plot(results):
    fig, grid = plt.subplots(3, 2, figsize=(7.2, 6.35), layout="constrained")
    t, own, other, people, ba, bs = grid.flat

    # Panel a: Bespoke editorial trial-pill matrix (20 trials vs 8 retained + 12 saved)
    title(t, "a", "Offset calibration budget")
    t.set(xlim=(0, 29.8), ylim=(-2.08, 1.85))
    t.axis("off")
    # Row 1: Without history (20 filled cool-slate pills)
    t.text(0, 1.38, "Without history (H0)", color=INK, fontsize=7.4, weight="bold", va="bottom")
    for k in range(20):
        t.add_patch(FancyBboxPatch((k * 1.06 + .08, .76), .76, .44,
                                   boxstyle="round,pad=0.02,rounding_size=0.14",
                                   fc=GREY, ec="none", alpha=.85))
    t.text(22.1, .98, "20 trials", va="center", fontsize=7.6, weight="bold", color=SLATE)

    # Row 2: With 40 earlier trials (8 emerald pills + 12 dashed saved slots)
    t.text(0, .20, "With 40 earlier trials (H40)", color=INK, fontsize=7.4, weight="bold", va="bottom")
    for k in range(20):
        if k < 8:
            t.add_patch(FancyBboxPatch((k * 1.06 + .08, -.42), .76, .44,
                                       boxstyle="round,pad=0.02,rounding_size=0.14",
                                       fc=TEAL, ec="none", alpha=.94))
        else:
            t.add_patch(FancyBboxPatch((k * 1.06 + .08, -.42), .76, .44,
                                       boxstyle="round,pad=0.02,rounding_size=0.14",
                                       fc="#ECF7F4", ec="#99CFC2", lw=.65, ls="--"))
    t.text(22.1, -.20, "8 trials", va="center", fontsize=7.6, weight="bold", color=TEAL)

    # Editorial summary callout banner
    t.add_patch(FancyBboxPatch((.08, -1.88), 29.2, 1.08,
                               boxstyle="round,pad=0.05,rounding_size=0.18",
                               fc="#ECF7F4", ec="#B8DED5", lw=.75))
    t.text(.75, -1.34, "−60%", fontsize=12.4, weight="bold", color=TEAL, va="center")
    t.text(6.9, -1.13, "12 fewer calibration trials",
           fontsize=7.0, weight="bold", color=INK, va="center")
    t.text(6.9, -1.56, "BA & Brier margins met in all four pipelines",
           fontsize=6.0, color=SLATE, va="center")

    hist = [r["history"] for r in results]
    for ax, k, letter, heading, xlim in (
        (own, "own_minus_no_history", "b", "Own versus no history", (-.6, 10.3)),
        (other, "own_minus_matched_history", "c", "Own versus partner history", (-1.1, 13.4)),
    ):
        title(ax, letter, heading)
        ax.axvspan(0, xlim[1], facecolor=PURPLE, alpha=.045, zorder=0)
        forest(ax, [h[k]["Brier"] for h in hist], r"Brier gain ($\times 10^{-3}$)", 1000,
               boundary=0, flip=True, color=PURPLE)
        ax.set_xlim(*xlim)

    title(people, "d", "Participants with gains")
    labels(people)
    for i, h in enumerate(hist):
        x = 100 * h["own_improved_fraction_vs_no_history"]
        people.barh(i, 100, color="#EEF2F6", height=.50, zorder=1)
        people.barh(i, x, color=TEAL, height=.50, alpha=.90, zorder=3)
        people.text(x + 2.0, i, f"{x:.1f}%", va="center", fontsize=7.2, weight="bold", color=INK, zorder=5)
    people.axvline(50, color="#94A3B8", ls=":", lw=.85, zorder=2)
    people.set(xlim=(0, 104), xlabel="Participants improved (%)")

    title(ba, "e", "C8 versus C20 · accuracy")
    title(bs, "f", "C8 versus C20 · Brier")
    ba.axvspan(-3.55, -3.0, facecolor=OCHRE, alpha=.09, zorder=0)
    bs.axvspan(5.0, 5.75, facecolor=OCHRE, alpha=.09, zorder=0)
    for ax, m, scale, bound, xlabel, mtext, mha, mva, my, moff in (
        (ba, "BA", 100, -3, "BA difference (pp)", "Margin\n(−3 pp)", "left", "top", -0.44, 0.14),
        (bs, "Brier", 1000, 5, r"Brier difference ($\times 10^{-3}$)", "Margin\n(+5)", "right", "bottom", 3.40, -0.22),
    ):
        forest(ax, [h["C8_own_minus_C20_no_history"][m] for h in hist], xlabel, scale, boundary=bound)
        ax.axvline(0, color="#94A3B8", ls=":", lw=.85, zorder=1)
        ax.text(bound + moff, my, mtext, color=OCHRE, fontsize=6.2, weight="bold",
                ha=mha, va=mva, linespacing=1.08)
    ba.set_xlim(-3.55, 4.45)
    bs.set_xlim(-7.6, 5.75)
    save(fig, 2)


def exposure_plot(exposure):
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.15), layout="constrained")
    roles, contrast, association, adapted = grid.flat

    title(roles, "a", "Source accuracy by record role")
    roles.axvspan(38, 50, facecolor="#94A3B8", alpha=.06, zorder=0)
    labels(roles)
    for i, record in enumerate(exposure):
        for tag, off, color, m in (("H", -.21, OCHRE, "o"), ("W", 0, BLUE, "s"), ("R", .21, GREY, "^")):
            interval(roles, boot(record[tag + "_concordance"]), i + off, color, 100, m, ms=5.0, lw=1.7)
    roles.set_ylim(len(NAMES) + .30, -.56)
    roles.set(xlabel="Pairwise source accuracy (%)", xlim=(38, 104))
    roles.axvline(50, ls="--", color="#94A3B8", lw=.9, zorder=2)
    roles.text(49.0, -0.46, "Chance", ha="right", va="top", fontsize=6.1, color=MUTED, weight="bold")
    roles.legend(
        handles=[Line2D([], [], marker=m, color=c, markeredgecolor="white", markeredgewidth=.7,
                        ls="", ms=5.2, label=t)
                 for t, m, c in (("H (fitted)", "o", OCHRE), ("W (same-session)", "s", BLUE), ("R (later)", "^", GREY))],
        loc="lower center", ncol=3, fontsize=5.8, columnspacing=.65, handlelength=.9,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    title(contrast, "b", "Pipeline difference in H − W")
    diff = [read_json(DATA / f"{cohort}_paired_privacy_comparison.json")["EEGPT_minus_baseline"]["mean_and_97_5pct_pair_bootstrap"]
            for cohort in ("OpenBMI", "Stieger")]
    diff_rows = [boot(x["H_minus_W_concordance"]) for x in diff]
    contrast.axvspan(0, 48, facecolor=OCHRE, alpha=.045, zorder=0)
    forest(contrast, diff_rows, "EEGPT − comparator in H − W (pp)", 100, 0, names=["OpenBMI", "Stieger"], color=OCHRE)
    contrast.set_ylim(1.55, -.58)
    for i, r in enumerate(diff_rows):
        v = 100 * r["mean"]
        txt = f"{v:+.1f} pp".replace("-", "−")
        contrast.text(v, i - .18, txt, ha="center", va="bottom", fontsize=6.8, color=OCHRE, weight="bold")

    title(association, "c", "Task scores and fitted-record exposure")
    offsets = [(-8, 1), (7, -1), (7, 2), (-8, -1)]
    for i, cohort_color in enumerate((BLUE, TEAL)):
        pts = exposure[2 * i:2 * i + 2]
        xs = [100 * x["BA"]["mean"] for x in pts]
        ys = [100 * x["H_minus_W_concordance"]["mean"] for x in pts]
        association.plot(xs, ys, "-", lw=1.6, color=cohort_color, alpha=.65, zorder=2)
        for j in range(2):
            label = ("OB " if i == 0 else "ST ") + NAMES[2 * i + j].split(" / ")[1]
            dx, dy = offsets[2 * i + j]
            association.plot(xs[j], ys[j], ("s", "o")[j], color=cohort_color, ms=6.6,
                             markeredgecolor="white", markeredgewidth=1.0, zorder=5)
            association.annotate(label, (xs[j], ys[j]), xytext=(dx, dy), textcoords="offset points",
                                 ha=("right" if dx < 0 else "left"), va="center",
                                 fontsize=6.7, color=INK, weight="bold")
    association.text(70.55, 1.5, "Higher accuracy,\nlower exposure " + r"$\searrow$",
                     ha="right", va="bottom", fontsize=6.0, color=TEAL, style="italic", linespacing=1.15)
    association.set(xlabel="Task BA (%)", ylabel="H − W (pp)", xlim=(61.5, 71.0), ylim=(-2.5, 51.0))
    association.grid(color=LINE, linewidth=.5, zorder=0)
    association.legend(
        handles=[Line2D([], [], marker="o", color=INK, markeredgecolor="white", markeredgewidth=.7,
                        ls="", ms=5.2, label="EEGPT"),
                 Line2D([], [], marker="s", color=INK, markeredgecolor="white", markeredgewidth=.7,
                        ls="", ms=5.2, label="Comparator (CBraMod / TS)")],
        loc="upper right", fontsize=5.8, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    title(adapted, "d", "Effect of encoder adaptation")
    rows = series("encoder_depth.csv")
    ad_rows = [{k: float(row[k]) for k in ("mean", "ci_low", "ci_high")} for row in rows]
    adapted.axvspan(0, 51, facecolor=OCHRE, alpha=.045, zorder=0)
    forest(adapted, ad_rows, "Adapted − frozen in H − W (pp)", 100, 0, names=[r["cohort"] for r in rows], color=OCHRE)
    adapted.set_ylim(1.55, -.58)
    for i, r in enumerate(ad_rows):
        v = 100 * r["mean"]
        adapted.text(v, i - .18, f"+{v:.1f} pp", ha="center", va="bottom", fontsize=6.8, color=OCHRE, weight="bold")
    save(fig, 3)


def joint_plot(results):
    fig, grid = plt.subplots(3, 2, figsize=(7.2, 6.5), layout="constrained")
    matched, local, joint, ba, bs, mae = grid.flat

    title(matched, "a", "Matched H40 · tangent space")
    archive = series("opt_rank.csv")
    names = ["Stieger", "NETBCI"]
    matched.axvspan(44, 50, facecolor=TEAL, alpha=.05, zorder=0)
    labels(matched, names)
    for i, name in enumerate(names):
        exact = next(x for x in archive if x["cohort"] == name and x["arm"] == "Exact shared")
        fixed = next(x for x in archive if x["cohort"] == name and x["arm"] == METHOD)
        exact_pct, fixed_pct = 100 * float(exact["mean"]), 100 * float(fixed["mean"])
        interval(matched, exact, i - .13, OCHRE, 100, "s", ms=5.6, lw=2.0)
        matched.plot(fixed_pct, i + .17, "o", color=TEAL, ms=5.8,
                     markeredgecolor="white", markeredgewidth=.95, zorder=5)
        matched.text(exact_pct, i - .28, f"{exact_pct:.2f}%", ha="center", va="bottom",
                     fontsize=6.8, color=OCHRE, weight="bold")
        matched.text(fixed_pct + 2.4, i + .17, f"{fixed_pct:.2f}%", ha="left", va="center",
                     fontsize=6.7, color=TEAL, weight="bold")
    matched.set(xlabel="Pairwise source accuracy (%)", xlim=(44, 102), ylim=(1.64, -.64))
    matched.axvline(50, ls="--", color=TEAL, lw=.85, alpha=.8, zorder=2)
    matched.legend(
        handles=[
            Line2D([], [], color=OCHRE, marker="s", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.3, label="Exact shared"),
            Line2D([], [], color=TEAL, marker="o", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.3, label="History-invariant head"),
        ],
        loc="lower right", ncol=1, fontsize=6.0, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    title(local, "b", "Response to a history swap")
    panels = [e for r in results for e in r["engineering"]]
    if any(not e["package_invariant"] or e["shared_probe_count"] != 64 or
           e["shared_probe_max_delta"] != 0 for e in panels):
        raise ValueError("History swap receipts disagree with the shared summary")
    labels(local, ["OB CB 1", "OB CB 2", "OB CB 3", "OB EEGPT", "ST TS", "ST EEGPT"])
    for i, e in enumerate(panels):
        v = 1000 * e["own_vs_matched_local_MAE"]
        local.plot([0, v], [i, i], color=PURPLE, lw=1.6, alpha=.32, solid_capstyle="round", zorder=2)
        local.plot(0, i, "o", color=TEAL, ms=5.4, markeredgecolor="white", markeredgewidth=.85, zorder=5)
        local.plot(v, i, "^", color=PURPLE, ms=6.0, markeredgecolor="white", markeredgewidth=.85, zorder=5)
    local.axvline(0, color=TEAL, ls=":", lw=.8, alpha=.7, zorder=1)
    local.set(xlabel=r"Mean absolute probability change ($\times 10^{-3}$)", xlim=(-2.4, 48.0), ylim=(5.65, -.58))
    local.legend(
        handles=[
            Line2D([], [], color=PURPLE, marker="^", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.6, label="Local EEG"),
            Line2D([], [], color=TEAL, marker="o", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.2, label="Shared probes (0, n = 64)"),
        ],
        loc="upper right", fontsize=5.8, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    title(joint, "c", "Shared change and decoding utility")
    joint.axvspan(-2.4, 1.0, facecolor=TEAL, alpha=.06, zorder=0)
    joint_offsets = {
        "OB CB": (6, 0, "left", "center"),
        "OB EEGPT": (6, 3, "left", "bottom"),
        "ST TS": (0, 7, "center", "bottom"),
        "ST EEGPT": (0, -10, "center", "top"),
    }
    for r, c, label in zip(results, COLORS, ["OB CB", "OB EEGPT", "ST TS", "ST EEGPT"]):
        x = 1000 * np.mean([e["exact_shared_mean_probe_MAE"] for e in r["engineering"]])
        y = [100 * r["arms"][k]["BA"]["mean"] for k in (METHOD, "Exact Shared")]
        # Directional arrow from Exact Shared (square) -> Fed-S-PBNP (circle at x=0)
        joint.add_patch(FancyArrowPatch(
            (x, y[1]), (0, y[0]),
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=c, lw=1.35, alpha=.78, shrinkA=4.5, shrinkB=5.0, zorder=3,
        ))
        joint.plot(0, y[0], "o", color=c, ms=6.0, markeredgecolor="white", markeredgewidth=.9, zorder=5)
        joint.plot(x, y[1], "s", color=c, ms=5.8, markeredgecolor="white", markeredgewidth=.9, zorder=5)
        dx, dy, ha, va = joint_offsets[label]
        joint.annotate(label, (x, y[1]), xytext=(dx, dy), textcoords="offset points",
                       ha=ha, va=va, fontsize=6.5, color=INK, weight="bold")
    joint.axvline(0, color=TEAL, ls=":", lw=.85, zorder=1)
    joint.set(xlabel=r"Shared probe change ($\times 10^{-3}$)", ylabel="BA (%)", xlim=(-2.4, 35.8), ylim=(64.35, 68.42))
    joint.grid(color=LINE, linewidth=.5, zorder=0)
    joint.legend(
        handles=[
            Line2D([], [], color=INK, marker="o", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.3, label="Fed-S-PBNP (local)"),
            Line2D([], [], color=INK, marker="s", markeredgecolor="white", markeredgewidth=.7,
                   ls="", ms=5.3, label="Exact shared"),
        ],
        loc="upper right", fontsize=5.9, handlelength=1.0,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    ba.axvspan(-3.45, -3.0, facecolor=OCHRE, alpha=.09, zorder=0)
    bs.axvspan(5.0, 5.55, facecolor=OCHRE, alpha=.09, zorder=0)
    mae.axvspan(10.0, 11.1, facecolor=OCHRE, alpha=.09, zorder=0)
    for ax, m, letter, heading, factor, mark, xlabel, mtext, mha, moff in (
        (ba, "BA", "d", "Balanced accuracy", 100, -3, "Local − joint (pp)", "Margin\n(−3 pp)", "left", 0.13),
        (bs, "Brier", "e", "Brier score", 1000, 5, r"Local − joint ($\times 10^{-3}$)", "Margin\n(+5)", "right", -0.18),
        (mae, MAE, "f", "Agreement with joint fitting", 1000, 10, r"Probability MAE ($\times 10^{-3}$)", "Tolerance\n(10)", "right", -0.26),
    ):
        title(ax, letter, heading)
        forest(ax, [r["method_vs_exact"][METHOD][m] for r in results], xlabel, factor, mark)
        if m != MAE:
            ax.axvline(0, color="#94A3B8", ls=":", lw=.85, zorder=1)
        ax.text(mark + moff, -0.44, mtext, color=OCHRE, fontsize=6.1, weight="bold",
                ha=mha, va="top", linespacing=1.08)
    ba.set_xlim(-3.45, 1.85)
    bs.set_xlim(-1.55, 5.55)
    mae.set_xlim(0.35, 11.1)
    save(fig, 5)


def fidelity_plot(results, configs):
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 4.95), layout="constrained")
    arms, delta, rank, storage = grid.flat

    title(arms, "a", "Scalar and structured fits")
    arms.axvspan(10, 21.5, facecolor=OCHRE, alpha=.065, zorder=0)
    labels(arms)
    for i, r in enumerate(results):
        s_val = 1000 * r["method_vs_exact"]["Scalar Anchor"][MAE]["mean"]
        f_val = 1000 * r["method_vs_exact"][METHOD][MAE]["mean"]
        # Subtle paired drop connector
        arms.plot([f_val, s_val], [i, i], color="#CBD5E1", lw=1.1, ls=":", zorder=2)
        for key, off, c, m in (("Scalar Anchor", -.15, GREY, "s"), (METHOD, .15, TEAL, "o")):
            interval(arms, r["method_vs_exact"][key][MAE], i + off, c, 1000, m, ms=5.4, lw=1.85)
    arms.set(xlabel=r"MAE to joint probabilities ($\times 10^{-3}$)", xlim=(0, 21.4))
    arms.axvline(10, ls="--", color=OCHRE, lw=.95, zorder=2)
    arms.text(9.6, -0.43, "Tolerance\n(10)", color=OCHRE, fontsize=6.1, weight="bold",
              ha="right", va="top", linespacing=1.06)
    arms.legend(
        handles=[Line2D([], [], color=c, marker=m, markeredgecolor="white", markeredgewidth=.7,
                        ls="", ms=5.3, label=t)
                 for t, c, m in (("Scalar", GREY, "s"), ("Structured", TEAL, "o"))],
        fontsize=6.2, loc="upper right", handlelength=1.0,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)

    title(delta, "b", "Paired reduction in MAE")
    delta.axvspan(0, 14.5, facecolor=TEAL, alpha=.04, zorder=0)
    delta_rows = [r["scalar_minus_structured_MAE"] for r in results]
    forest(delta, delta_rows, r"Scalar − structured ($\times 10^{-3}$)", 1000, 0)
    delta.set_xlim(-.8, 14.5)

    title(rank, "c", "Rank selection on development users")
    rank.axhspan(0.10, 10.0, facecolor=TEAL, alpha=.045, zorder=0)
    for k, c, label in zip(configs, COLORS, ["OB CB", "OB EEGPT", "ST TS", "ST EEGPT"]):
        points = k["development_diagnostics"]["rank_scores"]
        xs = [int(r) for r in points]
        ys = [1000 * v[2] for v in points.values()]
        rank.plot(xs, ys, color=c, lw=1.55, marker="o", ms=3.4,
                  markeredgecolor="white", markeredgewidth=.5, label=label, zorder=3)
        x = k["selection"]["rank"]
        rank.plot(x, 1000 * points[str(x)][2], "o", ms=7.2, color=c,
                  markeredgecolor="white", markeredgewidth=1.1, zorder=5)
    rank.axhline(10, ls="--", color=OCHRE, lw=.9, zorder=2)
    rank.text(64, 11.4, "Tolerance (10)", color=OCHRE, fontsize=6.1, weight="bold", ha="right", va="bottom")
    rank.set(xscale="log", yscale="log", xlabel="Candidate rank", ylabel=r"MAE ($\times 10^{-3}$)")
    rank.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32, 64]))
    rank.xaxis.set_major_formatter(FixedFormatter(["2", "4", "8", "16", "32", "64"]))
    rank.xaxis.set_minor_locator(FixedLocator([]))
    rank.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5, 10, 20, 40]))
    rank.yaxis.set_major_formatter(FixedFormatter(["0.2", "0.5", "1", "2", "5", "10", "20", "40"]))
    rank.yaxis.set_minor_locator(FixedLocator([]))
    rank.set_ylim(0.11, 56)
    rank.grid(axis="y", color=LINE, linewidth=.5, zorder=0)
    rank.legend(fontsize=5.9, ncol=2, loc="lower left", columnspacing=.7, handlelength=1.3,
                frameon=True, framealpha=.96, facecolor="white", edgecolor=BORDER)

    title(storage, "d", "On-device package size")
    sizes = [r["engineering"][0]["head_package_bytes"] / 1000 for r in results]
    saved = [100 * r["engineering"][0]["curvature_storage_reduction"] for r in results]
    ranks = [k["selection"]["rank"] for k in configs]
    labels(storage)
    for i, (sz, sv, rk, col) in enumerate(zip(sizes, saved, ranks, COLORS)):
        storage.barh(i, 1120, color="#EEF2F6", height=.50, zorder=1)
        storage.barh(i, sz, color=col, height=.50, alpha=.90, zorder=3)
        storage.text(sz + 18, i, f"{sz:.1f} kB · r={rk} (−{sv:.1f}%)",
                     va="center", fontsize=6.35, color=INK, weight="bold", zorder=5)
    storage.set(xlabel="Complete package size (kB)", xlim=(0, 1120))
    save(fig, 6)


def scalar_development(configs):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.75), layout="constrained")
    for letter, ax, cfg, name, color in zip("abcd", axes.flat, configs, NAMES, COLORS):
        scores = cfg["development_diagnostics"]["scalar_scores"]
        gamma = [float(k) for k in scores]
        error = [1000 * row[2] for row in scores.values()]
        ax.axhspan(4.5, 10.0, facecolor=TEAL, alpha=.045, zorder=0)
        ax.plot(gamma, error, color=color, linewidth=1.6, marker="o",
                markersize=4.2, markerfacecolor="white", markeredgewidth=1.1, zorder=3)
        selected = cfg["selection"]["gamma"]
        ax.plot(selected, 1000 * scores[str(selected)][2], "o", color=color,
                markersize=7.2, markeredgecolor="white", markeredgewidth=1.0, zorder=5)
        ax.axhline(10, color=OCHRE, linestyle="--", linewidth=.9, zorder=2)
        ax.set(xscale="log", yscale="log", xlabel="Scalar strength", ylabel=r"Probability MAE ($\times 10^{-3}$)")
        ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(FixedFormatter(["5", "10", "20", "50", "100"]))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.set_ylim(4.5, 135)
        ax.grid(axis="y", color=LINE, linewidth=.5, zorder=0)
        title(ax, letter, name)
    save(fig, "S4")


def detail_tables(results, exposure):
    def estimate(item, scale=1, digits=2):
        low, high = item["pair_bootstrap_ci"]
        values = [f"{scale * x:.{digits}f}" for x in (item["mean"], low, high)]
        return values[0] + " [" + ", ".join(values[1:]) + "]"

    metrics = [("H", "H_concordance"), ("W", "W_concordance"), ("R", "R_concordance"),
               ("H minus W", "H_minus_W_concordance"), ("W minus R", "W_minus_R_concordance"),
               ("Task BA", "BA")]
    rows = [[label, *[estimate(x[key], 100) for x in exposure]] for label, key in metrics]
    headers = ["Readout", "OpenBMI CBraMod", "OpenBMI EEGPT", "Stieger TS", "Stieger EEGPT"]
    write("source_roles", "Source and task readouts from the same fixed-feature fits.",
          "lYYYY", headers, rows,
          "Percentages or percentage-point differences, with 97.5\\% percentile intervals over pairs. "
          "H, fitted records. W, same-session holdouts. R, later-session holdouts.", size=r"\footnotesize")
    partner_brier_table(results)
    rows = []
    for name, result in zip(NAMES, results):
        for i, (arm, values) in enumerate(result["arms"].items()):
            mae = values.get(MAE)
            rows.append((name if i == 0 else "", arm, f"{100*values['BA']['mean']:.2f}",
                         f"{values['Brier']['mean']:.4f}", f"{values['AUROC']['mean']:.3f}",
                         f"{mae['mean']:.5f}" if mae else r"\textemdash"))
        rows.append(None)
    write("arm_means", "Decoding by evaluation arm in the development-selected pipelines.",
          "Ylrrrr", ["Pipeline", "Arm", r"BA (\%)", "Brier", "AUROC", "MAE"], rows[:-1],
          "All arms used C8 except No History C20. MAE uses the C8 joint fit as reference. "
          "A dash indicates a comparison absent from the receipt. Units were 18 OpenBMI and 22 Stieger pairs.",
          size=r"\footnotesize")


def partner_brier_table(results):
    rows=[]
    for name,result in zip(NAMES,results):
        loss=result["history"]["own_minus_matched_history"]["Brier"]
        rows.append((name, f"{-loss['mean']:.9f}", f"{-loss['ci_high']:.9f}",
                     f"{-loss['ci_low']:.9f}", loss["n"]))
    write("partner_history","Brier-score gains with own history versus partner history.",
          "Yrrrr", ["Pipeline", "Mean gain", "Lower bound", "Upper bound", "Pairs"],rows,
          "Positive values favor the user's own history. Bounds give pointwise two-sided "
          "97.5\\% paired t intervals. Both histories supply 40 trials with identical calibration and scoring records.")

def tables(results,configs):
    write("cohorts","Participants and contributions to the study.","lrrrYY",
          ["Cohort","Dev.","Bkg.","Eval.","EEG features","Evaluation"],
          [("OpenBMI",6,12,36,"CBraMod, EEGPT","History, exposure and local decoding"),
           ("Stieger",6,12,44,"Tangent space, EEGPT","History, exposure and local decoding"),
           ("Dreyer",12,24,50,"CBraMod","Encoder adaptation and record exposure"),
           ("NETBCI",0,7,12,"Tangent space","Multi-day history and local decoding")],
          "Dev., Bkg. and Eval. denote development, background and evaluation participants. Dreyer also had one reserve participant. NETBCI used its background roster for development. Fixed features feed a binary logistic head in the personalization comparisons. Stieger contributed 21 pairs to the exposure analysis and 22 to the task analysis.")
    keys = ("Local-LR", "Scalar Anchor", METHOD)
    gates = ("task_noninferiority", "prediction_fidelity")
    rows = [(arm, *[f"{sum(r['gates'][arm][gate] for r in results)}/{len(results)}"
                    for gate in gates]) for arm in keys]
    write("task","Decoding decisions at eight calibration trials.",
          "Yrr", ["Method", "Task non-inferiority", "Prediction fidelity"], rows,
          "Counts are the configurations meeting each criterion against the joint fit, "
          "using pointwise 97.5\\% intervals. Absolute scores, including no history "
          "and exact joint fitting, appear in Supplementary Table S17.")


    for key,heading,label in (("lambda_exact_C8_brier","Head penalty","ridge"),("rank_scores","Curvature rank","selection_rank"),("scalar_scores","Scalar anchor","selection_scalar")):
        allscores=[c["development_diagnostics"][key] for c in configs]
        rows=[]
        for x in allscores[0]:
            cells=[]
            for cfg,curve in zip(configs,allscores):
                v=curve[x]; val=f"{v:.5f}" if key.startswith("lambda") else f"{100*v[0]:.2f} / {1000*v[1]:.2f} / {1000*v[2]:.3f}"
                selected=cfg["selection"][{"lambda_exact_C8_brier":"lambda","rank_scores":"rank","scalar_scores":"gamma"}[key]]
                cells.append(r"\textbf{"+val+"}" if float(x)==selected else val)
            rows.append((x,*cells))
        note="Entries give development-set Brier score." if key.startswith("lambda") else "Each entry gives the BA difference (pp), Brier difference (in thousandths) and probability MAE (in thousandths) relative to joint fitting, in that order."
        write(label,heading+" on the development set.","lYYYY",["Value","OpenBMI CBraMod","OpenBMI EEGPT","Stieger TS","Stieger EEGPT"],rows,note+" Bold indicates the selected setting.",size=r"\footnotesize")
    rows=[]
    for name,r in zip(NAMES,results):
        for i,e in enumerate(r["engineering"],1):
            rows.append((name,str(i),str(e["dimension"]),str(e["queries"]),f"{e['communication_bytes']:,}",f"{e['background_seconds']:.2f}",f"{e['head_package_bytes']:,}"))
    write("cross_runtime","Background protocol and release size in the cross-representation comparison.","Yrrrrrr",
          ["Pipeline","Panel","Head dim.","Queries","Protocol bytes","Time (s)","Package bytes"],rows,
          "Protocol bytes count the background messages over 322 aggregation queries. Package bytes count the subsequent one-way release to the device. Background times refer to the full-roster, single-process Flower SecAgg+ simulation.",size=r"\footnotesize")


if __name__=="__main__":
    results, configs, exposure=inputs()
    study()
    history_plot(results)
    exposure_plot(exposure)
    architecture()
    joint_plot(results)
    fidelity_plot(results,configs)
    tables(results,configs)
    scalar_development(configs)
    detail_tables(results,exposure)
