"""Render post-V7 study displays from aggregate receipts."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t
from render_cross import KEYS, METHOD, MAE, inputs
from make_figures import PAPER, PURPLE, OCHRE, TEAL, GREY, LINE, BORDER, ZEBRA, save, title, read_json, zebra_rows
from make_tables import write

REV = PAPER / "source_data/revision"
PIPELINES = ("OpenBMI_EEGPT", "Stieger_TS", "Stieger_EEGPT")
NAMES = ("OpenBMI / EEGPT", "Stieger / TS", "Stieger / EEGPT")
COLORS = (PURPLE, TEAL, OCHRE)


def interval(x, scale=1, places=3):
    return "$"+f"{scale*x['mean']:.{places}f}\\;[{scale*x['ci_low']:.{places}f},\\,{scale*x['ci_high']:.{places}f}]$"


def controls(data):
    rows=[]
    for name,result in zip(NAMES,data,strict=True):
        for key,label in (("offset_H0_C8_minus_C20","Offset, H0"),
                          ("full_head_H0_C8_minus_C20","Full head, H0"),
                          ("full_head_H40_C8_minus_H0_C20","Full head, H40")):
            s=result["contrasts"][key]
            task=s["BA"]["ci_low"]>-.03 and s["Brier"]["ci_high"]<.005
            rows.append((name,label,interval(s["BA"],100,2),interval(s["Brier"],1000),
                         interval(s["NLL"],1000),"Yes" if task else "No"))
    write("calibration_revision","Calibration contrasts against H0 + C20 in the same protocol.","llYYYc",
          ["Pipeline","C8 arm","BA (pp)","Brier ($10^{-3}$)","NLL ($10^{-3}$)","Task"],
          rows,"Pointwise 97.5\\% paired $t$ intervals. Every C20 reference met the active-control rule. "
          "The task column requires both BA and Brier margins. Both calibration protocols use the same direct background fit.",
          size=r"\scriptsize")


def one_sided(x, margin, increasing):
    df=x["n"]-1
    se=(x["ci_high"]-x["ci_low"])/(2*t.ppf(.9875,df))
    effect=(x["mean"]-margin)*(1 if increasing else -1)
    return float(t.sf(effect/se,df)) if se>0 else float(effect<=0)


def holm(values):
    output=np.empty(len(values))
    greatest=0
    for offset,i in enumerate(np.argsort(values)):
        greatest=min(1,max(greatest,(len(values)-offset)*values[i]))
        output[i]=greatest
    return output


def reanalyze():
    results,_,_=inputs()
    displayed=[]
    for method in ("Local-LR","Scalar Anchor",METHOD):
        task=[]; fidelity=[]
        for result in results:
            stats=result["method_vs_exact"][method]
            task.append(max(one_sided(stats["BA"],-.03,True),one_sided(stats["Brier"],.005,False)))
            fidelity.append(one_sided(stats[MAE],.01,False))
        for j,(a,b,c,d) in enumerate(zip(task,holm(task),fidelity,holm(fidelity),strict=True)):
            displayed.append((method,KEYS[j].replace("_"," / "),*[f"{x:.4g}" for x in (a,b,c,d)]))
    write("holm_revision","Retrospective Holm analysis of Table 2 contrasts.",
          "lYrrrr",["Method","Pipeline","Task $P$","Holm $P$","Fidelity $P$","Holm $P$"],displayed,
          "One-sided $t$ probabilities from the unrounded means, interval widths and pair counts. "
          "For each method and endpoint, Holm adjustment covers the four configurations at level 0.05. "
          "For the joint task null, the raw $P$ is the larger component $P$. The fidelity test uses a strict alternative of mean MAE below 0.01.",
          size=r"\footnotesize")


def additional(data):
    rows=[]
    for r in read_json(REV/"stieger_lambda_dimensions.json")["rows"]:
        rows.append((r["encoder"],r["head_dimension"],r["lambda"],f"{100*r['BA']:.2f}",f"{100*r['H_minus_W_concordance']:.2f}"))
    write("matched_revision","Matched feature dimension and ridge in the Stieger record-role comparison.",
          "Yrrrr",["Representation","Head dimension","Ridge",r"Task BA (\%)","H--W (pp)"],rows,
          "Means over the same 21 pairs. PCA used 128 components fitted only on development history, plus the intercept.")
    rows=[]
    for name,result in zip(NAMES,data,strict=True):
        s=result["contrasts"]["sketch_minus_structured"]
        rows.append((name,"Sketch",interval(s["BA"],100,2),interval(s["Brier"],1000),
                     interval(result["arms"]["sketch_delta_vs_structured"]["probability_MAE"],1000)))
    for name in ("Stieger","NETBCI"):
        s=read_json(REV/f"{name}_recentering.json")["effects"]
        rows.append((name+" TS","Recentering",interval(s["BA"],100,2),interval(s["Brier"],1000),r"\textemdash"))
    write("geometry_revision","Sketch and covariance-recentering comparisons at C8.",
          "llYYY",["Pipeline","Control","BA (pp)","Brier ($10^{-3}$)","MAE ($10^{-3}$)"],rows,
          "Differences from the unmodified structured fit, with pointwise 97.5\\% intervals. "
          "Sketch comparisons use a common direct background head. BA and Brier differences are signed. "
          "MAE compares two probability vectors on identical held-out inputs. NETBCI averages days within 12 participants.",
          size=r"\scriptsize")
    rows=[]
    for name,p in zip(NAMES,PIPELINES,strict=True):
        m=read_json(REV/f"{p}_addenda.json")["results"]
        rows.append((name,*[interval(m[f"H{k}_minus_H0_C8"]["Brier"],1000) for k in (20,40)],
                     interval(m["gate_minus_full"]["Brier"],1000),f"{100*m['gate_disabled']:.1f}"))
    write("history_revision","Supplementary history controls at the independently selected configuration.",
          "lYYYr",["Pipeline","H20 vs H0","H40 vs H0", "Gate vs full",r"Gate off (\%)"],rows,
          "Brier difference in thousandths. Negative values favor the first arm. "
          "The full update uses H40. Gate off is the fraction of calibration blocks where the gate selected a zero update. "
          "Aggregate source receipts give intermediate calibration budgets and the six candidate ranks.",size=r"\scriptsize")


def plot(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.95), layout="constrained")
    a, b, c, d = axes.flat
    title(a, "a", "Full-head calibration accuracy")
    title(b, "b", "Full-head calibration Brier score")
    title(c, "c", "Head movement and prior weight")
    title(d, "d", "Balanced accuracy by coverage")
    budgets = [0, 4, 8, 12, 16, 20]
    for row, color in zip(data, COLORS, strict=True):
        for mode, linestyle in (("history", "-"), ("no_history", "--")):
            for axis, metric, scale in ((a, "BA", 100), (b, "Brier", 1000)):
                axis.plot(budgets, [scale * row["arms"][f"{mode}_{k}"][metric]["mean"] for k in budgets],
                          linestyle, marker="o", color=color, lw=1.5, ms=4.4,
                          markeredgecolor="white", markeredgewidth=.7)
        movement = row["tau_mean_head_move"]
        c.plot([int(k) for k in movement], list(movement.values()), "-", marker="o", color=color,
               ms=4.8, lw=1.55, markeredgecolor="white", markeredgewidth=.7)
        coverage = row["selective_by_panel"][0]
        for method, linestyle in (("structured", "-"), ("scalar", "--")):
            d.plot([40, 60, 80, 100], [100 * coverage[method][str(x)]["BA"] for x in (.4, .6, .8, 1.)],
                   linestyle, marker="o", color=color, lw=1.5, ms=4.4,
                   markeredgecolor="white", markeredgewidth=.7)
    a.set(ylabel="Balanced accuracy (%)", xlabel="Current trials", xticks=budgets)
    b.set(ylabel=r"Brier score ($\times 10^{-3}$)", xlabel="Current trials", xticks=budgets)
    c.set(ylabel=r"Mean $\ell_2$ head change", xlabel=r"Background weight ($\tau$)", xscale="log", yscale="log")
    d.set(ylabel="Balanced accuracy (%)", xlabel="Coverage (%)", xticks=[40, 60, 80, 100])
    for ax in (a, b, c, d):
        ax.grid(color=LINE, linewidth=.5, zorder=0)
    a.legend(handles=[Line2D([], [], color=color, lw=1.6, label=name) for color, name in zip(COLORS, NAMES)] + [
        Line2D([], [], color=GREY, lw=1.6, label="H40"), Line2D([], [], color=GREY, lw=1.6, ls="--", label="H0")],
        loc="lower right", fontsize=5.7, ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)
    d.legend(handles=[Line2D([], [], color=GREY, lw=1.6, label="Structured"),
                      Line2D([], [], color=GREY, lw=1.6, ls="--", label="Scalar")],
             loc="upper right", fontsize=6.0, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96)
    save(fig, "S5")


def peer_review_displays():
    """Render Supplementary Fig. S6 and Tables S25-S27 from peer-review controls."""
    audit = read_json(REV / "background_curvature_audit.json")["pipelines"]
    sketch = read_json(REV / "sketch_power_comparison.json")["pipelines"]
    opt = read_json(REV / "background_optimizer_comparison.json")["pipelines"]

    # Table S25: Background-contributor curvature membership-inference audit
    rows = []
    for key, label in (("Stieger_TS", "ST / TS"), ("Stieger_EEGPT", "ST / EEGPT")):
        d = audit[key]
        a, pd = d["auroc"], d["paired_delta_auroc"]
        rows.append((
            label,
            f"$r={d['rank']}$",
            interval(a["loss_only"], 1, 3),
            interval(a["loco_loss_plus_structured"], 1, 3),
            interval(a["loco_loss_plus_dense"], 1, 3),
            interval(pd["structured_minus_loss"], 1, 3),
            interval(pd["structured_minus_dense"], 1, 3),
        ))
    write(
        "bg_curvature_audit",
        "Background-contributor membership-inference audit across head and curvature releases.",
        "Ycccccc",
        ["Pipeline", "Rank", "Loss ($w_B$)", "Loss+$\\widetilde{H}_B$", "Loss+$H_B$",
         "$\\Delta$ vs loss", "$\\Delta$ vs dense"],
        rows,
        "Mean H40-versus-W40 AUROC across the 12 Stieger (ST) background contributors with pointwise 97.5\\% paired $t$ intervals. "
        "Curvature-augmented scores use a leave-one-client-out logistic adversary combining per-trial loss, curvature projection, "
        "inverse-curvature leverage and self-influence. Negative $\\Delta$ vs dense values indicate reduced exposure from low-rank compression.",
        size=r"\scriptsize\setlength{\tabcolsep}{3pt}",
    )

    # Table S26: Power-iterated vs oversampled Nystrom curvature sketch
    rows = []
    short_names = ("OB / EEGPT", "ST / TS", "ST / EEGPT")
    variants = (
        ("sketch_p8_q0", "$p=8, q=0$"),
        ("sketch_p32_q0", "$p=32, q=0$"),
        ("sketch_p8_q1", "$p=8, q=1$"),
        ("exact_structured", "Exact"),
    )
    for key, label in zip(PIPELINES, short_names, strict=True):
        d = sketch[key]
        for vkey, vlabel in variants:
            v = d[vkey]
            comp = f"{100 * v['compression_vs_dense']:.1f}\\%" if "compression_vs_dense" in v else r"0\%"
            mae_s = interval(v["mae_to_structured"], 1000, 2) if "mae_to_structured" in v else r"\textemdash"
            rows.append((
                label if vkey == "sketch_p8_q0" else "",
                vlabel,
                str(v["queries"]),
                comp,
                interval(v["ba_minus_joint"], 100, 2),
                interval(v["brier_minus_joint"], 1000, 2),
                interval(v["mae_to_joint"], 1000, 2),
                mae_s,
            ))
        rows.append(None)
    write(
        "sketch_power_revision",
        "End-to-end decoding and probability fidelity across curvature sketch constructions.",
        "llrrYYYY",
        ["Pipeline", "Sketch", "Q", "Saved", "BA (pp)", "Brier ($10^{-3}$)",
         "MAE vs joint ($10^{-3}$)", "MAE vs struct. ($10^{-3}$)"],
        rows[:-1],
        "Pointwise 97.5\\% paired $t$ intervals at C8 on identical direct background heads (18 OpenBMI, 22 Stieger pairs; OB, OpenBMI; ST, Stieger). "
        "Q denotes curvature aggregation queries; Saved denotes coordinate reduction relative to the dense $d^2$ matrix.",
        size=r"\scriptsize\setlength{\tabcolsep}{3pt}",
    )

    # Table S27: Communication-efficient background optimization (L-BFGS vs 320-round AGD)
    rows = []
    for key, label in zip(PIPELINES, NAMES, strict=True):
        o = opt[key]
        rows.append((
            label,
            str(o["head_dimension"]),
            "320",
            str(o["lbfgs_queries_to_2.61e-6"]),
            str(o["lbfgs_queries_to_1e-6"]),
            f"{o['query_reduction_factor_vs_320']:.1f}$\\times$",
            f"{o['downstream_C8_prob_MAE'] * 1e6:.2f}",
        ))
    write(
        "optimizer_revision",
        "Background-head gradient queries under server-side L-BFGS versus 320-round accelerated gradient descent.",
        "Yrrrrrr",
        ["Pipeline", "Dim.", "AGD", "L-BFGS ($\\le 2.61\\times10^{-6}$)",
         "L-BFGS ($\\le 10^{-6}$)", "Reduction", "C8 MAE ($10^{-6}$)"],
        rows,
        "Both optimizers query only the equal-participant mean gradient vector at each round. "
        "C8 MAE reports the mean absolute difference in downstream held-out probabilities between L-BFGS (at the matched stationarity threshold) and 320-round AGD.",
        size=r"\footnotesize",
    )

    # Figure S6: 4-panel summary of peer-review comparison experiments (Nature-editorial)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.25), layout="constrained")
    pa, pb, pc, pd_ax = axes.flat

    # Panel a: Rank sweep of background contributor membership AUROC
    title(pa, "a", "Background audit across curvature rank")
    ranks = [0, 4, 8, 16, 32, 64]
    xpos = list(range(len(ranks) + 1))
    xlabels = ["0\n(diag)", "4", "8", "16", "32", "64", "Dense"]
    for key, name, col, mk in (("Stieger_TS", "Stieger / TS", TEAL, "o"),
                               ("Stieger_EEGPT", "Stieger / EEGPT", OCHRE, "s")):
        d = audit[key]
        ys = [d["rank_sweep_loco_auroc"][str(r)]["mean"] for r in ranks] + [d["auroc"]["loco_loss_plus_dense"]["mean"]]
        los = [d["rank_sweep_loco_auroc"][str(r)]["ci_low"] for r in ranks] + [d["auroc"]["loco_loss_plus_dense"]["ci_low"]]
        his = [d["rank_sweep_loco_auroc"][str(r)]["ci_high"] for r in ranks] + [d["auroc"]["loco_loss_plus_dense"]["ci_high"]]
        pa.plot(xpos, ys, color=col, lw=1.6, marker=mk, ms=4.6,
                markeredgecolor="white", markeredgewidth=.75, label=name, zorder=3)
        pa.fill_between(xpos, los, his, color=col, alpha=.12, zorder=1)
        pa.axhline(d["auroc"]["loss_only"]["mean"], color=col, ls="--", lw=.9, alpha=.78, zorder=2)
        sel_idx = ranks.index(d["rank"])
        pa.plot(sel_idx, ys[sel_idx], mk, color=col, ms=7.6, markeredgecolor="white", markeredgewidth=1.1, zorder=5)
    pa.axhline(0.5, color="#94A3B8", ls=":", lw=.85, zorder=1)
    pa.set(xticks=xpos, xticklabels=xlabels, xlabel="Released curvature rank",
           ylabel="Background H40 vs W40 AUROC", ylim=(0.48, 1.01))
    pa.grid(axis="y", color=LINE, lw=.5, zorder=0)
    pa.legend(
        handles=[
            Line2D([], [], color=TEAL, marker="o", markeredgecolor="white", ms=5.2, lw=1.5, label="Stieger / TS (r=16)"),
            Line2D([], [], color=OCHRE, marker="s", markeredgecolor="white", ms=5.2, lw=1.5, label="Stieger / EEGPT (r=32)"),
            Line2D([], [], color=GREY, ls="--", lw=1.0, label="Loss only ($w_B$)"),
        ],
        loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96,
    )

    # Panel b: Paired AUROC differences (Structured vs Loss, Structured vs Dense)
    title(pb, "b", "Paired background AUROC shifts")
    pb.axvspan(-0.26, 0, facecolor=TEAL, alpha=.045, zorder=0)
    pb.axvspan(0, 0.31, facecolor=OCHRE, alpha=.045, zorder=0)
    zebra_rows(pb, 2)
    y_rows = []
    for i, (key, label) in enumerate((("Stieger_TS", "Stieger / TS"), ("Stieger_EEGPT", "Stieger / EEGPT"))):
        pd = audit[key]["paired_delta_auroc"]
        for off, metric_key, col, mk in ((-.16, "structured_minus_loss", OCHRE, "o"),
                                         (.16, "structured_minus_dense", TEAL, "s")):
            row = pd[metric_key]
            m_val, lo, hi = row["mean"], row["ci_low"], row["ci_high"]
            pb.plot([lo, hi], [i + off, i + off], color=col, lw=2.0, solid_capstyle="round", zorder=3)
            pb.plot(m_val, i + off, mk, ms=5.6, color=col, markeredgecolor="white", markeredgewidth=.95, zorder=5)
            txt = f"{m_val:+.3f}".replace("-", "−")
            pb.text(m_val, i + off - .14, txt, ha="center", va="bottom", fontsize=6.3, color=col, weight="bold")
        y_rows.append(label)
    pb.axvline(0, color="#94A3B8", ls="--", lw=.9, zorder=2)
    pb.set_yticks([0, 1], y_rows)
    pb.set_ylim(1.55, -.65)
    pb.set(xlabel=r"Paired $\Delta$AUROC", xlim=(-0.26, 0.31))
    pb.grid(axis="x", color=LINE, lw=.5, zorder=0)
    pb.legend(
        handles=[
            Line2D([], [], color=OCHRE, marker="o", markeredgecolor="white", ls="", ms=5.2, label="Structured $-$ loss"),
            Line2D([], [], color=TEAL, marker="s", markeredgecolor="white", ls="", ms=5.2, label="Structured $-$ dense"),
        ],
        loc="lower right", fontsize=5.8, frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96,
    )

    # Panel c: End-to-end probability MAE across sketch constructions
    title(pc, "c", "End-to-end fidelity of curvature sketches")
    pc.axvspan(10.0, 16.4, facecolor=OCHRE, alpha=.065, zorder=0)
    zebra_rows(pc, len(NAMES))
    vspec = (
        ("sketch_p8_q0", -.24, GREY, "^", "Sketch (p=8, q=0, 1Q)"),
        ("sketch_p32_q0", -.08, OCHRE, "D", "Sketch (p=32, q=0, 1Q)"),
        ("sketch_p8_q1", .08, PURPLE, "s", "Power (p=8, q=1, 2Q)"),
        ("exact_structured", .24, TEAL, "o", "Exact structured"),
    )
    for i, key in enumerate(PIPELINES):
        for vkey, off, col, mk, _ in vspec:
            row = sketch[key][vkey]["mae_to_joint"]
            m_val, lo, hi = 1000 * row["mean"], 1000 * row["ci_low"], 1000 * row["ci_high"]
            pc.plot([lo, hi], [i + off, i + off], color=col, lw=1.7, solid_capstyle="round", zorder=3)
            pc.plot(m_val, i + off, mk, ms=4.8, color=col, markeredgecolor="white", markeredgewidth=.8, zorder=5)
    pc.axvline(10.0, color=OCHRE, ls="--", lw=.95, zorder=2)
    pc.text(10.25, -0.46, "Tolerance (10)", color=OCHRE, fontsize=5.9, weight="bold", ha="left", va="top")
    pc.set_yticks(range(len(NAMES)), NAMES)
    pc.set_ylim(len(NAMES) - .38, -.58)
    pc.set(xlabel=r"MAE to exact joint fit ($\times 10^{-3}$)", xlim=(4.2, 16.4))
    pc.grid(axis="x", color=LINE, lw=.5, zorder=0)
    pc.legend(
        handles=[Line2D([], [], color=col, marker=mk, markeredgecolor="white", ls="", ms=4.8, label=lbl)
                 for _, _, col, mk, lbl in vspec],
        loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=5.4, handlelength=.9,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96,
    )

    # Panel d: Background gradient queries (AGD vs Server-side L-BFGS)
    title(pd_ax, "d", "Background gradient queries")
    zebra_rows(pd_ax, len(NAMES))
    for i, (key, col) in enumerate(zip(PIPELINES, COLORS, strict=True)):
        o = opt[key]
        q_lbfgs = o["lbfgs_queries_to_2.61e-6"]
        pd_ax.barh(i - .16, 320, height=.27, color="#CBD5E1", zorder=2)
        pd_ax.barh(i + .16, q_lbfgs, height=.27, color=col, alpha=.92, zorder=3)
        pd_ax.text(326, i - .16, "320", va="center", fontsize=6.5, color=GREY, weight="bold")
        pd_ax.text(q_lbfgs + 9, i + .16,
                   f"{q_lbfgs} ({o['query_reduction_factor_vs_320']:.1f}× fewer · MAE {o['downstream_C8_prob_MAE']*1e6:.1f}" + r"$\times 10^{-6}$)",
                   va="center", fontsize=6.0, color=col, weight="bold")
    pd_ax.set_yticks(range(len(NAMES)), NAMES)
    pd_ax.set_ylim(len(NAMES) + .14, -.55)
    pd_ax.set(xlabel="Mean-gradient aggregation queries", xlim=(0, 398))
    pd_ax.grid(axis="x", color=LINE, lw=.5, zorder=0)
    pd_ax.legend(
        handles=[
            Line2D([], [], color="#CBD5E1", lw=5, label="AGD (320 rounds)"),
            Line2D([], [], color=TEAL, lw=5, alpha=.9, label=r"L-BFGS ($\leq 2.61\times10^{-6}$)"),
        ],
        loc="lower center", ncol=2, fontsize=5.7, columnspacing=.8, handlelength=1.1,
        frameon=True, facecolor="white", edgecolor=BORDER, framealpha=.96,
    )
    save(fig, "S6")


if __name__=="__main__":
    cases=[read_json(REV/f"{p}.json") for p in PIPELINES]
    controls(cases)
    reanalyze()
    additional(cases)
    plot(cases)
    peer_review_displays()
