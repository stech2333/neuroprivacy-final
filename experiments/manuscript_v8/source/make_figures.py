"""Render manuscript and supplementary figures with a curated Nature-editorial visual system."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from paper_data import output_dir, COHORTS, DATA, PAPER, RISK_COHORTS, read_csv, read_json

FIGURES = output_dir("figures")

# Curated colorblind-safe Nature-editorial palette
TEAL = "#0F766E"      # Fed-S-PBNP / private local domain / Stieger TS
BLUE = "#1D4E89"      # Shared domain / OpenBMI CBraMod
OCHRE = "#C84B31"     # Exposure / decision margins / Stieger EEGPT
PURPLE = "#6D4C91"    # Personal neural history / OpenBMI EEGPT
GREY = "#788595"      # Baselines / holdouts
INK = "#0F172A"       # Primary headings & labels
SLATE = "#334155"     # Secondary text & ticks
MUTED = "#64748B"     # Subtle labels & axes
LINE = "#E2E8F0"      # Hairline grid & borders
ZEBRA = "#F6F8FA"     # Alternating row band tint
SHADOW = "#DCE3EC"    # Soft card drop-shadow
BORDER = "#CBD5E1"    # Card outline

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8.0,
    "text.color": INK,
    "axes.labelcolor": SLATE,
    "axes.edgecolor": "#94A3B8",
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": .72,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.4,
    "xtick.major.width": .65,
    "ytick.major.width": .65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def series(filename):
    return read_csv(DATA / filename)


def one(rows, **fields):
    return next(row for row in rows if all(row[key] == value for key, value in fields.items()))


def zebra_rows(ax, n):
    """Add soft alternating horizontal bands behind categorical rows."""
    for i in range(n):
        if i % 2 == 1:
            ax.axhspan(i - .46, i + .46, facecolor=ZEBRA, edgecolor="none", zorder=0)


def interval(ax, row, y, color=TEAL, scale=1, marker="o", ms=5.6, lw=2.0):
    """Nature-style rounded confidence-interval bar with white-haloed point estimate."""
    value, left, right = (float(row[key]) * scale for key in ("mean", "ci_low", "ci_high"))
    ax.plot([left, right], [y, y], color=color, lw=lw, solid_capstyle="round", alpha=.90, zorder=3)
    ax.plot(value, y, marker=marker, ms=ms, color=color,
            markeredgecolor="white", markeredgewidth=.95, zorder=5)


def title(ax, label, heading):
    ax.set_title(f"{label}   {heading}", loc="left", pad=8.5, color=INK, fontweight="bold")


def zero(ax, value=0, vertical=True):
    (ax.axvline if vertical else ax.axhline)(value, color="#94A3B8", lw=.85, ls="--", zorder=1)


def cohort_ticks(ax, names=COHORTS):
    zebra_rows(ax, len(names))
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - .48, -.52)
    ax.grid(axis="x", color=LINE, linewidth=.5, zorder=0)


def save(fig, n):
    for extension in ("svg", "pdf", "png"):
        fig.savefig(FIGURES / f"Figure_{n}.{extension}", dpi=450, facecolor="white")
    plt.close(fig)


def card(ax, x, y, w, h, heading, detail, color=BLUE, face="#FFFFFF", accent=True,
         heading_size=8.6, detail_size=7.2):
    """Soft-shadowed editorial card with optional colored top accent strip."""
    # Soft drop shadow
    ax.add_patch(FancyBboxPatch((x + .004, y - .007), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=SHADOW, ec="none", alpha=.55, zorder=1))
    # Main card surface
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=face, ec=BORDER, lw=.75, zorder=2))
    # Subtle top colored accent bar inside card
    if accent:
        ax.add_patch(FancyBboxPatch((x + .012, y + h - .001), w - .024, .007,
                                    boxstyle="round,pad=0.001,rounding_size=0.003",
                                    fc=color, ec="none", alpha=.92, zorder=3))
    if detail:
        ax.text(x + w / 2, y + h * .65, heading, ha="center", va="center",
                size=heading_size, color=color, weight="bold", zorder=4)
        ax.text(x + w / 2, y + h * .28, detail, ha="center", va="center",
                size=detail_size, color=SLATE, linespacing=1.28, zorder=4)
    else:
        ax.text(x + w / 2, y + h * .50, heading, ha="center", va="center",
                size=heading_size, color=color, weight="bold", zorder=4)


def arrow(ax, start, end, color=SLATE, lw=1.15, rad=0.0):
    patch = FancyArrowPatch(
        start, end,
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=4,
    )
    ax.add_patch(patch)


def shield_icon(ax, cx, cy, size=.018, color=TEAL):
    """Draw a crisp minimalist security shield icon on the sharing boundary."""
    pts = [
        (cx, cy + size * 1.15),
        (cx + size * .88, cy + size * .68),
        (cx + size * .76, cy - size * .28),
        (cx, cy - size * 1.05),
        (cx - size * .76, cy - size * .28),
        (cx - size * .88, cy + size * .68),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec=color, lw=1.15, zorder=6))
    ax.plot([cx - size * .32, cx - size * .06, cx + size * .36],
            [cy - size * .02, cy - size * .30, cy + size * .30],
            color=color, lw=1.2, solid_capstyle="round", zorder=7)


def diagram(height):
    fig, ax = plt.subplots(figsize=(7.2, height))
    fig.subplots_adjust(left=.014, right=.986, top=.985, bottom=.032)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def eeg_ribbon(ax, left, right, center, color, amplitude=.026, phase_shift=0.0, channels=3):
    """Draw a clean multi-channel schematic EEG ribbon with subtle tinted backdrop."""
    span = amplitude * 2.15
    ax.add_patch(FancyBboxPatch((left - .006, center - span * .62),
                                (right - left) + .012, span * 1.24,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=matplotlib.colors.to_rgba(color, .06),
                                ec=matplotlib.colors.to_rgba(color, .18), lw=.5, zorder=0))
    xs = np.linspace(left, right, 260)
    base_phase = np.linspace(0, 2 * np.pi, 260) + phase_shift
    offsets = np.linspace(amplitude * .68, -amplitude * .68, channels)
    for k, dy in enumerate(offsets):
        ph = base_phase + k * 0.72
        sig = (.52 * np.sin(4 * ph) + .27 * np.sin(11 * ph + .6 * k)
               + .15 * np.sin(23 * ph - .5) + .06 * np.sin(37 * ph))
        ax.plot(xs, center + dy + amplitude * .42 * sig,
                lw=1.05 if k == 1 else .82,
                color=color, alpha=.92 if k == 1 else .62,
                solid_capstyle="round", zorder=2)


def study():
    """Figure 1: Nature-editorial overview of personal neural history & privacy boundary."""
    fig, ax = diagram(3.35)

    # Panel containers (subtle editorial column cards)
    ax.add_patch(FancyBboxPatch((.012, .062), .306, .898,
                                boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc="#FAFBFC", ec=LINE, lw=.75, zorder=-3))
    ax.add_patch(FancyBboxPatch((.338, .062), .314, .898,
                                boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc="#FDF6F4", ec="#F1D5CC", lw=.75, zorder=-3))
    ax.add_patch(FancyBboxPatch((.672, .062), .316, .898,
                                boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc="#F4F8FC", ec="#D2E0EE", lw=.75, zorder=-3))
    # Private device inner zone in panel c
    ax.add_patch(FancyBboxPatch((.680, .072), .300, .385,
                                boxstyle="round,pad=0.003,rounding_size=0.015",
                                fc="#ECF7F4", ec="#B8DED5", lw=.75, zorder=-2))

    # Editorial panel badges & headings
    for x, label, heading, col in (
        (.026, "a", "A returning\nBCI user", PURPLE),
        (.352, "b", "Shared learning and\nprivacy exposure", OCHRE),
        (.686, "c", "Privacy-bounded\npersonalization", TEAL),
    ):
        ax.text(x, .936, label, weight="bold", size=11, color=col, va="top")
        ax.text(x + .030, .934, heading, weight="bold", size=8.6, color=INK, va="top", linespacing=1.15)

    # Panel a: Earlier & later EEG ribbons -> Personal decoder
    ax.text(.032, .808, "Earlier sessions", color=PURPLE, weight="bold", size=7.6)
    eeg_ribbon(ax, .038, .258, .712, PURPLE, amplitude=.044, phase_shift=0.1, channels=3)

    ax.text(.032, .545, "Later session", color=BLUE, weight="bold", size=7.6)
    eeg_ribbon(ax, .038, .258, .448, BLUE, amplitude=.042, phase_shift=2.3, channels=3)

    card(ax, .042, .128, .212, .112, "Personal decoder", "Uses earlier + new EEG", INK, "#FFFFFF",
         heading_size=8.3, detail_size=7.0)
    arrow(ax, (.148, .354), (.148, .252), BLUE, lw=1.2)
    ax.text(.160, .304, "Calibrate", color=BLUE, size=7.1, va="center", weight="bold")
    # Clean purple routed line for earlier history
    ax.plot([.268, .295, .295], [.712, .712, .184], color=PURPLE, lw=1.15, solid_joinstyle="round", zorder=3)
    arrow(ax, (.295, .184), (.266, .184), PURPLE, lw=1.15)
    ax.text(.032, .078, "Schematic multi-channel EEG", color=MUTED, size=6.6)

    # Panel b: Background + Personal history -> Shared model -> Exposed interface
    ax.text(.412, .812, "Background EEG", ha="center", color=BLUE, size=7.2, weight="bold")
    eeg_ribbon(ax, .362, .462, .742, BLUE, amplitude=.026, phase_shift=0.5, channels=2)
    ax.text(.578, .812, "Personal history", ha="center", color=PURPLE, size=7.2, weight="bold")
    eeg_ribbon(ax, .528, .628, .742, PURPLE, amplitude=.026, phase_shift=1.9, channels=2)

    arrow(ax, (.412, .688), (.480, .556), BLUE, lw=1.15)
    arrow(ax, (.578, .688), (.510, .556), PURPLE, lw=1.15)

    card(ax, .392, .410, .206, .132, "Shared model", "Joint fitting", OCHRE, "#FFFFFF",
         heading_size=8.6, detail_size=7.2)
    arrow(ax, (.495, .396), (.495, .296), OCHRE, lw=1.25)

    card(ax, .368, .128, .254, .152, "Exposed query interface",
         "Observer compares losses\non two candidate histories", OCHRE, "#FFF9F7",
         heading_size=8.2, detail_size=6.9)

    # Panel c: Shared package -> Sharing boundary (with shield) -> Local decoder -> Prediction
    spine_x = .878
    ax.text(spine_x, .818, "Background EEG", ha="center", color=BLUE, size=7.3, weight="bold")
    arrow(ax, (spine_x, .795), (spine_x, .722), BLUE, lw=1.15)
    card(ax, .790, .580, .176, .126, "Shared package", "One-way release", BLUE, "#FFFFFF",
         heading_size=8.3, detail_size=7.0)

    # Sharing boundary line + shield icon
    ax.hlines(.472, .678, .982, color=TEAL, ls=(0, (3.2, 2.5)), lw=1.0, zorder=3)
    shield_icon(ax, .705, .472, size=.016, color=TEAL)
    ax.text(.726, .484, "Sharing boundary", color=TEAL, size=6.6, weight="bold", va="bottom")
    ax.text(.690, .446, "Private device", color=TEAL, weight="bold", size=7.4, va="top")

    # One-way vertical release arrow
    arrow(ax, (spine_x, .566), (spine_x, .380), BLUE, lw=1.25)

    card(ax, .790, .240, .176, .126, "Local decoder", "Personalize + calibrate", TEAL, "#FFFFFF",
         heading_size=8.2, detail_size=6.8)

    # Left local inputs cleanly separated from box border (.782)
    ax.text(.690, .334, "Local\nhistory", size=6.4, color=PURPLE, weight="bold", va="center", linespacing=1.12)
    arrow(ax, (.744, .330), (.778, .330), PURPLE, lw=1.15)

    ax.text(.690, .256, "Current\ncalibration", size=6.3, color=BLUE, va="center", linespacing=1.12)
    arrow(ax, (.750, .264), (.778, .264), BLUE, lw=1.15)

    # Output prediction pill
    arrow(ax, (spine_x, .226), (spine_x, .166), TEAL, lw=1.2)
    card(ax, .790, .094, .176, .058, "Personalized prediction", "", TEAL, "#FFFFFF",
         accent=False, heading_size=7.1)

    ax.text(.5, .016, "Fixed feature representation per pipeline: CBraMod, EEGPT or Riemannian tangent space",
            ha="center", color=SLATE, size=7.1)
    save(fig, 1)


def matrix(ax, x, y, rows, cols, diagonal=False, color=BLUE):
    cell_x, cell_y = .0112, .0175
    for row in range(rows):
        for col in range(cols):
            if diagonal:
                alpha = .86 if row == col else .08
            else:
                alpha = .18 + .16 * ((row + 2 * col) % 5)
            ax.add_patch(Rectangle((x + col * cell_x, y + (rows - 1 - row) * cell_y), cell_x, cell_y,
                                   ec="white", fc=matplotlib.colors.to_rgba(color, alpha), lw=.45, zorder=3))
    # Subtle outer crisp frame
    ax.add_patch(Rectangle((x, y), cols * cell_x, rows * cell_y,
                           ec=matplotlib.colors.to_rgba(color, .35), fc="none", lw=.6, zorder=4))


def architecture():
    """Figure 4: Nature-editorial system architecture & mathematical decomposition."""
    fig, ax = diagram(5.15)

    # Main domain containers
    ax.add_patch(FancyBboxPatch((.014, .268), .494, .676,
                                boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#F4F8FC", ec="#CBDCEB", lw=.8, zorder=-2))
    ax.add_patch(FancyBboxPatch((.558, .268), .428, .676,
                                boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#EFF8F5", ec="#BDE0D7", lw=.8, zorder=-2))

    # Top domain header strips
    ax.add_patch(FancyBboxPatch((.018, .894), .486, .046,
                                boxstyle="round,pad=0.002,rounding_size=0.012",
                                fc=BLUE, ec="none", alpha=.11, zorder=-1))
    ax.add_patch(FancyBboxPatch((.562, .894), .420, .046,
                                boxstyle="round,pad=0.002,rounding_size=0.012",
                                fc=TEAL, ec="none", alpha=.11, zorder=-1))

    # Sharing boundary line + shield badge
    ax.vlines(.533, .262, .942, color=TEAL, ls=(0, (3.2, 2.5)), lw=1.0, zorder=2)
    shield_icon(ax, .533, .765, size=.015, color=TEAL)
    ax.text(.018, .966, "Fixed representation: CBraMod / EEGPT / tangent space",
            color=BLUE, size=7.3, weight="bold")
    ax.text(.533, .966, "Sharing boundary", ha="center", color=TEAL, size=8.0, weight="bold",
            bbox={"boxstyle": "round,pad=.26", "fc": "white", "ec": "#A7D7CA", "lw": .8})
    ax.text(.034, .916, "Shared domain", weight="bold", color=BLUE, size=9.8, va="center")
    ax.text(.578, .916, "Private domain · user device", weight="bold", color=TEAL, size=9.8, va="center")

    # Panel a: Fit background head over repeated rounds
    ax.text(.034, .850, "a   Fit background head over repeated rounds", weight="bold", size=8.4, color=INK)
    ax.text(.044, .804, "Background clients", size=7.2, color=SLATE, weight="bold")
    eeg_ribbon(ax, .046, .148, .722, BLUE, amplitude=.036, phase_shift=0.3, channels=3)
    arrow(ax, (.160, .722), (.204, .722), BLUE, lw=1.2)
    card(ax, .214, .672, .166, .098, "SecAgg+", "Mean gradients", BLUE, "#FFFFFF",
         heading_size=8.7, detail_size=7.2)
    arrow(ax, (.392, .722), (.426, .722), BLUE, lw=1.2)
    matrix(ax, .438, .688, 4, 1, color=BLUE)
    ax.text(.460, .723, r"$w_B$", va="center", size=10.2, color=BLUE)
    arrow(ax, (.297, .658), (.297, .622), BLUE, lw=1.2)

    # Panel b: Estimate structured curvature at w_B
    ax.text(.034, .602, r"b   Estimate curvature at $w_B$", weight="bold", size=8.4, color=INK)
    ax.text(.044, .565, "Securely aggregated curvature decomposition", size=7.2, color=SLATE)
    shapes = (
        (.052, 4, 4, False, r"$H_B$", r"$d\times d$"),
        (.152, 4, 2, False, r"$U_r$", r"$d\times r$"),
        (.198, 2, 2, True, r"$\Lambda_r$", r"$r\times r$"),
        (.244, 2, 4, False, r"$U_r^{\mathsf{T}}$", r"$r\times d$"),
        (.340, 4, 4, True, r"$D_r$", r"$d\times d$"),
    )
    for x, rows, cols, diag, sym, dim_lbl in shapes:
        matrix(ax, x, .482 + (.070 - rows * .0175) / 2, rows, cols, diag, color=BLUE)
        cx = x + .0056 * cols
        ax.text(cx, .456, sym, ha="center", size=8.3, color=INK)
        ax.text(cx, .428, dim_lbl, ha="center", size=6.1, color=MUTED)
    for x, symbol in ((.121, r"$\approx$"), (.312, "+")):
        ax.text(x, .514, symbol, ha="center", va="center", size=10.5, color=SLATE)

    ax.text(.282, .396, r"$\widetilde{H}_B = U_r\Lambda_r U_r^{\mathsf{T}} + D_r$",
            fontsize=8.0, color=BLUE,
            bbox={"boxstyle": "round,pad=.18", "fc": "white", "ec": "#D2E0EE", "lw": .65})
    arrow(ax, (.185, .418), (.185, .380), BLUE, lw=1.2)

    # Panel c: One-way release package K_B
    ax.text(.034, .358, "c   One-way release to user device", weight="bold", size=8.4, color=BLUE)
    ax.text(.046, .302, r"$K_B = (w_B, U_r, \Lambda_r, D_r, m, \lambda)$", color=BLUE, size=9.1,
            bbox={"boxstyle": "round,pad=.38", "fc": "white", "ec": BLUE, "lw": .9}, zorder=4)
    # Orthogonal wire crossing sharing boundary into Local optimization
    ax.plot([.306, .548, .548], [.311, .311, .572], color=BLUE, lw=1.25, solid_joinstyle="round", zorder=3)
    arrow(ax, (.548, .572), (.572, .572), BLUE, lw=1.25)

    # Panel d: Personalize and calibrate on-device
    ax.text(.578, .850, "d   Personalize and calibrate", weight="bold", size=8.4, color=INK)
    eeg_ribbon(ax, .604, .732, .774, PURPLE, amplitude=.026, phase_shift=0.4, channels=2)
    eeg_ribbon(ax, .808, .936, .774, BLUE, amplitude=.026, phase_shift=2.1, channels=2)
    ax.text(.668, .718, r"Personal history $H_u$", ha="center", color=PURPLE, size=7.4, weight="bold")
    ax.text(.872, .718, r"Current calibration $C_u$", ha="center", color=BLUE, size=7.4, weight="bold")
    arrow(ax, (.668, .698), (.668, .636), PURPLE, lw=1.2)
    arrow(ax, (.872, .698), (.872, .636), BLUE, lw=1.2)

    card(ax, .584, .522, .180, .100, "Local optimization", r"Solve for $\Delta$", TEAL, "#FFFFFF",
         heading_size=8.3, detail_size=7.1)
    card(ax, .806, .522, .156, .100, "Calibration", "Adjust logits", TEAL, "#FFFFFF",
         heading_size=8.3, detail_size=7.1)
    arrow(ax, (.776, .572), (.796, .572), TEAL, lw=1.2)
    arrow(ax, (.884, .508), (.884, .442), TEAL, lw=1.2)

    eeg_ribbon(ax, .592, .712, .392, PURPLE, amplitude=.020, phase_shift=2.9, channels=2)
    ax.text(.652, .336, "Future EEG trial", ha="center", size=7.2, color=PURPLE, weight="bold")
    arrow(ax, (.724, .392), (.764, .392), PURPLE, lw=1.2)
    card(ax, .776, .340, .192, .088, "Personalized prediction", r"$\hat{p}_u(y = 1)$",
         TEAL, "#FFFFFF", heading_size=7.4, detail_size=7.4)

    # Panel e: Exact joint objective -> Structured local objective
    ax.add_patch(FancyBboxPatch((.014, .022), .972, .218,
                                boxstyle="round,pad=0.004,rounding_size=0.016",
                                fc="#F8FAFC", ec=BORDER, lw=.8, zorder=-2))
    ax.text(.032, .212, "e   Exact joint fitting and its structured local approximation",
            size=8.8, weight="bold", color=INK)

    # Pill labels for both objectives
    ax.text(.042, .165, "Exact joint objective", size=7.2, weight="bold", color=SLATE,
            bbox={"boxstyle": "round,pad=.24", "fc": "white", "ec": LINE, "lw": .7})
    ax.text(.042, .082, r"$mL_B(w) + L_{H_u}(w) + \frac{m+1}{2}\lambda\|w\|_2^2$",
            size=9.7, color=INK)

    ax.text(.446, .125, r"Expand at $w_B$", ha="center", size=7.9, color=BLUE, weight="bold")
    arrow(ax, (.378, .090), (.514, .090), BLUE, lw=1.35)

    ax.text(.544, .165, "Structured local objective", size=7.2, weight="bold", color=TEAL,
            bbox={"boxstyle": "round,pad=.24", "fc": "#ECF7F4", "ec": "#BDE0D7", "lw": .7})
    ax.text(.544, .112, r"$\widetilde{J}_u(\Delta) =$", size=10.3, color=INK, ha="left")
    ax.text(.616, .112, r"$L_{H_u}(w_B + \Delta)$", color=PURPLE, size=10.3, ha="left")
    ax.text(.544, .052, r"$+\,\lambda w_B^{\mathsf{T}}\Delta + \frac{1}{2}\Delta^{\mathsf{T}}"
                      r"[m\widetilde{H}_B + (m+1)\lambda I]\Delta$", color=BLUE, size=10.1, ha="left")
    save(fig, 4)


def supplemental():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    response, doses, days, margins = axes.flat
    pal = (BLUE, OCHRE, TEAL)
    title(response, "a", "Participant Brier response")
    rows = series("opt_hist.csv")
    for c, col, style in zip(COHORTS, pal, ("-", "--", ":")):
        rs = [r for r in rows if r["cohort"] == c]
        denom = sum(int(r["count"]) for r in rs)
        response.step(range(8), [100 * int(r["count"]) / denom for r in rs],
                      where="mid", label=c, color=col, ls=style, lw=1.6)
    response.set(xticks=range(8), xticklabels=["<−20", "−20", "−10", "−5", "0", "5", "10", "≥20"],
                 xlabel=r"Brier gain bin ($\times 10^{-3}$, left edge)", ylabel="Participants (%)")
    response.grid(axis="y", color=LINE, lw=.5, zorder=0)
    response.legend(fontsize=6.5, frameon=True, facecolor="white", edgecolor=LINE, framealpha=.94)

    title(doses, "b", "Nested own-history doses")
    rows = series("history_dose.csv")
    for c, col, style in zip(COHORTS, pal, ("-", "--", ":")):
        rs = [r for r in rows if r["cohort"] == c and r["contrast"] == "own_gain_vs_no_history"]
        doses.plot([0] + [int(r["dose"]) for r in rs], [0] + [1000 * float(r["mean"]) for r in rs],
                   linestyle=style, marker="o", color=col, lw=1.6, ms=4.8,
                   markeredgecolor="white", markeredgewidth=.7, label=c)
    doses.set(xlabel="History trials", ylabel=r"Brier gain ($\times 10^{-3}$)")
    doses.grid(color=LINE, lw=.5, zorder=0)
    doses.legend(fontsize=6.5, frameon=True, facecolor="white", edgecolor=LINE, framealpha=.94)

    title(days, "c", "NETBCI: fixed Day 1 history")
    rows = series("longitudinal_utility.csv")
    for idx, day_num in enumerate((2, 3, 4)):
        if idx % 2 == 1:
            days.axhspan(day_num - .42, day_num + .42, facecolor=ZEBRA, edgecolor="none", zorder=0)
    for r in rows:
        if r["contrast"] == "gain_vs_no_history":
            interval(days, r, int(r["target_day"]), TEAL, 1000)
    zero(days)
    days.set(xlabel=r"Brier gain ($\times 10^{-3}$)", yticks=[2, 3, 4], ylabel="Scoring day")
    days.grid(axis="x", color=LINE, lw=.5, zorder=0)

    title(margins, "d", "Sensitivity to joint margins")
    rows = series("joint_privacy_utility.csv")
    margins.axvspan(1.0, 1.18, facecolor=OCHRE, alpha=.06, zorder=0)
    for y, c in enumerate(COHORTS):
        vals = [-100 * float(one(rows, cohort=c, code="F1_minus_P1_C8", contrast="BA")["ci_low"]) / 3,
                float(one(rows, cohort=c, code="F1_minus_P1_C8", contrast="Brier")["ci_high"]) / .005,
                float(one(rows, cohort=c, code="F1_minus_P1_C8", contrast="MAE")["ci_high"]) / .01]
        label, val = max(zip(("BA", "Brier", "MAE"), vals), key=lambda item: item[1])
        margins.plot([0, val], [y, y], color=TEAL, lw=2.0, alpha=.35, solid_capstyle="round", zorder=2)
        margins.plot(val, y, "o", color=TEAL, ms=6.2, markeredgecolor="white", markeredgewidth=.9, zorder=5)
        margins.text(val + .032, y, f"{label} ({val:.2f})", va="center", size=7.0, color=INK, weight="bold")
    cohort_ticks(margins)
    margins.axvline(1.0, color=OCHRE, ls="--", lw=.95, zorder=2)
    margins.set(xlabel="Smallest common margin scale", xlim=(0, 1.16))
    save(fig, "S1")


def local_policies():
    gate = series("ext_gate.csv")
    rolling = series("ext_roll.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), layout="constrained")
    risk, gain, brier, ba = axes.flat
    title(risk, "a", "Participants with worse Brier scores")
    title(gain, "b", "Brier gain versus no history")
    policies = [("Full history vs no history", BLUE, "o"), ("Gated vs no history", TEAL, "s")]
    for axis in (risk, gain):
        cohort_ticks(axis)
    for index, (comparison, color, marker) in enumerate(policies):
        y_offset = -.15 + .30 * index
        for y, cohort in enumerate(COHORTS):
            row = one(gate, cohort=cohort, metric="Brier", comparison=comparison)
            fraction = 100 * int(row["declined"]) / int(row["people"])
            risk.plot([0, fraction], [y + y_offset, y + y_offset], color=color, lw=1.6, alpha=.30, zorder=2)
            risk.plot(fraction, y + y_offset, marker, color=color, ms=5.4,
                      markeredgecolor="white", markeredgewidth=.85,
                      label=("Full history", "C8 gate")[index] if y == 0 else None, zorder=5)
            interval(gain, row, y + y_offset, color, 1000, marker)
    risk.set(xlabel="Participants (%)", xlim=(0, 50))
    risk.legend(loc="upper right", fontsize=6.5, frameon=True, facecolor="white", edgecolor=LINE, framealpha=.94)
    zero(gain)
    gain.set(xlabel=r"Brier gain ($\times 10^{-3}$)")

    for axis, metric, label, heading, scale, xlabel in (
        (brier, "Brier", "c", "NETBCI rolling-history Brier score", 1000, r"Brier gain vs fixed history ($\times 10^{-3}$)"),
        (ba, "BA", "d", "NETBCI rolling-history accuracy", 100, "BA difference vs fixed history (pp)"),
    ):
        title(axis, label, heading)
        cohort_ticks(axis, ("Day 2 · 40 trials", "Day 3 · 80 trials", "Day 4 · 120 trials"))
        for y, day in enumerate((2, 3, 4)):
            interval(axis, one(rolling, day=str(day), metric=metric), y, PURPLE, scale)
        zero(axis)
        axis.set(xlabel=xlabel)
    save(fig, "S2")


def curvature_topography():
    rows = series("ext_topography.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), layout="constrained")
    for ax, direction, label, heading in zip(axes, ("Head", "U1", "U2"), "abc",
                                             ("Background head", "Leading direction",
                                              "Second direction"), strict=True):
        title(ax, label, heading)
        # Subtle ears + head contour + nose triangle
        for side in (-1, 1):
            ax.add_patch(FancyBboxPatch((side * .88 - .04, -.10), .08, .26,
                                        boxstyle="round,pad=0.01,rounding_size=0.04",
                                        ec="#94A3B8", fc="#F8FAFC", lw=.85, zorder=0))
        ax.add_patch(Circle((0, .05), .87, ec="#94A3B8", fc="#F8FAFC", lw=1.0, zorder=1))
        ax.add_patch(Circle((0, .05), .56, ec=LINE, fc="none", lw=.55, ls=":", zorder=1))
        ax.plot([-.12, 0, .12], [.91, 1.03, .91], color="#94A3B8", lw=1.0, zorder=1)
        selected = [row for row in rows if row["direction"] == direction]
        x, y, values = ([float(row[key]) for row in selected] for key in ("x", "y", "magnitude"))
        graphic = ax.scatter(x, y, c=values, s=115, cmap="viridis", vmin=0, vmax=.32,
                             edgecolors="white", linewidths=1.1, zorder=4)
        for a, b, row in zip(x, y, selected, strict=True):
            name = row["sensor"]
            ax.text(a, b - .118, name.replace("Z", "z"), ha="center", va="top",
                    fontsize=7.0, color=SLATE, weight="bold")
        ax.set(xlim=(-1.02, 1.02), ylim=(-.90, 1.08), aspect="equal")
        ax.set_axis_off()
    scale = fig.colorbar(graphic, ax=axes, shrink=.70, pad=.025, ticks=[0, .10, .20, .30])
    scale.outline.set_edgecolor("#94A3B8")
    scale.outline.set_linewidth(.65)
    scale.set_label("Fraction of sensitivity", fontsize=7.4, color=SLATE)
    save(fig, "S3")


if __name__ == "__main__":
    for render in (supplemental, local_policies, curvature_topography):
        render()
