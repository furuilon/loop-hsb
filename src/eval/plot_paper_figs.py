"""Publication-grade figure suite (6 vector PDF + 300 DPI PNG figures) for Loop-HSB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


# Publication typography & Okabe-Ito colorblind-safe palette
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

COLORS = {
    "Ours": "#0072B2",           # deep ocean blue
    "B1": "#D55E00",             # vermilion
    "B2": "#009E73",             # bluish green
    "B2_Mid": "#56B4E9",         # sky blue
    "Ours_NoMid": "#CC79A7",     # reddish purple
    "Ours_LowAnchor": "#E69F00", # amber
    "Upper": "#4D4D4D",          # dark charcoal
    "B0": "#888888",             # muted gray
}

MARKERS = {
    "Ours": "o",
    "B1": "s",
    "B2": "^",
    "B2_Mid": "v",
    "Ours_NoMid": "P",
    "Ours_LowAnchor": "h",
    "Upper": "D",
    "B0": "x",
}

LINESTYLES = {
    "Ours": "-",
    "B1": "-",
    "B2": "-",
    "B2_Mid": "-.",
    "Ours_NoMid": "-.",
    "Ours_LowAnchor": ":",
    "Upper": "--",
    "B0": ":",
}

LABELS = {
    "Ours": "Loop-HSB (Full)",
    "Ours_NoMid": "Loop-HSB (w/o Mid-Sup)",
    "B2": "FlatGPT + HSB",
    "B2_Mid": "FlatGPT + Mid-Aux",
    "B1": "Majority Voting (B1)",
    "Upper": r"Upper (Oracle)$^\dagger$",
    "B0": "Atomic Base ($M_0$)",
}


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, Any]:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    w_in, h_in = fig.get_size_inches()
    plt.close(fig)
    return {
        "pdf": str(pdf_path),
        "png": str(png_path),
        "pdf_bytes": pdf_path.stat().st_size,
        "png_bytes": png_path.stat().st_size,
        "size_in": [round(float(w_in), 2), round(float(h_in), 2)],
    }


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#333333",
    lw: float = 1.0,
    fontsize: float = 8.5,
    bold: bool = False,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1a1a1a",
    )


def _draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#444444",
    lw: float = 1.1,
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(arr)


def plot_fig1_method_overview(out_dir: Path) -> dict[str, Any]:
    """Two-panel schematic: (a) 2+2 Homomorphic Decomposition & Midpoint Extraction; (b) LoopTRM Midpoint Supervision."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)

    for ax in (ax1, ax2):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

    # Panel (a): 2+2 Heterogeneous Homomorphic Decomposition
    ax1.set_title("(a) Verifier-Free 2+2 Homomorphic Decomposition & Midpoint Extraction", pad=8, fontweight="bold")
    _draw_box(ax1, 0.02, 0.42, 0.21, 0.20, "Unlabeled Input\n$(s_0, P)$\n$H > B_{\\max}$", fc="#EDF4FA", ec="#0072B2", lw=1.2, bold=True)

    views = [
        (0.80, "$\\pi_1$: Canonical Cut A\n(flat IFNZ unroll)", "#E8F4F8", "#0072B2"),
        (0.58, "$\\pi_2$: Staggered Cut B\n(or $\\sigma_2 \\neq \\sigma_1$ at $B_{\\max}{=}1$)", "#E8F4F8", "#0072B2"),
        (0.36, "$\\pi_3$: Register Perm $\\sigma_1 \\in S_4$\n+ inverse $\\sigma_1^{-1}$ restore", "#EAF7F2", "#009E73"),
        (0.14, "$\\pi_4$: Algebraic Dual\n+ hazard-free swaps", "#F7EEF4", "#CC79A7"),
    ]
    for y0, lbl, fc, ec in views:
        _draw_box(ax1, 0.30, y0, 0.34, 0.15, lbl, fc=fc, ec=ec, lw=1.0, fontsize=8.0)
        _draw_arrow(ax1, (0.235, 0.52), (0.295, y0 + 0.075), color=ec, lw=1.0)
        _draw_arrow(ax1, (0.645, y0 + 0.075), (0.715, 0.54), color=ec, lw=1.0)

    _draw_box(
        ax1,
        0.72,
        0.41,
        0.26,
        0.25,
        "Direct-Free\n$\\geq 3/4$ Consensus\n$\\hat{s}^* \\in \\mathbb{Z}_{16}^4$",
        fc="#FFF5E6",
        ec="#D55E00",
        lw=1.3,
        bold=True,
        fontsize=8.5,
    )
    _draw_box(
        ax1,
        0.72,
        0.10,
        0.26,
        0.20,
        "Winning Boundary\nMidpoint State\n$(s_{\\mathrm{mid}}, \\alpha \\in [0.3,0.7])$",
        fc="#EBF5FB",
        ec="#0072B2",
        lw=1.1,
        fontsize=8.0,
    )
    _draw_arrow(ax1, (0.85, 0.405), (0.85, 0.305), color="#0072B2", lw=1.1, ls="--")
    ax1.text(0.47, 0.03, "All chunks executed by frozen $M_{r-1}$ within safe horizon $B_{\\max}$ (zero external oracle)", ha="center", va="center", fontsize=8.0, style="italic", color="#444444")

    # Panel (b): LoopTRM Recurrent Core with Midpoint & Terminal Supervision
    ax2.set_title("(b) LoopTRM Dual-Latent Core & Checkpointed Midpoint Supervision", pad=8, fontweight="bold")
    _draw_box(ax2, 0.02, 0.68, 0.24, 0.18, "Input Encoder\n(1-Layer RoPE)\n$\\rightarrow X \\in \\mathbb{R}^{L \\times 256}$", fc="#EDF4FA", ec="#0072B2", lw=1.1, fontsize=8.0)
    _draw_box(ax2, 0.02, 0.36, 0.24, 0.18, "Dual Latent Init\n$Z_0, Y_0 \\in \\mathbb{R}^{4 \\times 256}$", fc="#F2F2F2", ec="#555555", lw=1.0, fontsize=8.0)

    _draw_box(ax2, 0.33, 0.45, 0.29, 0.34, "Shared 2-Layer Core\n($t = 1 \\dots T$)\n$[Y_{t-1}, Z_{t-1}{+}X] \\to Z_t$\nGated Residual $Y_t$\n(Checkpointed BPTT)", fc="#EAF7F2", ec="#009E73", lw=1.3, fontsize=8.0, bold=True)
    _draw_arrow(ax2, (0.265, 0.77), (0.325, 0.68), color="#0072B2")
    _draw_arrow(ax2, (0.265, 0.45), (0.325, 0.55), color="#555555")
    _draw_arrow(ax2, (0.44, 0.805), (0.51, 0.805), color="#009E73", rad=-0.65)
    ax2.text(0.475, 0.895, "Weight-tied recurrence", ha="center", va="center", fontsize=7.8, color="#007052")

    _draw_box(ax2, 0.70, 0.66, 0.28, 0.19, "Shared 4-Step AR Head\nat $t_{\\mathrm{mid}} = \\lfloor \\alpha T \\rfloor$\n$\\mathcal{L}_{\\mathrm{mid}}(Y_{t_{\\mathrm{mid}}}, s_{\\mathrm{mid}})$", fc="#EBF5FB", ec="#0072B2", lw=1.1, fontsize=7.8)
    _draw_box(ax2, 0.70, 0.36, 0.28, 0.19, "Shared 4-Step AR Head\nat $t \\in \\{T{-}1, T\\}$\n$\\mathcal{L}_{\\mathrm{final}}(Y_t, \\hat{s}^*)$", fc="#FFF5E6", ec="#D55E00", lw=1.2, fontsize=7.8)
    _draw_box(ax2, 0.27, 0.08, 0.71, 0.18, "Objective: $\\mathcal{L} = \\mathcal{L}_{\\mathrm{final}} + 0.5\\,\\mathcal{L}_{\\mathrm{mid}} + \\lambda_{\\mathrm{fp}}\\|Y_T - Y_{T-1}\\|_2^2$\nReset-to-$M_0$: 45% New Frontier + 25% History + 30% Atomic Anchors", fc="#F7F7F7", ec="#4D4D4D", lw=1.0, fontsize=7.5)

    _draw_arrow(ax2, (0.625, 0.68), (0.695, 0.75), color="#0072B2")
    _draw_arrow(ax2, (0.625, 0.54), (0.695, 0.46), color="#D55E00")
    _draw_arrow(ax2, (0.84, 0.355), (0.84, 0.265), color="#4D4D4D", ls="--")

    return _save_dual(fig, out_dir, "fig1_method_overview")


def plot_fig2_horizon_and_scaling(agg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Two-panel main results: (a) 3-seed Exact Match across H; (b) Test-Time Compute Scaling across T."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), constrained_layout=True)

    horizons = [int(h) for h in agg["k2"]["horizons"]]
    plot_order = ["B0", "B1", "B2", "B2_Mid", "Ours_NoMid", "Ours", "Upper"]
    for name in plot_order:
        if name not in agg["k2"]["models"]:
            continue
        m = agg["k2"]["models"][name]
        xs = [h for h in horizons if str(h) in m]
        means = np.array([m[str(h)]["mean"] * 100.0 for h in xs])
        stds = np.array([m[str(h)]["std"] * 100.0 for h in xs])
        lw = 2.4 if name == "Ours" else 1.6
        ms = 5.5 if name == "Ours" else 4.5
        ax1.plot(
            xs,
            means,
            label=LABELS.get(name, name),
            color=COLORS.get(name, "#333333"),
            marker=MARKERS.get(name, "o"),
            linestyle=LINESTYLES.get(name, "-"),
            linewidth=lw,
            markersize=ms,
            zorder=5 if name == "Ours" else 3,
        )
        if np.any(stds > 0):
            ax1.fill_between(
                xs,
                np.clip(means - stds, 0.0, 100.0),
                np.clip(means + stds, 0.0, 100.0),
                color=COLORS.get(name, "#333333"),
                alpha=0.14,
            )

    ax1.set_xticks(horizons)
    ax1.set_xlabel("Program Horizon $H$ (Disjoint OOD CFG Skeletons for $H \\geq 4$)")
    ax1.set_ylabel("Exact Match Accuracy (%)")
    ax1.set_title("(a) Horizon Generalization (3-Seed Mean $\\pm$ Std)")
    ax1.set_ylim(-3, 105)
    ax1.grid(True)
    ax1.legend(frameon=False, loc="upper right", ncol=1)

    ttc_steps = [int(t) for t in agg["k2"]["ttc_steps"]]
    ttc_colors = ["#0072B2", "#009E73", "#CC79A7", "#D55E00"]
    ttc_markers = ["o", "^", "s", "D"]
    for idx, (h_str, curve) in enumerate(sorted(agg["k2"]["ttc_scaling"].items(), key=lambda kv: int(kv[0]))):
        ts = [t for t in ttc_steps if str(t) in curve]
        means = np.array([curve[str(t)]["mean"] * 100.0 for t in ts])
        stds = np.array([curve[str(t)]["std"] * 100.0 for t in ts])
        c = ttc_colors[idx % len(ttc_colors)]
        ax2.plot(
            ts,
            means,
            label=f"Horizon $H={h_str}$",
            color=c,
            marker=ttc_markers[idx % len(ttc_markers)],
            linewidth=2.0,
            markersize=5.0,
        )
        if np.any(stds > 0):
            ax2.fill_between(
                ts,
                np.clip(means - stds, 0.0, 100.0),
                np.clip(means + stds, 0.0, 100.0),
                color=c,
                alpha=0.14,
            )

    ax2.set_xticks(ttc_steps)
    ax2.set_xlabel("Inference Recurrent Steps $T$ (Fixed Weights)")
    ax2.set_ylabel("Exact Match Accuracy (%)")
    ax2.set_title("(b) Test-Time Compute Scaling (Loop-HSB Full)")
    ax2.set_ylim(-1.2, 42)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.grid(True)
    ax2.legend(frameon=False, loc="best")

    return _save_dual(fig, out_dir, "fig2_horizon_and_scaling")


def plot_fig3_pass_at_k(agg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Two-panel log-x pass@k (k=1..64) support expansion on informative unseen composite horizons."""
    all_h = sorted(agg["k1"].keys(), key=int)
    # Pick the two highest horizons with non-trivial Ours signal (fallback to first two horizons)
    active_h = [
        h for h in all_h if "Ours" in agg["k1"][h] and agg["k1"][h]["Ours"].get("64", {}).get("mean", 0.0) > 0.02
    ]
    if len(active_h) >= 2:
        chosen_h = active_h[-2:]
    elif len(all_h) >= 2:
        chosen_h = all_h[:2]
    else:
        chosen_h = all_h

    fig, axes = plt.subplots(1, len(chosen_h), figsize=(5.3 * len(chosen_h), 3.8), sharey=False, constrained_layout=True)
    if len(chosen_h) == 1:
        axes = [axes]

    show_models = ["B0", "B1", "B2", "B2_Mid", "Ours_NoMid", "Ours", "Upper"]
    for idx, (ax, h_str) in enumerate(zip(axes, chosen_h)):
        ymax = 0.0
        for name in show_models:
            if name not in agg["k1"][h_str]:
                continue
            curve = agg["k1"][h_str][name]
            ks = sorted(int(k) for k in curve)
            means = np.array([curve[str(k)]["mean"] * 100.0 for k in ks])
            stds = np.array([curve[str(k)]["std"] * 100.0 for k in ks])
            ymax = max(ymax, float(np.max(means + stds)))
            lw = 2.4 if name == "Ours" else 1.5
            ax.plot(
                ks,
                means,
                label=LABELS.get(name, name),
                color=COLORS.get(name, "#333333"),
                marker=MARKERS.get(name, "o"),
                linestyle=LINESTYLES.get(name, "-"),
                linewidth=lw,
                markersize=4.8,
            )
            if np.any(stds > 0):
                ax.fill_between(
                    ks,
                    np.clip(means - stds, 0.0, 100.0),
                    np.clip(means + stds, 0.0, 100.0),
                    color=COLORS.get(name, "#333333"),
                    alpha=0.14,
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlabel("Sampling Budget $k$ (log scale)")
        ax.set_ylabel("Unbiased pass@$k$ Exact Match (%)")
        panel_lbl = chr(ord("a") + idx)
        ax.set_title(f"({panel_lbl}) Support Expansion at Horizon $H={h_str}$")
        ax.set_ylim(-0.04 * max(12.0, ymax), min(105.0, max(12.0, ymax * 1.18)))
        ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    return _save_dual(fig, out_dir, "fig3_pass_at_k")


def plot_fig4_error_decorrelation(agg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Two-panel theory validation: (a) log-y collision rate kappa + purity; (b) accept vs purity vs H=1 retention."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)

    ours = agg["k4"].get("ours_trajectory", [])
    b1 = agg["k4"].get("b1_trajectory", [])

    # Panel (a): Log-y wrong-answer collision rate kappa (left) + purity bars/lines (right)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)

    eps_floor = 1e-4
    if ours:
        oh = [x["h_target"] for x in ours]
        ok = np.maximum(eps_floor, np.array([x["kappa_uncond"]["mean"] for x in ours]))
        op = np.array([x["purity"]["mean"] * 100.0 for x in ours])
        ax1.plot(oh, ok, color=COLORS["Ours"], marker="o", linewidth=2.2, label="$\\kappa_{\\mathrm{dec}}$ (Loop-HSB)")
        ax1_r.plot(oh, op, color=COLORS["Ours"], marker="^", linestyle="--", linewidth=1.8, alpha=0.85, label="Purity (Loop-HSB)")

    if b1:
        bh = [x["h_target"] for x in b1]
        bk = np.maximum(eps_floor, np.array([x["kappa_uncond"]["mean"] for x in b1]))
        bp = np.array([x["purity"]["mean"] * 100.0 for x in b1])
        ax1.plot(bh, bk, color=COLORS["B1"], marker="s", linewidth=2.0, label="$\\kappa_{\\mathrm{samp}}$ (B1 MajVote)")
        ax1_r.plot(bh, bp, color=COLORS["B1"], marker="v", linestyle="--", linewidth=1.8, alpha=0.85, label="Purity (B1 MajVote)")

    ax1.set_yscale("log")
    ax1.set_ylim(eps_floor * 0.6, 2.0)
    ax1.set_xlabel("Bootstrap Target Horizon $H_r$")
    ax1.set_ylabel("Unconditional Error Collision $\\kappa$ (log scale, $\\downarrow$)")
    ax1_r.set_ylabel("Pseudo-Label True Purity (%, $\\uparrow$)")
    ax1_r.set_ylim(-5, 108)
    ax1.set_title("(a) Error Collision Rate $\\kappa$ vs. Pseudo-Label Purity")
    ax1.grid(True)

    h1_l, l1_l = ax1.get_legend_handles_labels()
    h1_r, l1_r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1_l + h1_r, l1_l + l1_r, frameon=False, loc="center right", fontsize=8.0)

    # Panel (b): Acceptance rate vs True Purity vs H=1 Atomic Retention across rounds
    if ours:
        oh = [x["h_target"] for x in ours]
        o_acc = np.array([x["accept_rate"]["mean"] * 100.0 for x in ours])
        o_pur = np.array([x["purity"]["mean"] * 100.0 for x in ours])
        ax2.plot(oh, o_acc, color=COLORS["Ours"], marker="o", linestyle=":", linewidth=1.8, label="Loop-HSB Accept Rate")
        ax2.plot(oh, o_pur, color=COLORS["Ours"], marker="o", linestyle="-", linewidth=2.2, label="Loop-HSB True Purity")
        if all("h1_retention" in x for x in ours):
            o_ret = np.array([x["h1_retention"]["mean"] * 100.0 for x in ours])
            ax2.plot(oh, o_ret, color=COLORS["B2"], marker="D", linestyle="-.", linewidth=2.0, label="Loop-HSB $H{\\leq}1$ Retention")

    if b1:
        bh = [x["h_target"] for x in b1]
        b_acc = np.array([x["accept_rate"]["mean"] * 100.0 for x in b1])
        b_pur = np.array([x["purity"]["mean"] * 100.0 for x in b1])
        ax2.plot(bh, b_acc, color=COLORS["B1"], marker="s", linestyle=":", linewidth=1.8, label="B1 Accept Rate")
        ax2.plot(bh, b_pur, color=COLORS["B1"], marker="s", linestyle="-", linewidth=2.0, label="B1 True Purity")
        if all("h1_retention" in x for x in b1):
            b_ret = np.array([x["h1_retention"]["mean"] * 100.0 for x in b1])
            ax2.plot(bh, b_ret, color=COLORS["Ours_NoMid"], marker="x", linestyle="-.", linewidth=1.8, label="B1 $H{\\leq}1$ Retention")

    ax2.set_xlabel("Bootstrap Target Horizon $H_r$")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(-5, 108)
    ax2.set_title("(b) Consensus Collapse vs. Atomic Retention Across Rounds")
    ax2.grid(True)
    ax2.legend(frameon=False, loc="best", ncol=1, fontsize=7.8)

    return _save_dual(fig, out_dir, "fig4_error_decorrelation")


def plot_fig5_latent_dynamics(agg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Two-panel mechanistic probe: (a) midpoint & final state linear probes over t; (b) fixed-point contraction."""
    k5 = agg["k5"]
    steps = k5["steps"]
    f_m = np.array([x["mean"] * 100.0 for x in k5["final_state_probe_em"]])
    f_s = np.array([x["std"] * 100.0 for x in k5["final_state_probe_em"]])

    has_mid = "midpoint_state_probe_em" in k5
    mid_src = k5["midpoint_state_probe_em"] if has_mid else k5["intermediate_state_probe_em"]
    m_m = np.array([x["mean"] * 100.0 for x in mid_src])
    m_s = np.array([x["std"] * 100.0 for x in mid_src])

    d_steps = k5["delta_steps"]
    dn_m = np.array([x["mean"] for x in k5["contraction_l2_norm"]])
    dn_s = np.array([x["std"] for x in k5["contraction_l2_norm"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7), constrained_layout=True)

    ax1.plot(steps, m_m, label="Midpoint State $s_{\\lfloor H/2 \\rfloor}$ Probe", color=COLORS["B2"], marker="^", linestyle="--", linewidth=2.0)
    ax1.fill_between(steps, np.clip(m_m - m_s, 0, 100), np.clip(m_m + m_s, 0, 100), color=COLORS["B2"], alpha=0.14)

    ax1.plot(steps, f_m, label="Final State $s_H$ Probe", color=COLORS["Ours"], marker="o", linewidth=2.3)
    ax1.fill_between(steps, np.clip(f_m - f_s, 0, 100), np.clip(f_m + f_s, 0, 100), color=COLORS["Ours"], alpha=0.14)

    t_mid_mark = max(1, len(steps) // 2)
    ax1.axvline(t_mid_mark, color="#666666", linestyle=":", linewidth=1.1, label=f"Midpoint Step $t={t_mid_mark}$")
    ax1.set_xticks(steps)
    ax1.set_xlabel("Recurrent Step $t$")
    ax1.set_ylabel("Linear Probe Exact Match (%)")
    ax1.set_title(f"(a) Latent Register Decoding Across Steps ($H={k5['horizon']}$)")
    top_probe = max(float(np.max(m_m + m_s)), float(np.max(f_m + f_s)), 25.0)
    ax1.set_ylim(-1.5, min(105.0, top_probe * 1.45))
    ax1.grid(True)
    ax1.legend(frameon=False, loc="upper right")

    ax2.plot(d_steps, dn_m, color=COLORS["Ours"], marker="D", linewidth=2.2, label=r"$\|Y_t - Y_{t-1}\|_2$")
    ax2.fill_between(d_steps, np.maximum(0.0, dn_m - dn_s), dn_m + dn_s, color=COLORS["Ours"], alpha=0.15)
    ax2.set_xticks(d_steps)
    ax2.set_xlabel("Recurrent Step $t$")
    ax2.set_ylabel(r"Mean Latent Step Update $\|Y_t - Y_{t-1}\|_2$")
    ax2.set_title("(b) Fixed-Point Contraction Dynamics")
    ax2.grid(True)
    ax2.legend(frameon=False, loc="upper right")

    return _save_dual(fig, out_dir, "fig5_latent_dynamics")


def plot_fig6_ablation_and_scaling(
    agg: dict[str, Any],
    out_dir: Path,
    baseline_3k_path: Path | None = None,
) -> dict[str, Any]:
    """Two-panel component ablation: (a) 3k vs 18k sample-complexity scaling; (b) component ablation bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), constrained_layout=True)
    k2 = agg["k2"]["models"]

    # Panel (a): 3k vs 18k scaling comparison on H in {1, 2, 4, 8}
    b3k = json.loads(baseline_3k_path.read_text(encoding="utf-8")) if (baseline_3k_path and baseline_3k_path.exists()) else None
    hs = ["1", "2", "4", "8"]
    x_pos = np.arange(len(hs))
    w = 0.25

    def _vals(model_dict: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
        if not model_dict:
            return np.zeros(len(hs)), np.zeros(len(hs))
        means = np.array([model_dict.get(h, {}).get("mean", 0.0) * 100.0 for h in hs])
        stds = np.array([model_dict.get(h, {}).get("std", 0.0) * 100.0 for h in hs])
        return means, stds

    m18, s18 = _vals(k2.get("Ours"))
    m18_b2, s18_b2 = _vals(k2.get("B2"))
    m3, s3 = _vals(b3k["k2"]["models"].get("Ours") if b3k else None)

    ax1.bar(x_pos - w, m3, width=w, yerr=s3, capsize=3, color=COLORS["B0"], alpha=0.85, label="Loop-HSB (3k/round, 10% Anc.)")
    ax1.bar(x_pos, m18_b2, width=w, yerr=s18_b2, capsize=3, color=COLORS["B2"], alpha=0.85, label="FlatGPT+HSB (18k, 30% Anc.)")
    ax1.bar(x_pos + w, m18, width=w, yerr=s18, capsize=3, color=COLORS["Ours"], alpha=0.92, label="Loop-HSB Full (18k, Mid-Sup)")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"$H={h}$" for h in hs])
    ax1.set_ylabel("Exact Match Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Sample-Complexity Scaling (3k vs. 18k/Round)")
    ax1.grid(True, axis="y")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)

    # Panel (b): Component ablation bars (H=1, H=2, H=4)
    ab_specs = [
        ("Full", "Ours", COLORS["Ours"]),
        ("w/o Mid-Sup", "Ours_NoMid", COLORS["Ours_NoMid"]),
        (r"w/o 30% Anc.$^\dagger$", "Ours_LowAnchor", COLORS["Ours_LowAnchor"]),
        ("w/o Het-Views", "B1", COLORS["B1"]),
    ]
    ab_specs = [(lbl, key, col) for lbl, key, col in ab_specs if key in k2]
    x_ab = np.arange(len(ab_specs))
    wb = 0.25
    single_seed_keys = {"Ours_LowAnchor", "Upper"}
    for h_idx, (h_key, hatch, alpha_v) in enumerate([("1", "", 0.92), ("2", "//", 0.78), ("4", "..", 0.65)]):
        ms = [k2[key].get(h_key, {}).get("mean", 0.0) * 100.0 for _, key, _ in ab_specs]
        ss_raw = [k2[key].get(h_key, {}).get("std", 0.0) * 100.0 for _, key, _ in ab_specs]
        ss_plot = [np.nan if key in single_seed_keys else err for (_, key, _), err in zip(ab_specs, ss_raw)]
        bars = ax2.bar(
            x_ab + (h_idx - 1) * wb,
            ms,
            width=wb,
            yerr=ss_plot,
            capsize=2.5,
            color=["#0072B2", "#009E73", "#D55E00"][h_idx],
            alpha=alpha_v,
            hatch=hatch,
            edgecolor="#222222",
            linewidth=0.5,
            label=f"$H={h_key}$",
        )
        for bar, val, err in zip(bars, ms, ss_raw):
            if val >= 2.0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    min(110.0, val + err + 2.0),
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

    ax2.set_xticks(x_ab)
    ax2.set_xticklabels([lbl for lbl, _, _ in ab_specs], fontsize=8.5)
    ax2.set_ylabel("Exact Match Accuracy (%)")
    ax2.set_ylim(0, 120)
    ax2.set_title("(b) Component Ablation Across Horizons")
    ax2.grid(True, axis="y")
    ax2.legend(frameon=False, loc="upper right", ncol=3, fontsize=8.2)

    return _save_dual(fig, out_dir, "fig6_ablation_and_scaling")


def generate_all_figures(
    agg_json: str | Path = "results/aggregated_eval.json",
    out_dir: str | Path = "paper/figures",
    baseline_3k_json: str | Path | None = "results/baseline_3k/aggregated_eval_3k.json",
) -> dict[str, Any]:
    agg = json.loads(Path(agg_json).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b3k_p = Path(baseline_3k_json) if baseline_3k_json else None

    manifest = {
        "fig1_method_overview": plot_fig1_method_overview(out),
        "fig2_horizon_and_scaling": plot_fig2_horizon_and_scaling(agg, out),
        "fig3_pass_at_k": plot_fig3_pass_at_k(agg, out),
        "fig4_error_decorrelation": plot_fig4_error_decorrelation(agg, out),
        "fig5_latent_dynamics": plot_fig5_latent_dynamics(agg, out),
        "fig6_ablation_and_scaling": plot_fig6_ablation_and_scaling(agg, out, baseline_3k_path=b3k_p),
    }
    for name, info in manifest.items():
        assert info["pdf_bytes"] > 5000 and info["png_bytes"] > 10000, f"Figure {name} appears empty: {info}"
    print(f"Generated and verified all 6 publication PDF+PNG figures in {out}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Loop-HSB publication figures (PDF + 300 DPI PNG)")
    parser.add_argument("--agg-json", default="results/aggregated_eval.json")
    parser.add_argument("--out-dir", default="paper/figures")
    parser.add_argument("--baseline-3k", default="results/baseline_3k/aggregated_eval_3k.json")
    args = parser.parse_args()
    manifest = generate_all_figures(args.agg_json, args.out_dir, args.baseline_3k)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
