#!/usr/bin/env python3
"""Render the current-system Figure 6 (main text, three focus targets) and the full-panel Supporting figure (new file, 2026-11-14).

Reads only the tables written by scrdti_20261114_figure6_current.py --mode metrics (outputs/reports/scrdti_revision_20261114/figure6_current/tables)
plus the discovery-set label counts of the frozen run (discovery labels only).  Nothing is recomputed here; every plotted number is in source_data/*.csv.

Main figure   three panels in the style of the original Figure 6: a  confirmation AUPRC (GRAM-DTI, EviDTI, SCR-DTI; 95% ligand-bootstrap intervals; black bar = prevalence,
              the AUPRC of a random ranking), b  run-level AUPRC change of SCR-DTI against the stronger baseline of the same run (dots) with the seed-ensemble change (diamond) and
              its 95% bootstrap interval, c  confirmation AUROC.
Supporting    all 18 targets: a AUPRC, b paired AUPRC difference (colour = interval position), c AUROC, d discovery rows; focus targets highlighted.
Usage: python scrdti_20261114_figure6_render.py [--root <figure6_current dir>] [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

C = {"gramdti": "#686870", "evidti": "#3066A8", "final": "#0C726C"}
NAME = {"gramdti": "GRAM-DTI", "evidti": "EviDTI", "final": "SCR-DTI"}
VERMILION = "#B44206"
BEIGE = "#F5F0E8"
SHADE = "#EDF0F4"
POS = "#78B4AE"
NEG = "#B44206"
GRID = "#E3E3E3"
SEEDS = (104729, 130363, 155921)


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.8,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def export(fig, base: Path):
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600}), ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})):
        try:
            fig.savefig(base.with_suffix("." + ext), **kw)
        except Exception as e:                                 # TIFF needs Pillow; the other formats are always written
            print("skip", ext, type(e).__name__)


def letter(ax, s):
    ax.text(-0.02, 1.18, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def fmt_delta(v):
    return f"{v:+.3f}"


def main_figure(tab: pd.DataFrame, run: pd.DataFrame, targets: list[str], base: Path):
    style()
    n = len(targets)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 1.25 + 0.52 * n), gridspec_kw=dict(wspace=0.46, left=0.075, right=0.985, top=0.80, bottom=0.19))
    a, b, c = axs
    t = tab.set_index("target").loc[targets]
    ypos = {tg: n - 1 - i for i, tg in enumerate(targets)}
    off = {"final": 0.24, "evidti": 0.0, "gramdti": -0.24}
    # a / c : metric with bootstrap intervals
    for ax, met in ((a, "auprc"), (c, "auroc")):
        for tg in targets:
            for m in ("gramdti", "evidti", "final"):
                y = ypos[tg] + off[m]
                v, lo, hi = t.loc[tg, f"{met}_{m}"], t.loc[tg, f"{met}_{m}_lo"], t.loc[tg, f"{met}_{m}_hi"]
                lw = 1.3 if m == "final" else 0.9
                ax.plot([lo, hi], [y, y], color=C[m], lw=lw, alpha=0.95 if m == "final" else 0.65, solid_capstyle="butt", zorder=2)
                ax.plot([lo, lo], [y - 0.055, y + 0.055], color=C[m], lw=0.8, zorder=2)
                ax.plot([hi, hi], [y - 0.055, y + 0.055], color=C[m], lw=0.8, zorder=2)
                ax.scatter([v], [y], s=17 if m == "final" else 12, color=C[m], zorder=3, linewidths=0)
            if met == "auprc":
                p = t.loc[tg, "prevalence"]
                ax.plot([p, p], [ypos[tg] - 0.36, ypos[tg] + 0.36], color="black", lw=1.5, zorder=1, solid_capstyle="butt")
        ax.set_yticks([ypos[tg] for tg in targets])
        ax.set_ylim(-0.6, n - 0.4)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    a.set_yticklabels(targets)
    c.set_yticklabels([])
    c.axvline(0.5, color="#9A9A9A", lw=0.7, ls=(0, (2, 2)), zorder=1)
    lo_a = min(t.prevalence.min(), *(t[f"auprc_{m}_lo"].min() for m in C)) - 0.03
    a.set_xlim(max(0.0, np.floor(lo_a * 20) / 20), 1.0 + 0.012)
    lo_c, hi_c = min(t[f"auroc_{m}_lo"].min() for m in C), max(t[f"auroc_{m}_hi"].max() for m in C)
    c.set_xlim(max(0.0, np.floor((lo_c - 0.03) * 20) / 20), min(1.0, np.ceil((hi_c + 0.03) * 20) / 20))
    a.set_xlabel("Confirmation AUPRC")
    c.set_xlabel("Confirmation AUROC")
    a.set_title("Target-level ranking", fontweight="bold", loc="left")
    c.set_title("Secondary discrimination", fontweight="bold", loc="left")
    # b : run-level direction
    rr = run.set_index(["target", "seed"])
    allv = []
    for tg in targets:
        y0 = ypos[tg]
        runs = [rr.loc[(tg, s), "d_final_vs_base"] for s in SEEDS]
        lo, hi, d = t.loc[tg, "d_auprc_final_vs_base_lo"], t.loc[tg, "d_auprc_final_vs_base_hi"], t.loc[tg, "d_auprc_final_vs_base"]
        allv += runs + [lo, hi, d]
        b.plot([lo, hi], [y0, y0], color=C["final"], lw=1.3, alpha=0.85, solid_capstyle="butt", zorder=2)
        for k, v in enumerate(runs):
            b.scatter([v], [y0 + (k - 1) * 0.2], s=11, color=C["final"], zorder=3, linewidths=0)
        b.scatter([d], [y0], s=30, marker="D", color="black", zorder=4, linewidths=0)
    xmin, xmax = min(allv + [0.0]), max(allv + [0.0])
    pad = 0.08 * (xmax - xmin + 1e-9)
    b.set_xlim(xmin - pad, xmax + 0.30 * (xmax - xmin + 1e-9) + pad)
    b.axvline(0.0, color="#6B6B6B", lw=0.8, ls=(0, (1.5, 2.2)), zorder=1)
    for tg in targets:
        b.text(b.get_xlim()[1], ypos[tg], fmt_delta(t.loc[tg, "d_auprc_final_vs_base"]), ha="right", va="center", fontsize=6.8, color="#222222")
    b.set_yticks([ypos[tg] for tg in targets])
    b.set_yticklabels([])
    b.set_ylim(-0.6, n - 0.4)
    b.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    b.set_axisbelow(True)
    b.set_xlabel("Δ AUPRC vs strongest baseline")
    b.set_title("Across-run direction", fontweight="bold", loc="left")
    for ax, s in ((a, "a"), (b, "b"), (c, "c")):
        letter(ax, s)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C[m], markersize=4.5, label=NAME[m]) for m in ("gramdti", "evidti", "final")]
    handles.append(Line2D([0], [0], color="black", lw=1.5, label="Prevalence"))
    handles.append(Line2D([0], [0], marker="D", color="none", markerfacecolor="black", markersize=4.2, label="Seed ensemble"))
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=6.8, handletextpad=0.3, columnspacing=1.4)
    export(fig, base)
    plt.close(fig)


def support_figure(tab: pd.DataFrame, run: pd.DataFrame, focus: list[str], disc: pd.DataFrame, base: Path):
    """All 18 targets in the layout of the archived Figure 6 (rows by ascending prevalence; markers: SCR-DTI circle, GRAM-DTI square, EviDTI triangle)."""
    style()
    t = tab.sort_values(["prevalence", "target"], ascending=[True, True]).reset_index(drop=True)
    n = len(t)
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 1.55 + 0.255 * n), gridspec_kw=dict(wspace=0.12, width_ratios=[1.35, 1.0, 1.0, 0.72], left=0.165, right=0.985, top=0.865, bottom=0.075))
    ypos = {tg: n - 1 - i for i, tg in enumerate(t.target)}
    off = {"evidti": 0.2, "final": 0.0, "gramdti": -0.2}
    mk = {"final": "o", "gramdti": "s", "evidti": "^"}
    for tg in focus:
        if tg in ypos:
            for ax in axs:
                ax.add_patch(Rectangle((0, ypos[tg] - 0.5), 1, 1, transform=ax.get_yaxis_transform(), facecolor=BEIGE, edgecolor="none", zorder=0))
    axs[2].axvspan(0.0, 0.5, color=SHADE, zorder=0.2)
    for ax, met in ((axs[0], "auprc"), (axs[2], "auroc")):
        for r in t.itertuples(index=False):
            for m_ in ("gramdti", "evidti", "final"):
                y = ypos[r.target] + off[m_]
                v, lo, hi = getattr(r, f"{met}_{m_}"), getattr(r, f"{met}_{m_}_lo"), getattr(r, f"{met}_{m_}_hi")
                ax.plot([lo, hi], [y, y], color=C[m_], lw=0.8, alpha=0.9, zorder=2, solid_capstyle="butt")
                ax.scatter([v], [y], s=11, marker=mk[m_], color=C[m_], zorder=3, linewidths=0)
            if met == "auprc":
                ax.plot([r.prevalence] * 2, [ypos[r.target] - 0.36, ypos[r.target] + 0.36], color="#222222", lw=1.9, zorder=1, solid_capstyle="butt")
    axs[2].axvline(0.5, color="#555555", lw=0.7, zorder=1)
    for r in t.itertuples(index=False):
        y = ypos[r.target]
        lo, hi, d = r.d_auprc_final_vs_base_lo, r.d_auprc_final_vs_base_hi, r.d_auprc_final_vs_base
        col = C["final"] if lo > 0 else (VERMILION if hi < 0 else "#555B63")
        axs[1].plot([lo, hi], [y, y], color=col, lw=0.9, zorder=2, solid_capstyle="butt")
        axs[1].scatter([d], [y], s=13, color=col if (lo > 0 or hi < 0) else "white", edgecolors=col, linewidths=0.8, zorder=3)
        pos, neg = int(disc.loc[r.target, "positives"]), int(disc.loc[r.target, "negatives"])
        axs[3].barh(y, pos, height=0.62, color=POS, zorder=2)
        axs[3].barh(y, neg, left=pos, height=0.62, color=NEG, zorder=2)
        axs[3].text(pos + neg + 8, y, f"{pos}/{neg}", va="center", fontsize=5.8, color="#222222")
    axs[1].axvline(0.0, color="#222222", lw=0.8, zorder=1)
    for ax in axs:
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([ypos[tg] for tg in t.target])
        ax.set_yticklabels([])
        ax.grid(axis="x", color="#DDE1EA", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["left"].set_linewidth(0.8)
    labels = [f"{r.target}{chr(0x2020) if r.target in focus else ''}  ({int(r.n_active)}/{int(r.n_inactive)})" for r in t.itertuples(index=False)]
    axs[0].set_yticklabels(labels)
    axs[0].set_xlim(0.0, 1.03)
    axs[2].set_xlim(0.0, 1.03)
    xr = max(abs(t.d_auprc_final_vs_base_lo.min()), abs(t.d_auprc_final_vs_base_hi.max())) * 1.08
    axs[1].set_xlim(-xr, xr)
    axs[3].set_xlim(0, (disc.positives + disc.negatives).max() * 1.5)
    axs[0].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axs[2].set_xticks([0.0, 0.5, 1.0])
    axs[1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, symmetric=True))
    axs[3].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    axs[0].set_xlabel("AUPRC")
    axs[1].set_xlabel("Δ AUPRC to stronger baseline")
    axs[2].set_xlabel("AUROC")
    axs[3].set_xlabel("Discovery rows")
    for ax, s, ttl in zip(axs, "abcd", ("AUPRC; bar = prevalence", "SCR-DTI minus baseline", "AUROC; shaded < 0.5", "training pool")):
        ax.set_title(ttl, fontsize=7.4, loc="left", pad=3)
        ax.text(-0.02 if s != "a" else -0.42, 1.085, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C["final"], markersize=4.2, label="SCR-DTI"),
               Line2D([0], [0], marker="s", color="none", markerfacecolor=C["gramdti"], markersize=4.0, label="GRAM-DTI"),
               Line2D([0], [0], marker="^", color="none", markerfacecolor=C["evidti"], markersize=4.4, label="EviDTI"),
               Line2D([0], [0], color="#222222", lw=1.9, label="prevalence (random ranking)"),
               Rectangle((0, 0), 1, 1, facecolor=POS, edgecolor="none", label="training-pool positives"),
               Rectangle((0, 0), 1, 1, facecolor=NEG, edgecolor="none", label="training-pool negatives")]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=6.0, handletextpad=0.35, columnspacing=1.0)
    fig.text(0.02, 0.962, "Target (positives/negatives in the confirmation set); shaded rows and " + chr(0x2020) + " mark the targets displayed in Figure 6, selected on the confirmation labels", fontsize=5.9, va="center")
    export(fig, base)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--run-dir", default=None, help="archived run_r5 directory (discovery label counts)")
    ap.add_argument("--targets", default=None, help="comma-separated main-text targets; default: tables/focus_selection_v2.json if present, else tables/focus_selection.json")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    root = Path(a.root) if a.root else here.parent / "outputs/reports/scrdti_revision_20261114/figure6_current"
    run_dir = Path(a.run_dir) if a.run_dir else here.parent / "outputs/scrdti_common_target_exploratory_docking_v1/run_r5"
    tab = pd.read_csv(root / "tables/panel_target_metrics.csv")
    run = pd.read_csv(root / "tables/panel_run_level.csv")
    v2 = root / "tables/focus_selection_v2.json"
    if a.targets:
        focus, source = a.targets.split(","), "command line"
    elif v2.exists():
        focus, source = json.loads(v2.read_text())["main_text_targets"], "tables/focus_selection_v2.json"
    else:
        focus, source = json.loads((root / "tables/focus_selection.json").read_text())["main_text_targets"], "tables/focus_selection.json"
    print("main-text targets", focus, "from", source)
    parts = [pd.read_parquet(run_dir / f"model_inputs/{n}_manifest.parquet", columns=["target", "label"]) for n in ("discovery_train", "discovery_screen")]
    disc = pd.concat(parts).groupby("target").label.agg(positives="sum", negatives=lambda s: int((s == 0).sum()))
    (root / "source_data").mkdir(exist_ok=True)
    tab.to_csv(root / "source_data/figure_support_panel.csv", index=False)
    disc.to_csv(root / "source_data/discovery_counts.csv")
    tab[tab.target.isin(focus)].set_index("target").loc[focus].reset_index().to_csv(root / "source_data/figure6_main_targets.csv", index=False)
    run[run.target.isin(focus)].to_csv(root / "source_data/figure6_main_run_level.csv", index=False)
    main_figure(tab, run, focus, root / "figures/figure6_current_main")
    support_figure(tab, run, focus, disc, root / "figures/figureS_current_full_panel")
    print("rendered", focus)


if __name__ == "__main__":
    main()
