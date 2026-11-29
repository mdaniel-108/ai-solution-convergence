"""figures for the TOSEM draft, from aggregate outputs only (no participant or AOJ code).

Fig. 1  Validation AUC vs field gap (PCK 2026 minus pre-AI CodeNet) for the 15 measures.
Fig. 2  Specification curve of the AOJ challenge study (validated and unvalidated measures).
Fig. 3  Per-problem change in similarity: CodeNet placebo cuts (same challenge problems) and AOJ
        before/after (challenge, course), with the field gap for scale.
Fig. 4  Mechanism: AI answers in hand vs the same participants' accepted submissions, per problem.

  python -I code/figures.py
Writes PDF (and PNG previews) to figures/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results"
FIG = ROOT / "figures"

# palette: validated measures in one strong hue, others muted grey; colour-blind safe
VAL, OTHER, ACCENT, GRID = "#1f5fa8", "#9a9a9a", "#c4572a", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})
W1, W2 = 3.4, 7.0  # one column / full width (inches), ACM format


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def fig1():
    g = json.loads((O / "field_validated/summary.json").read_text(encoding="utf-8"))["c1_grid"]
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for r in g:
        c = VAL if r["validated"] else OTHER
        ax.scatter(r["auc"], r["length_adjusted_pck_effect"], s=22, color=c, zorder=3, edgecolor="white", linewidth=0.5)
        ax.annotate(f"#{r['measure']}", (r["auc"], r["length_adjusted_pck_effect"]), xytext=(3, 2),
                    textcoords="offset points", fontsize=6, color=c)
    ax.axvline(0.7, color=ACCENT, lw=0.8, ls="--")
    ax.text(0.71, 0.02, "AUC = 0.7", color=ACCENT, fontsize=6.5, va="bottom")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Validation AUC (solution over author)")
    ax.set_ylabel("Length-adjusted field gap\n(PCK 2026 minus pre-AI CodeNet)")
    ax.set_xlim(0.48, 1.0)
    ax.set_ylim(-0.02, 0.35)
    ax.scatter([], [], color=VAL, s=18, label="validated (AUC ≥ 0.7)")
    ax.scatter([], [], color=OTHER, s=18, label="not validated")
    ax.legend(loc="upper right", frameon=False)
    save(fig, "fig1_validation_vs_gap")


def fig2():
    r = [x for x in rows(O / "aoj_same_problem/challenge/specification_curve.csv") if x["median_delta"]]
    r.sort(key=lambda x: float(x["median_delta"]))
    fig, ax = plt.subplots(figsize=(W2, 2.2))
    for i, x in enumerate(r):
        c = VAL if x["validated"] == "True" else OTHER
        ax.vlines(i, float(x["ci_low"]), float(x["ci_high"]), color=c, lw=0.6, alpha=0.6)
        ax.scatter(i, float(x["median_delta"]), s=5, color=c, zorder=3)
    prim = [i for i, x in enumerate(r) if x["measure"] == "1" and x["set"] == "all" and x["threshold"] == ">=21"
            and x["adjustment"] == "none"]
    for i in prim:
        ax.scatter(i, float(r[i]["median_delta"]), s=40, facecolor="none", edgecolor=ACCENT, lw=1.2, zorder=4)
        ax.annotate("primary", (i, float(r[i]["median_delta"])), xytext=(0, 14), textcoords="offset points",
                    ha="center", color=ACCENT, fontsize=7, arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6))
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlim(-2, len(r) + 1)
    ax.set_xticks([])
    ax.set_xlabel(f"Specifications, ordered by effect ({len(r)} runs: 15 measures × sets × thresholds × adjustments)")
    ax.set_ylabel("Median Δ similarity\n(after minus before)")
    ax.scatter([], [], color=VAL, s=10, label="validated measures")
    ax.scatter([], [], color=OTHER, s=10, label="not validated")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    save(fig, "fig2_specification_curve")


def fig3():
    plc = rows(O / "codenet_checks/placebo_per_problem_1.csv")
    groups, labels = [], []
    for cut in ("2014", "2016", "2018"):
        groups.append([float(x["late"]) - float(x["early"]) for x in plc if x["cut"] == cut])
        labels.append(f"Pre-AI\nfake cut {cut}")
    for s, lab in (("challenge", "AOJ challenge\nreal cut 2022"), ("course", "AOJ course\nreal cut 2022")):
        groups.append([float(x["delta"]) for x in rows(O / f"aoj_same_problem/{s}/per_problem_primary.csv")])
        labels.append(lab)
    field = json.loads((O / "field_validated/summary.json").read_text(encoding="utf-8"))["c1_grid"][0]["diff"]
    fig, ax = plt.subplots(figsize=(W2, 2.4))
    cols = [OTHER] * 3 + [VAL, VAL]
    bp = ax.boxplot(groups, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="black", lw=1))
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c)
        b.set_alpha(0.35)
        b.set_edgecolor(c)
    for i, gr in enumerate(groups, 1):
        ax.text(i, ax.get_ylim()[0] if False else -0.115, f"n = {len(gr)}", ha="center", fontsize=6.5, color="#555555")
    ax.axhline(0, color="black", lw=0.6)
    ax.axhline(field, color=ACCENT, lw=1, ls="--")
    ax.text(5.45, field - 0.008, f"field gap,\nPCK 2026 vs pre-AI\n(+{field:.3f})", color=ACCENT,
            fontsize=6.5, va="top", ha="left")
    ax.set_xticks(range(1, 6), labels)
    ax.set_xlim(0.5, 6.6)
    ax.set_ylim(-0.125, 0.125)
    ax.set_ylabel("Per-problem Δ similarity\n(later minus earlier window)")
    save(fig, "fig3_same_problem_timeline")


def fig4():
    r = rows(O / "field_validated/mechanism_per_problem.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for i, x in enumerate(r):
        a, s = float(x["sim_answers"]), float(x["sim_submissions_same_people"])
        ax.plot([i, i], [a, s], color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
        ax.scatter(i, a, s=18, color=OTHER, zorder=3)
        ax.scatter(i, s, s=18, color=VAL, zorder=3)
    ax.set_xticks(range(len(r)), [x["problem"] for x in r], rotation=90)
    ax.set_ylabel("Mean pairwise similarity (measure #1)")
    ax.scatter([], [], color=VAL, s=14, label="accepted submissions")
    ax.scatter([], [], color=OTHER, s=14, label="AI answers in hand (same participants)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False)
    save(fig, "fig4_mechanism")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("figures written to", FIG)
