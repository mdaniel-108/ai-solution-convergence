"""figures of the supplementary material, from the aggregate outputs only (no code, no user names).

Fig. S1  Per-problem similarity before and after the cut (challenge, course), measure #1.
Fig. S2  Median per-problem change by measure and adjustment (challenge, course), primary set.
Fig. S3  Planned yearly analysis: each after-side year against the before side.
Fig. S4  Subgroups of the challenge and course studies, and the pipeline test on pre-AI data.
Fig. S5  Solver population before and after the cut: language shares and prior problems solved.

  python -I code/supplement_figures.py
Writes PDF (and PNG previews) to research/manuscript/tosem/supplement/figures/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figures as F  # noqa: E402  (style, palette, widths)
from supplement_tables import ADJ, NAMES, load, rows  # noqa: E402

plt = F.plt
OUT = F.ROOT / "research" / "manuscript" / "tosem" / "supplement" / "figures"
VAL, OTHER, ACCENT = F.VAL, F.OTHER, F.ACCENT
STUDIES = (("challenge", "Challenge problems"), ("course", "Course problems"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def s1_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(F.W2, 3.0), sharex=True, sharey=True)
    for ax, (study, title) in zip(axes, STUDIES):
        R = rows(f"aoj_same_problem/{study}/per_problem_primary.csv")
        b = np.array([float(r["sim_before"]) for r in R])
        a = np.array([float(r["sim_after"]) for r in R])
        ax.plot([0.45, 1.0], [0.45, 1.0], color="black", lw=0.6)
        ax.scatter(b, a, s=6, color=VAL, alpha=0.55, edgecolor="none")
        r = np.corrcoef(b, a)[0, 1]
        ax.set_title(f"{title} ({len(R)})")
        ax.text(0.04, 0.95, f"Pearson r = {r:.2f}", transform=ax.transAxes, fontsize=7, va="top")
        ax.set_xlabel("Similarity before the cut")
    axes[0].set_ylabel("Similarity after the cut")
    axes[0].set_xlim(0.45, 1.0)
    axes[0].set_ylim(0.45, 1.0)
    for ax in axes:
        ax.set_aspect("equal")
    save(fig, "figS1_before_after")


def s2_heatmap():
    fig, axes = plt.subplots(1, 2, figsize=(F.W2, 3.6))
    lim = 0.04
    for ax, (study, title) in zip(axes, STUDIES):
        R = rows(f"aoj_same_problem/{study}/specification_curve.csv")
        get = {(int(r["measure"]), r["adjustment"]): r for r in R if r["set"] == "all" and r["threshold"] == ">=21"}
        M = np.full((15, len(ADJ)), np.nan)
        sig = np.zeros_like(M, dtype=bool)
        for i in range(15):
            for j, (k, _) in enumerate(ADJ):
                r = get.get((i + 1, k))
                if r and r["median_delta"] != "":
                    M[i, j] = float(r["median_delta"])
                    sig[i, j] = float(r["p"]) < 0.05
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(15):
            for j in range(len(ADJ)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.3f}".replace("-", "\u2212") + ("*" if sig[i, j] else ""),
                            ha="center", va="center", fontsize=5.2, color="black")
        ax.set_xticks(range(len(ADJ)), [a for _, a in ADJ], rotation=30, ha="right")
        ax.set_yticks(range(15), [f"#{i + 1} {NAMES[i + 1]}" for i in range(15)] if study == "challenge" else [f"#{i + 1}" for i in range(15)])
        ax.axhline(3.5, color="black", lw=0.8)
        ax.grid(False)
        ax.set_title(title)
    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02)
    cb.set_label("Median per-problem change")
    save(fig, "figS2_spec_heatmap")


def forest(ax, items, title):
    for y, (lab, r, col) in enumerate(items):
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.1)
        ax.scatter(r["median_delta"], y, color=col, s=16, zorder=3)
        ax.text(1.02, y, str(r["problems"]), transform=ax.get_yaxis_transform(), fontsize=6, va="center", color="#555555")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(items)), [i[0] for i in items])
    ax.invert_yaxis()
    ax.set_title(title)


def s3_years():
    fig, axes = plt.subplots(1, 2, figsize=(F.W2, 2.3), sharex=True, gridspec_kw=dict(wspace=0.45))
    for ax, (study, title) in zip(axes, STUDIES):
        y = load(f"aoj_same_problem/{study}/summary.json")["year_since_cut"]
        items = [("Dec. 2022" if k == "2022" else k, r, VAL) for k, r in sorted(y["per_year"].items())]
        forest(ax, items, f"{title} (Spearman \u03c1 = {y['spearman_rho']:+.2f})".replace("-", "\u2212"))
        ax.set_xlabel("Median change against the before side")
    save(fig, "figS3_years")


def s4_subgroups():
    ch = load("aoj_same_problem/challenge/summary.json")
    co = load("aoj_same_problem/course/summary.json")
    te = load("aoj_same_problem_test/summary.json")
    h = ch["heterogeneity"]
    items = [("Challenge: all", ch["primary"], VAL),
             ("PCK", h["kind=PCK"], VAL), ("JOI", h["kind=JOI"], VAL), ("ICPC", h["kind=ICPC"], VAL),
             ("Easiest third", h["difficulty=easy"], VAL), ("Middle third", h["difficulty=medium"], VAL),
             ("Hardest third", h["difficulty=hard"], VAL),
             ("Course: all", co["primary"], OTHER),
             ("Easiest third ", co["heterogeneity"]["difficulty=easy"], OTHER),
             ("Middle third ", co["heterogeneity"]["difficulty=medium"], OTHER),
             ("Hardest third ", co["heterogeneity"]["difficulty=hard"], OTHER)]
    pt = [("Primary", te["primary"], ACCENT), ("Experience reweighted", te["population_shift"]["experience_reweighted"], ACCENT),
          ("Returning solvers", te["population_shift"]["returning_solvers"], ACCENT), ("Length-adjusted", te["length"], ACCENT),
          ("Duplicates removed", te["duplicates_removed"], ACCENT), ("Vendi score", te["vendi"], ACCENT)]
    fig, axes = plt.subplots(1, 2, figsize=(F.W2, 3.0), gridspec_kw=dict(wspace=0.75))
    forest(axes[0], items, "Subgroups (AOJ, after minus before)")
    forest(axes[1], pt, "Pipeline test (pre-AI, late minus early)")
    for ax in axes:
        ax.set_xlabel("Median per-problem change")
    save(fig, "figS4_subgroups")


def s5_population():
    P = load("aoj_public_all/population.json")["results"]
    langs = ("C/C++", "Java", "Python", "other")
    cols = (VAL, "#7fa7d4", ACCENT, OTHER)
    fig, axes = plt.subplots(1, 2, figsize=(F.W2, 2.2), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.08))
    labels = ["Challenge\nbefore", "Challenge\nafter", "Course\nbefore", "Course\nafter"]
    data = [P[c][s] for c in ("challenge", "course") for s in ("before", "after")]
    left = np.zeros(4)
    for lang, col in zip(langs, cols):
        w = np.array([d["language_share"][lang] for d in data])
        axes[0].barh(range(4), w, left=left, color=col, label=lang.replace("other", "Other"), height=0.6)
        left += w
    axes[0].set_yticks(range(4), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Share of first accepted solutions")
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    for i, d in enumerate(data):
        q = d["prior_problems_solved"]
        axes[1].plot([q["q1"], q["q3"]], [i, i], color=VAL, lw=1.2)
        axes[1].scatter(q["median"], i, color=VAL, s=16, zorder=3)
    axes[1].set_xscale("log")
    axes[1].set_yticks(range(4), [])
    axes[1].set_ylim(axes[0].get_ylim())
    axes[1].set_xlabel("Prior problems solved (median, IQR)")
    save(fig, "figS5_population")


def main():
    s1_scatter()
    s2_heatmap()
    s3_years()
    s4_subgroups()
    s5_population()
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
