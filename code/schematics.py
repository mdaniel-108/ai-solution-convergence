"""schematic figures for the TOSEM draft (method diagrams; no data are read).

fig_overview   Study design: data sources, measure development and validation (RQ1), analyses RQ2-RQ4.
fig_protocol   (a) Views of the code and the similarity pipeline; (b) author-controlled validation pairs;
               (c) within-problem algorithm pairs.
fig_session    The PCK 2026 process of one participant on one problem and the five paired contrasts of RQ4.

All counts shown are those reported in the manuscript (results/).

  python -I code/schematics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import figures as F  # noqa: E402  (style, palette, save)

VAL, ACCENT, OTHER = F.VAL, F.ACCENT, F.OTHER
LIGHT_V, LIGHT_A, LIGHT_G = "#e3ecf7", "#f8e6dd", "#f0f0f0"
INK = "#222222"


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", fc=LIGHT_G, ec=OTHER, tsize=7.2, bsize=6.3, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 1.4 - 3.4, body, ha="center", va="top", fontsize=bsize, color=INK,
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, color=INK, linespacing=1.3)


def arrow(ax, p, q, color=INK, lw=0.8, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def fig_overview():
    fig, ax = canvas(F.W2, 4.2, 100, 61)
    box(ax, 0, 41, 24, 19, "Project CodeNet AOJ",
        "pre-AI (to 20 Aug 2020)\ntraining: 27,908 C++ solutions,\n833 problems, 4,623 users\n"
        "validation: 300 users,\n100 problems (disjoint)", bsize=5.8)
    box(ax, 28, 41, 72, 19, "", fc=LIGHT_V, ec=VAL)
    ax.text(29.5, 58.6, "RQ1  Measure development and validation (Section 3)", fontsize=7.4, fontweight="bold",
            color=VAL, va="top")
    steps = ["Four views\nraw to\ntemplate-stripped", "15 measures\nembeddings, token\nand tree features",
             "Fine-tuning\nUniXcoder with\nInfoNCE loss", "Validation\nauthor-controlled\nand algorithm AUC"]
    for i, t in enumerate(steps):
        x = 29.5 + i * 17.6
        box(ax, x, 43, 15.4, 11.5, t, fc="white", ec=VAL, tsize=5.9)
        if i:
            arrow(ax, (x - 2.2, 48.75), (x, 48.75), color=VAL)
    arrow(ax, (24, 50.5), (28, 50.5))
    ax.text(64, 37.6, "measure #1 (fine-tuned, stripped) is the primary measure; all 15 measures are reported",
            ha="center", fontsize=6.3, color=VAL, style="italic")
    ax.plot([16, 84], [35.5, 35.5], color=VAL, lw=0.8)
    ax.plot([64, 64], [41, 39.4], color=VAL, lw=0.8)
    ax.plot([64, 64], [37.0, 35.5], color=VAL, lw=0.8)
    cols = [(0, "RQ2  Field convergence", "PCK 2026 vs. CodeNet",
             "PCK 2026: 13 problems, 217 first\naccepted solutions, 21 participants\n"
             "CodeNet: 37 PCK-origin problems,\n777 pre-AI solutions",
             "Problem-level similarity $S_p$;\nmedian gap, permutation test;\n"
             "length, language, and judge-\nproblem comparisons"),
            (34, "RQ3  Before/after ChatGPT", "AOJ public code",
             "cut 30 Nov 2022; C/C++ first\naccepted solutions; 348 challenge\nand 241 course problems\n(separate studies)",
             "Per-problem change $\\Delta_p$;\nplacebo cuts, population\nadjustments, 36-month window,\n"
             "specification curve"),
            (68, "RQ4  Where similarity arises", "PCK 2026 logs",
             "every AI request and answer\nand every submission; 173 of\n217 units with an AI code\nanswer in hand",
             "Answers in hand vs. submissions;\npaired contrasts along the\nsession; same vs. different\n"
             "provider and model alias")]
    for x, title, d1, d2, m in cols:
        arrow(ax, (x + 16, 35.5), (x + 16, 33.2), color=VAL)
        box(ax, x, 0, 32, 33.2, "", fc="white", ec=INK, lw=0.6)
        ax.text(x + 16, 31.8, title, ha="center", va="top", fontsize=7.3, fontweight="bold", color=INK)
        box(ax, x + 1.5, 13.6, 29, 15.2, d1, d2, fc=LIGHT_G, ec=OTHER, tsize=6.4, bsize=6.0)
        arrow(ax, (x + 16, 13.6), (x + 16, 12.2))
        box(ax, x + 1.5, 1.2, 29, 11.0, "", fc=LIGHT_A, ec=ACCENT)
        ax.text(x + 16, 11.0, m, ha="center", va="top", fontsize=6.0, color=INK, linespacing=1.35)
    F.save(fig, "fig_overview")


def fig_protocol():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(F.W2, 2.3), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    for ax in (a, b, c):
        ax.axis("off")
    for ax, t in ((a, "(a) Views and set similarity"), (b, "(b) Author-controlled validation"),
                  (c, "(c) Within-problem algorithms")):
        pos = ax.get_position()
        fig.text(pos.x0, 0.97, t, fontsize=7.5, va="top")
    a.set_xlim(0, 52)
    a.set_ylim(0, 46)
    views = ["Raw source", "Comments removed", "Anonymized", "Template-stripped"]
    for i, v in enumerate(views):
        y = 38 - i * 10
        box(a, 0.5, y, 23, 6, v, fc=LIGHT_V if i == 3 else LIGHT_G, ec=VAL if i == 3 else OTHER, tsize=5.9)
        if i < 3:
            arrow(a, (12, y), (12, y - 4))
    a.text(12, 4.5, "identifiers outside a whitelist\nreplaced; code not reachable\nfrom main removed",
           ha="center", va="center", fontsize=5.6, color="#555555", linespacing=1.25)
    steps = ["Fine-tuned\nembedding", "Cosine over\nsame-language pairs", "Set similarity $S(G)$\nmean over pairs"]
    for i, t in enumerate(steps):
        y = 8 + i * 13.5
        box(a, 27, y, 25, 8.5, t, fc="white", ec=VAL, tsize=5.8)
        if i < 2:
            arrow(a, (39.5, y + 8.5), (39.5, y + 13.5), color=VAL)
    arrow(a, (23.5, 11), (27, 12.25), color=VAL)
    for ax in (b, c):
        ax.set_xlim(-1.6, 3.6)
        ax.set_ylim(-1.9, 3.2)
        ax.set_aspect("equal")
    for u in range(3):
        b.text(-0.5, 2 - u, f"user {u + 1}", ha="right", va="center", fontsize=6.2)
        for p in range(3):
            b.add_patch(plt.Circle((p, 2 - u), 0.22, fc="white", ec=INK, lw=0.6))
    for p in range(3):
        b.text(p, 2.5, f"P{p + 1}", ha="center", fontsize=6.2)
    b.plot([1, 1], [2, 0], color=VAL, lw=2.2, solid_capstyle="round", zorder=0)
    b.plot([0, 2], [1, 1], color=ACCENT, lw=2.2, ls=(0, (2, 1.2)), zorder=0)
    b.text(-1.5, -0.85, "positive: same problem, other user", color=VAL, fontsize=6.1, va="center")
    b.text(-1.5, -1.45, "negative: same user, other problem", color=ACCENT, fontsize=6.1, va="center")
    c.add_patch(FancyBboxPatch((-0.9, -0.15), 4.3, 2.95, boxstyle="round,pad=0,rounding_size=0.3", fc=LIGHT_G,
                               ec=OTHER, lw=0.6))
    c.text(-0.75, 2.5, "solutions to one problem", fontsize=6.0, color="#555555", va="center")
    pts = {"A": [(-0.2, 1.4), (0.7, 1.75), (0.3, 0.45)], "B": [(2.3, 1.55), (2.9, 0.6), (1.9, 0.35)]}
    for lab, ps in pts.items():
        for x, y in ps:
            c.add_patch(plt.Circle((x, y), 0.22, fc="white", ec=INK, lw=0.6))
            c.text(x, y, lab, ha="center", va="center", fontsize=5.6)
    c.plot([-0.2, 0.3], [1.4, 0.45], color=VAL, lw=2.2, zorder=0)
    c.plot([0.3, 1.9], [0.45, 0.35], color=ACCENT, lw=2.2, ls=(0, (2, 1.2)), zorder=0)
    c.text(-1.5, -0.85, "positive: identical algorithm labels", color=VAL, fontsize=6.1, va="center")
    c.text(-1.5, -1.45, "negative: disjoint labels", color=ACCENT, fontsize=6.1, va="center")
    fig.subplots_adjust(wspace=0.1, top=0.88)
    F.save(fig, "fig_protocol")


def fig_session():
    fig, ax = canvas(F.W2, 2.7, 100, 44)
    ya, ys = 30, 17
    for name, y in (("AI answers", ya), ("Submissions", ys)):
        ax.text(0, y, name, ha="left", va="center", fontsize=7, fontweight="bold")
        ax.plot([13, 97], [y, y], color=GRID_C, lw=0.8, zorder=0)
    for x, lab, ok in [(18, "first code answer", False), (34, "", False), (50, "", True), (62, "answer in hand", True)]:
        ax.add_patch(FancyBboxPatch((x - 3.8, ya - 2.5), 7.6, 5, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=LIGHT_V if ok else "white", ec=VAL, lw=0.8))
        ax.text(x, ya, "correct" if ok else "incorrect", ha="center", va="center", fontsize=5.0)
        if lab:
            ax.text(x, ya + 3.3, lab, ha="center", va="bottom", fontsize=6.2)
    ax.text(26, ya, "...", ha="center", va="center", fontsize=8)
    for x, lab, ok in [(42, "first submission", False), (70, "last rejected", False), (86, "first accepted", True)]:
        ax.add_patch(FancyBboxPatch((x - 3.8, ys - 2.5), 7.6, 5, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=LIGHT_A if ok else "white", ec=ACCENT, lw=0.8))
        ax.text(x, ys, "accepted" if ok else "rejected", ha="center", va="center", fontsize=5.0)
        ax.text(x, ys - 3.3, lab, ha="center", va="top", fontsize=6.2)
    ax.text(56, ys, "...", ha="center", va="center", fontsize=8)
    k = dict(color=INK, lw=0.6)
    ax.plot([18, 18, 62, 62], [37.2, 39.5, 39.5, 37.2], **k)
    ax.text(40, 40.2, "C1  first code answer \u2192 answer in hand: +0.106", ha="center", va="bottom", fontsize=6.3)
    ax.plot([34, 34, 50, 50], [ya - 2.5, 25, 25, ya - 2.5], **k)
    ax.text(42, 24.3, "C2  incorrect \u2192 correct answers: +0.047", ha="center", va="top", fontsize=6.3)
    arrow(ax, (64.5, ya - 2.5), (84.5, ys + 2.6), lw=0.6)
    ax.text(76, 25.5, "C3  correct answer \u2192 accepted: 0.000", ha="left", va="bottom", fontsize=6.3)
    ax.plot([70, 70, 86, 86], [10.8, 9.6, 9.6, 10.8], **k)
    ax.text(87.5, 8.4, "C5  last rejected \u2192\naccepted: +0.077", ha="left", va="center", fontsize=6.3)
    ax.plot([42, 42, 86, 86], [10.8, 5.6, 5.6, 8.9], **k)
    ax.text(64, 4.9, "C4  first submission \u2192 accepted: +0.070", ha="center", va="top", fontsize=6.3)
    arrow(ax, (13, 0.5), (30, 0.5), color="#777777", lw=0.6)
    ax.text(31, 0.5, "time within the session", ha="left", va="center", fontsize=6.0, color="#555555")
    F.save(fig, "fig_session")


GRID_C = "#bbbbbb"

if __name__ == "__main__":
    fig_overview()
    fig_protocol()
    fig_session()
    print("schematics written to", F.FIG)
