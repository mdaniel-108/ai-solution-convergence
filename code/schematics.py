"""schematic figures for the TOSEM draft (method diagrams; no data are read).

fig_author_effect  Why the measure is validated against the author: three invented toy programs (one author's
                   solutions to two problems, another author's solution to one of them), the template code that
                   stripping removes, and the positive and negative pair of the author-controlled validation.
fig_timeline       The data sources on a calendar axis: pre-AI CodeNet (training, validation, field baseline,
                   fake cuts), the AOJ before and after windows around the ChatGPT release, and the PCK 2026 session.
fig_session        The PCK 2026 process of one participant on one problem and the five paired contrasts of RQ4.

The code in fig_author_effect is invented for illustration; it is not taken from any participant or dataset.
All dates and values shown are those reported in the manuscript (results/).

  python -I code/schematics.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

import figures as F  # noqa: E402  (save, widths)

# own visual language for the diagrams: sans-serif, square corners, teal / plum / sand
TEAL, PLUM, SAND, SLATE, MUTE = "#1b7f79", "#8e4585", "#f3efe6", "#333333", "#8a8a8a"
SANS = {"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "axes.grid": False}


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def link(ax, p, q, color, ls="-", rad=0.0, lw=1.1, style="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------------------------------------------
def code_card(ax, x, y, w, head, lines):
    """lines: list of (text, kind) with kind 'tpl' (kept template), 'cut' (removed by stripping), 'sol'."""
    lh = 2.55
    h = 3.6 + lh * len(lines) + 0.8
    ax.add_patch(Rectangle((x, y - h), w, h, fc="white", ec=SLATE, lw=0.7))
    ax.add_patch(Rectangle((x, y - 3.6), w, 3.6, fc=SAND, ec=SLATE, lw=0.7))
    ax.text(x + 1.0, y - 1.8, head, va="center", fontsize=6.6, fontweight="bold", color=SLATE)
    for i, (t, k) in enumerate(lines):
        yy = y - 3.6 - 1.6 - i * lh
        col = {"tpl": MUTE, "cut": MUTE, "sol": SLATE}[k]
        txt = ax.text(x + 1.0, yy, t, va="center", fontsize=5.2, family="DejaVu Sans Mono", color=col)
        if k == "cut":
            txt.set_alpha(0.8)
            ax.plot([x + 0.9, x + 1.0 + 0.83 * 5.2 / 5.04 * len(t)], [yy, yy], color=PLUM, lw=0.7)
    return h


def fig_author_effect():
    with plt.rc_context(SANS):
        fig, ax = canvas(F.W2, 2.25, 100, 36)
        tpl = [("#define rep(i,n) for(int i=0;i<n;i++)", "tpl"), ("using ll = long long;", "tpl"),
               ("ll modpow(ll b, ll e) { ... }", "cut"), ("struct UF { ... };", "cut")]
        cards = [(1, "Author A, problem P2", tpl + [("int main() {  // BFS on a grid", "sol"),
                                                      ("  queue<pair<int,int>> q; ...", "sol")]),
                 (34.5, "Author A, problem P1", tpl + [("int main() {  // prefix sums", "sol"),
                                                         ("  rep(i,n) s[i+1] = s[i] + a[i]; ...", "sol")]),
                 (68, "Author B, problem P1", [("int main() {", "sol"), ("  long long n; cin >> n;", "sol"),
                                               ("  vector<long long> s(n + 1);", "sol"),
                                               ("  for (int i = 0; i < n; ++i)", "sol"),
                                               ("    s[i + 1] = s[i] + a[i]; ...", "sol")])]
        top = 32
        for x, head, lines in cards:
            code_card(ax, x, top, 31, head, lines)
        # negative pair (same author, other problem) above, positive pair (other author, same problem) above
        link(ax, (16.5, top + 0.4), (48.5, top + 0.4), PLUM, ls=(0, (3, 2)), rad=-0.12)
        ax.text(1, 35.2, "negative pair: same author, other problem", ha="left", fontsize=6.3, color=PLUM)
        link(ax, (51.5, top + 0.4), (83.5, top + 0.4), TEAL, rad=-0.12)
        ax.text(99, 35.2, "positive pair: other author, same problem", ha="right", fontsize=6.3, color=TEAL)
        # legend line
        y0 = 6.5
        ax.plot([1, 4.5], [y0, y0], color=PLUM, lw=0.7)
        ax.text(5.3, y0, "removed by stripping (not reachable from main)", va="center", fontsize=6.0, color=SLATE)
        ax.text(1, y0 - 3.2, "grey: the author's shared template", va="center", fontsize=6.0, color=MUTE)
        ax.text(99, y0, "a valid measure rates the positive pair", va="center", ha="right", fontsize=6.0,
                color=SLATE, style="italic")
        ax.text(99, y0 - 3.2, "above the negative pair", va="center", ha="right", fontsize=6.0,
                color=SLATE, style="italic")
        F.save(fig, "fig_author_effect")


# ---------------------------------------------------------------------------------------------------------------
def yr(d):
    return d.year + (d.timetuple().tm_yday - 1) / 365.25


def fig_timeline():
    with plt.rc_context(SANS):
        fig, ax = plt.subplots(figsize=(F.W2, 2.25))
        x0, x1 = 2010.6, 2027.2
        ax.set_xlim(x0, x1)
        ax.set_ylim(-0.4, 5.4)
        for s in ("left", "right", "top"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(SLATE)
        ax.set_yticks([])
        ax.set_xticks(range(2011, 2027))
        ax.set_xticklabels([str(y) if y % 2 == 0 else "" for y in range(2011, 2027)], fontsize=6.5)
        ax.tick_params(axis="x", length=3, color=SLATE)

        def band(y, a, b, label, fc, ec, hatch=None, ls="-"):
            ax.add_patch(Rectangle((a, y - 0.32), b - a, 0.64, fc=fc, ec=ec, lw=0.8, hatch=hatch, ls=ls))
            if label:
                ax.text(a - 0.12, y, label, ha="right", va="center", fontsize=6.3, color=SLATE)

        cn_end = yr(date(2020, 8, 20))
        cut = yr(date(2022, 11, 30))
        b0 = yr(date(2019, 11, 30))
        e36 = yr(date(2025, 11, 30))
        now = yr(date(2026, 11, 30))
        pck = yr(date(2026, 11, 7))
        # row 4: CodeNet with fake cuts
        band(4.4, 2011.0, cn_end, "", SAND, SLATE)
        ax.text(2011.0, 4.95, "Project CodeNet AOJ, pre-AI: training and validation (RQ1), field baseline (RQ2)",
                va="bottom", fontsize=6.1, color=SLATE)
        for c in (2014, 2016, 2018):
            ax.plot([c, c], [4.08, 4.72], color=PLUM, lw=1.2)
        ax.text(2016, 3.55, "fake cuts 2014, 2016, 2018 (3-year windows)", ha="center", va="top", fontsize=6.0,
                color=PLUM)
        ax.text(cn_end + 0.1, 4.4, "to 20 Aug 2020", va="center", fontsize=5.8, color=MUTE)
        # row 2: AOJ public code before/after
        band(2.2, b0, cut, "", "white", TEAL)
        band(2.2, cut, e36, "", TEAL, TEAL)
        band(2.2, e36, now, "", TEAL, TEAL)
        ax.add_patch(Rectangle((e36, 2.2 - 0.32), now - e36, 0.64, fc="white", ec=TEAL, lw=0.8, hatch="////",
                               alpha=0.9))
        ax.text(b0 - 0.12, 2.2, "AOJ public code", ha="right", va="center", fontsize=6.3, color=SLATE)
        ax.text((b0 + cut) / 2, 2.2, "before", ha="center", va="center", fontsize=6.0, color=TEAL)
        ax.text((cut + e36) / 2, 2.2, "after (36 months)", ha="center", va="center", fontsize=6.0, color="white")
        ax.text(b0, 1.65, "348 challenge and 241 course problems, C/C++; before: 3 years;\n"
                "after: to Nov 2026 (hatched: beyond the 36-month window)", ha="left", va="top",
                fontsize=5.8, color=MUTE, linespacing=1.3)
        # ChatGPT cut
        ax.plot([cut, cut], [0.75, 5.1], color=SLATE, lw=0.9)
        ax.text(cut + 0.08, 5.15, "ChatGPT release, 30 Nov 2022", ha="left", va="bottom", fontsize=6.2, color=SLATE)
        # PCK 2026 session
        ax.plot([pck], [0.25], marker="D", ms=5.5, color=PLUM, mec=SLATE, mew=0.5)
        ax.text(pck - 0.2, 0.25, "PCK 2026 session, 7 Nov 2026: logged AI use (RQ2, RQ4)", ha="right",
                va="center", fontsize=6.2, color=SLATE)
        # comparisons
        ax.text(cut + 0.08, 2.62, "RQ3: same problems, after vs. before", ha="left", va="bottom", fontsize=6.0,
                color=SLATE)
        F.save(fig, "fig_timeline")


# ---------------------------------------------------------------------------------------------------------------
def fig_session():
    with plt.rc_context(SANS):
        fig, ax = canvas(F.W2, 2.5, 100, 42)
        ya, ys = 29, 16
        ax.text(0, ya, "AI answers", va="center", fontsize=6.8, fontweight="bold", color=SLATE)
        ax.text(0, ys, "Submissions", va="center", fontsize=6.8, fontweight="bold", color=SLATE)
        for y in (ya, ys):
            ax.plot([14, 98], [y, y], color=SLATE, lw=0.6, zorder=0)
        for x, lab, ok in [(19, "first code answer", False), (35, "", False), (50, "", True),
                           (62, "answer in hand", True)]:
            ax.plot([x], [ya], marker="o", ms=8, mfc=TEAL if ok else "white", mec=TEAL, mew=1.1)
            if lab:
                ax.text(x, ya + 2.0, lab, ha="center", va="bottom", fontsize=6.1, color=SLATE)
        ax.text(27, ya + 1.3, "...", ha="center", fontsize=7, color=MUTE)
        for x, lab, ok in [(42, "first submission", False), (70, "last rejected", False),
                           (86, "first accepted", True)]:
            ax.plot([x], [ys], marker="s", ms=7.5, mfc=PLUM if ok else "white", mec=PLUM, mew=1.1)
            ax.text(x, ys - 2.2, lab, ha="center", va="top", fontsize=6.1, color=SLATE)
        ax.text(56, ys - 3.4, "...", ha="center", fontsize=7, color=MUTE)
        # legend
        ax.plot([2], [3.0], marker="o", ms=6, mfc="white", mec=TEAL, mew=1)
        ax.text(3.6, 3.0, "oracle-incorrect", va="center", fontsize=5.9, color=SLATE)
        ax.plot([24], [3.0], marker="o", ms=6, mfc=TEAL, mec=TEAL, mew=1)
        ax.text(25.6, 3.0, "oracle-correct", va="center", fontsize=5.9, color=SLATE)
        ax.plot([2], [0.4], marker="s", ms=5.5, mfc="white", mec=PLUM, mew=1)
        ax.text(3.6, 0.4, "rejected", va="center", fontsize=5.9, color=SLATE)
        ax.plot([24], [0.4], marker="s", ms=5.5, mfc=PLUM, mec=PLUM, mew=1)
        ax.text(25.6, 0.4, "accepted", va="center", fontsize=5.9, color=SLATE)
        # contrasts as curved arrows with labels
        k = dict(lw=0.8, style="-|>")
        link(ax, (19, ya + 6.0), (62, ya + 6.0), SLATE, rad=-0.12, **k)
        ax.text(40.5, 40.6, "C1  first code answer \u2192 answer in hand   +0.106", ha="center", va="center",
                fontsize=6.2, color=SLATE)
        link(ax, (35, ya - 1.6), (50, ya - 1.6), SLATE, rad=0.45, **k)
        ax.text(42.5, 23.2, "C2  incorrect \u2192 correct   +0.047", ha="center", va="center", fontsize=6.2,
                color=SLATE)
        link(ax, (63.6, ya - 0.8), (86.6, ys + 1.6), SLATE, rad=-0.38, **k)
        ax.text(89.5, 24.5, "C3  correct\nanswer \u2192\naccepted\n0.000", ha="left", va="center", fontsize=6.2,
                color=SLATE, linespacing=1.25)
        link(ax, (42, ys - 5.6), (86, ys - 5.6), SLATE, rad=0.16, **k)
        ax.text(64, 3.0, "C4  first submission \u2192 accepted   +0.070", ha="center", va="center", fontsize=6.2,
                color=SLATE)
        link(ax, (71.2, ys + 1.4), (84.8, ys + 1.4), SLATE, rad=-0.5, **k)
        ax.text(69.5, ys + 3.0, "C5  last rejected \u2192 accepted   +0.077", ha="right", va="center",
                fontsize=6.2, color=SLATE)
        F.save(fig, "fig_session")


# ---------------------------------------------------------------------------------------------------------------
LTEAL, LPLUM = "#e1f0ee", "#f3e6f0"


def sq(ax, x, y, w, h, fc, ec, lw=0.8):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw))


def block(ax, x, y, w, h, title, body, fc, ec, tcol=SLATE, tsize=6.6, bsize=5.7):
    sq(ax, x, y, w, h, fc, ec)
    ax.text(x + 0.9, y + h - 1.0, title, ha="left", va="top", fontsize=tsize, fontweight="bold", color=tcol)
    ax.text(x + 0.9, y + h - 3.9, body, ha="left", va="top", fontsize=bsize, color=SLATE, linespacing=1.32)


def fig_architecture():
    with plt.rc_context(SANS):
        fig, ax = canvas(F.W2, 4.6, 100, 70)
        cols = (5.5, 37.3, 69.1)
        cw = 30.9
        D0, D1 = 56.0, 70.0      # data lane
        M0, M1 = 33.0, 53.0      # measure lane
        A0, A1 = 13.5, 30.0      # analyses lane
        O0, O1 = 0.0, 11.0       # outputs lane
        for y0, y1, lab, col in [(D0, D1, "DATA", SLATE), (M0, M1, "MEASURE\n(RQ1)", TEAL),
                                 (A0, A1, "ANALYSES", PLUM), (O0, O1, "RESULTS", SLATE)]:
            sq(ax, 0, y0, 4.2, y1 - y0, col, col)
            ax.text(2.1, (y0 + y1) / 2, lab, rotation=90, ha="center", va="center", fontsize=6.0, color="white",
                    fontweight="bold", linespacing=1.1)
        data = [("CodeNet AOJ, pre-AI (to Aug 2020)",
                 "697,915 accepted C/C++ submissions\n"
                 "training: 27,908 solutions, 833 problems\n"
                 "validation: 300 users, 100 problems\n"
                 "field baseline: 37 problems, 777 solutions"),
                ("PCK 2026 session (7 Nov 2026)",
                 "13 problems, 21 participants\n"
                 "217 first accepted solutions\n"
                 "every AI request and answer logged\n"
                 "all submissions with verdicts"),
                ("AOJ public code (cut 30 Nov 2022)",
                 "first accepted C/C++ solution per user\n"
                 "before: 3 years; after: to Nov 2026\n"
                 "348 challenge, 241 course problems\n"
                 "user names replaced by salted hashes")]
        for x, (t, b) in zip(cols, data):
            block(ax, x, D0 + 0.5, cw, D1 - D0 - 0.5, t, b, SAND, SLATE, tsize=6.0, bsize=5.3)
        sq(ax, 5.5, M0, 94.5, M1 - M0, LTEAL, TEAL)
        steps = [("1  Normalize", "remove comments;\nanonymize names\n(whitelist from\nCodeNet training)"),
                 ("2  Strip templates", "tree-sitter tree;\nkeep code reachable\nfrom main; never\ncompiled or run"),
                 ("3  Embed", "UniXcoder fine-tuned\n(InfoNCE, same-\nauthor negatives);\n510-token windows"),
                 ("4  Set similarity", "cosine over same-\nlanguage pairs;\nmean over a set G:\n$S(G)$, Eq. (1)"),
                 ("5  Validate", "author-controlled\nAUC 0.961, second\npool 0.958; algorithm\nAUC 0.681 / 0.800")]
        w, gap = 17.0, 1.55
        for i, (t, b) in enumerate(steps):
            x = 6.6 + i * (w + gap)
            block(ax, x, M0 + 5.0, w, 13.2, t, b, "white", TEAL, tcol=TEAL, tsize=5.7, bsize=5.2)
            if i:
                link(ax, (x - gap, M0 + 11.6), (x, M0 + 11.6), TEAL, style="-|>", lw=0.9)
        ax.text(6.6, M0 + 2.4, "measure #1: fine-tuned embedding on the stripped view; 14 comparison measures "
                "(base UniXcoder, TF-IDF, syntax trees, Dolos)",
                fontsize=5.1, color=TEAL, va="center", style="italic")
        link(ax, (cols[0] + cw / 2, D0 + 0.5), (cols[0] + cw / 2, M1), SLATE, style="-|>", lw=0.9)
        ax.text(cols[0] + cw / 2 + 0.7, (D0 + M1) / 2 + 0.2, "train and validate", fontsize=5.2, color=SLATE,
                va="center")
        for x in cols[1:]:
            link(ax, (x + cw / 2, D0 + 0.5), (x + cw / 2, M1), SLATE, style="-|>", lw=0.9)
            ax.text(x + cw / 2 + 0.7, (D0 + M1) / 2 + 0.2, "embedded", fontsize=5.2, color=SLATE, va="center")
        an = [("RQ2  Field convergence",
               "PCK 2026 vs. CodeNet PCK-origin\n"
               "per-problem $S_p$; median gap,\n"
               "permutation test; length-adjusted\n"
               "model; 15 measures; languages"),
              ("RQ3  Before/after ChatGPT",
               "AOJ challenge, course (separate)\n"
               "per-problem change $\\Delta_p$; sign-flip\n"
               "test; reweighting; fake cuts;\n"
               "36-month window; spec. curve"),
              ("RQ4  Where similarity arises",
               "PCK 2026 logs and oracle scores\n"
               "answers in hand vs. submissions;\n"
               "five contrasts along the session;\n"
               "same vs. different provider")]
        for x, (t, b) in zip(cols, an):
            link(ax, (x + cw / 2, M0), (x + cw / 2, A1), TEAL, style="-|>", lw=0.9)
            block(ax, x, A0, cw, A1 - A0, t, b, LPLUM, PLUM, tcol=PLUM, tsize=6.0, bsize=5.3)
            link(ax, (x + cw / 2, A0), (x + cw / 2, O1), PLUM, style="-|>", lw=0.9)
        out = ["field gap +0.098 (p < 0.0001);\nlength-adjusted +0.112;\npositive on all 15 measures",
               "median change +0.001 (challenge)\nand +0.001 (course); upper\nlimit about 5% of the field gap",
               "submissions more alike than answers\n(0.854 vs. 0.808); 82.1% of 173\n"
               "token-identical; provider \u22120.007"]
        for x, b in zip(cols, out):
            sq(ax, x, O0 + 0.3, cw, O1 - O0 - 0.3, "white", SLATE, lw=0.7)
            ax.text(x + 0.9, O1 - 1.0, b, ha="left", va="top", fontsize=5.3, color=SLATE, linespacing=1.32)
        F.save(fig, "fig_architecture")

if __name__ == "__main__":
    fig_architecture()
    fig_author_effect()
    fig_timeline()
    fig_session()
    print("schematics written to", F.FIG)
