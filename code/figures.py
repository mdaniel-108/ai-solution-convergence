"""figures for the TOSEM draft, from aggregate outputs only (no participant or AOJ code).

Fig. 1  Validation AUC vs field gap (PCK 2026 minus pre-AI CodeNet) for the 15 measures.
Fig. 2  Specification curve of the AOJ challenge study (validated and unvalidated measures).
Fig. 3  (a) AOJ change by year against 2021 (challenge, course); (b) per-problem change in similarity:
        CodeNet placebo cuts (same challenge problems) and AOJ before/after, with the field gap for scale.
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
    rev = json.loads((O / "revision/summary.json").read_text(encoding="utf-8"))
    fig, (ay, ax) = plt.subplots(2, 1, figsize=(W2, 4.9), gridspec_kw=dict(height_ratios=[1, 1.05], hspace=0.55))
    # (a) change by year relative to 2021, median over problems with 95% problem-bootstrap intervals
    years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    for j, (s, col, mk, lab) in enumerate((("aoj_challenge", VAL, "o", "challenge"), ("aoj_course", OTHER, "s", "course"))):
        b = rev[s]["yearly"]["bins"]
        xs, ys, los, his, ns = [], [], [], [], []
        for i, y in enumerate(years):
            x = i + (j - 0.5) * 0.22
            if y == rev[s]["yearly"]["reference"]:
                xs.append(x); ys.append(0.0); los.append(0.0); his.append(0.0); ns.append(None)
                continue
            if b[y]["median"] is None:
                continue
            lo, hi = b[y]["ci95"] or (b[y]["median"], b[y]["median"])
            xs.append(x); ys.append(b[y]["median"]); los.append(lo); his.append(hi); ns.append(b[y]["problems"])
        ay.plot(xs, ys, color=col, lw=0.8, alpha=0.6)
        for x, yv, lo, hi, n in zip(xs, ys, los, his, ns):
            ay.plot([x, x], [lo, hi], color=col, lw=1)
            ay.scatter(x, yv, color=col, marker=mk, s=14, zorder=3, facecolor="white" if n is None else col)
            if n is not None:
                ay.text(x, (0.040 if j == 0 else 0.032), f"{n}", ha="center", fontsize=5.5, color=col)
        ay.scatter([], [], color=col, marker=mk, s=12, label=f"AOJ {lab}")
    ay.axhline(0, color="black", lw=0.6)
    ay.axvline(2.5, color=ACCENT, lw=1, ls="--")
    ay.text(2.55, -0.034, "ChatGPT\n30 Nov 2022", color=ACCENT, fontsize=6.5, va="bottom")
    ay.set_xticks(range(len(years)), ["2020", "2021\n(reference)", "2022\n(to 30 Nov)", "2023\n(from 1 Dec 2022)",
                                       "2024", "2025", "2026\n(to Nov)"], fontsize=6.5)
    ay.set_ylim(-0.036, 0.046)
    ay.set_ylabel("Median Δ similarity\nvs. 2021")
    ay.legend(loc="lower left", frameon=False, ncol=2, fontsize=6.5)
    ay.set_title("(a) Change by year (problems per point above)", fontsize=7.5, loc="left")
    ax.set_title("(b) Per-problem change at the cut", fontsize=7.5, loc="left")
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


def fig5():
    """Validation on four tasks: author-controlled (validation pool, second pool), algorithm (DivAlgo, AOJ sample)."""
    m = json.loads((O / "revision/measure.json").read_text(encoding="utf-8"))
    dv = json.loads((O / "algorithm_discrimination/divalgo.json").read_text(encoding="utf-8"))["measures"]
    cn = json.loads((O / "algorithm_discrimination/codenet.json").read_text(encoding="utf-8"))["measures"]
    tasks = ["Validation pool\n(author-controlled)", "Second test pool\n(author-controlled)",
             "DivAlgo\n(algorithm, 524 problems)", "AOJ sample\n(algorithm, 8 problems)"]
    vals = {}
    for name, key, alg in (("Fine-tuned (#1)", "tuned|anon_stripped", "#1 tuned|anon_stripped"),
                           ("Base (#5)", "base|anon_stripped", "#5 base|anon_stripped")):
        v = [(m["validation_pool"][key]["auc"], m["validation_pool"][key]["auc_ci95"]),
             (m["fresh_pool"][key]["auc"], m["fresh_pool"][key]["auc_ci95"])]
        for d in (dv, cn):
            s = d[alg]["strict"]
            v.append((s["mean_per_problem_auc"], s["mean_per_problem_auc_ci95"]))
        vals[name] = v
    fig, ax = plt.subplots(figsize=(W2, 2.3))
    for j, (name, col) in enumerate((("Fine-tuned (#1)", VAL), ("Base (#5)", OTHER))):
        for i, (a, (lo, hi)) in enumerate(vals[name]):
            x = i + (j - 0.5) * 0.28
            ax.bar(x, a, width=0.26, color=col, label=name if i == 0 else None)
            ax.plot([x, x], [lo, hi], color="black", lw=0.8)
    ax.axhline(0.5, color="black", lw=0.6, ls=":")
    ax.set_xticks(range(4), tasks)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUC")
    ax.legend(loc="upper right", frameon=False)
    save(fig, "fig5_validation_tasks")


def fig6():
    """Process contrasts (forest plot) and similarity by attempt number."""
    d = json.loads((O / "mechanism_paths/summary.json").read_text(encoding="utf-8"))
    rows_ = [("First AI code answer → answer in hand", "C_first_answer_vs_answer_in_hand"),
             ("Incorrect → correct AI answer", "D_incorrect_vs_correct_answers"),
             ("Correct AI answer → accepted submission", "D_correct_answers_vs_accepted"),
             ("First rejected → accepted submission", "A_first_rejected_vs_accepted"),
             ("Last rejected → accepted submission", "B_last_rejected_vs_accepted")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    for i, (lab, key) in enumerate(rows_):
        r = d[key]
        med = next(v for k, v in r.items() if k.startswith("median_") and "_minus_" in k)
        lo, hi = r["ci95"]
        y = len(rows_) - 1 - i
        a1.plot([lo, hi], [y, y], color=VAL, lw=1.2)
        a1.scatter(med, y, color=VAL, s=16, zorder=3)
    a1.axvline(0, color="black", lw=0.6, ls=":")
    a1.set_yticks(range(len(rows_)), [r[0] for r in rows_][::-1])
    a1.set_xlabel("Median per-problem difference in similarity (95% CI)")
    for label, curve, col, mk in (("all participants with ≥k attempts", d["A_attempt_curve"], OTHER, "o"),
                                  ("fixed cohort (≥5 attempts)", d["A_fixed_cohort_ge5"]["curve"], VAL, "s")):
        ks = sorted(curve, key=int)
        a2.plot([int(k) for k in ks], [curve[k]["median"] for k in ks], marker=mk, color=col, ms=3.5, lw=1, label=label)
    a2.set_xlabel("Submission attempt")
    a2.set_ylabel("Median similarity over problems")
    a2.set_xticks(range(1, 6))
    a2.set_ylim(0.70, 0.88)
    a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, "fig6_process")


def fig7():
    """Field gap under alternative comparisons (forest plot)."""
    rv = json.loads((O / "revision/summary.json").read_text(encoding="utf-8"))
    ms = json.loads((O / "revision/measure.json").read_text(encoding="utf-8"))["field_truncation_sensitivity"]
    f = rv["field"]
    rows = []
    for lab, k in (("All languages", "all_languages"), ("C/C++ only", "c_cpp_only"), ("C++ only", "cpp_only")):
        rows.append((lab, f[k]["gap"], f[k]["gap_ci95"], False))
        rows.append((lab + ", length-adjusted", f[k]["length_adjusted"], f[k]["length_adjusted_ci95"], True))
    mt = rv["pck_vs_matched_aoj"]
    rows.append(("Length-matched AOJ challenge (median)", mt["all_challenge"]["length_matched_10nn_median_gap"], None, False))
    rows.append(("Length-matched PCK-origin AOJ (median)", mt["pck_origin"]["length_matched_10nn_median_gap"], None, False))
    fw = ms["first_window_only"]
    rows.append(("First window only", fw["gap"], fw["gap_ci95"], False))
    rows.append(("First window only, length-adjusted", fw["length_adjusted"], fw["length_adjusted_ci95"], True))
    fig, ax = plt.subplots(figsize=(W2, 2.9))
    for i, (lab, v, ci, adj) in enumerate(rows):
        y = len(rows) - 1 - i
        col = VAL if adj else "#333333"
        if ci:
            ax.plot(ci, [y, y], color=col, lw=1.2)
        ax.scatter(v, y, color=col, marker="D" if adj else "o", s=16, zorder=3)
        ax.text(0.205, y, f"{v:+.3f}" + (f"  [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else ""), va="center", fontsize=6.5)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(-0.07, 0.30)
    ax.set_xlabel("Field gap in median similarity (PCK 2026 minus pre-AI CodeNet, measure #1)")
    ax.scatter([], [], color="#333333", s=12, label="unadjusted")
    ax.scatter([], [], color=VAL, marker="D", s=12, label="length-adjusted")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "fig7_field_robustness")


def fig8():
    """Correspondence of first accepted submissions with the answer in hand."""
    s = json.loads((O / "mechanism_paths/summary.json").read_text(encoding="utf-8"))["E_token_level"]
    u = s["units"]
    ident = s["token_identical"]
    ge95 = round(s["share_ratio_ge_095"] * u)
    ge80 = round(s["share_ratio_ge_080"] * u)
    total = 217
    fig, ax = plt.subplots(figsize=(W2, 1.6))
    bars = [("All first accepted\nsubmissions", [(u, f"answer in hand ({u})", VAL), (total - u, f"no answer in hand ({total - u})", "#cccccc")]),
            ("With answer in hand", [(ident, f"token-identical ({ident})", VAL), (ge95 - ident, f"ratio ≥ 0.95 ({ge95 - ident})", "#6f9bd1"),
                                     (ge80 - ge95, f"0.80–0.95 ({ge80 - ge95})", "#aec6e6"), (u - ge80, f"< 0.80 ({u - ge80})", "#dddddd")])]
    for y, (lab, segs) in zip((1, 0), bars):
        x = 0
        for n, name, col in segs:
            ax.barh(y, n, left=x, color=col, edgecolor="white", height=0.6)
            if n >= 60:
                ax.text(x + n / 2, y, name, ha="center", va="center", fontsize=6.3,
                        color="white" if col in (VAL, "#6f9bd1") else "black")
            x += n
        small = [name for n, name, _ in segs if n < 60]
        if small:
            ax.text(x + 2, y, "; ".join(small), va="center", fontsize=6.3)
    ax.set_yticks([1, 0], [b[0] for b in bars])
    ax.set_xlim(0, 330)
    ax.set_xlabel("Participant–problem units (token similarity ratio after comment removal)")
    save(fig, "fig8_token_correspondence")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    print("figures written to", FIG)
