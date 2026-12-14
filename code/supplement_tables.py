"""LaTeX tables of the supplementary material, read from the aggregate outputs only.

Every number in research/manuscript/tosem/supplement/tables/*.tex comes from a file under
results/ (no participant data, no code, no user names).

  python -I code/supplement_tables.py
"""
from __future__ import annotations

import csv
import json
import statistics
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "research" / "manuscript" / "tosem" / "supplement" / "tables"

NAMES = {
    1: "Fine-tuned, stripped", 2: "Fine-tuned, stripped, own-centered", 3: "Fine-tuned, anonymized",
    4: "Fine-tuned, anonymized, own-centered", 5: "Base, stripped", 6: "Base, stripped, own-centered",
    7: "Base, anonymized", 8: "Base, anonymized, own-centered", 9: "Token TF-IDF, anonymized",
    10: "Token TF-IDF, anonymized, own-centered", 11: "Syntax-tree TF-IDF", 12: "Subtree shapes",
    13: "Dolos", 14: "Token TF-IDF, stripped", 15: "Token TF-IDF, stripped, own-centered",
}
ADJ = [("none", "None"), ("experience_reweighted", "Experience"), ("returning_solvers", "Returning"),
       ("length", "Length"), ("duplicates_removed", "No duplicates")]


def load(rel):
    return json.loads((RES / rel).read_text(encoding="utf-8"))


def rows(rel):
    return list(csv.DictReader(open(RES / rel, encoding="utf-8")))


def d(x, k=3):
    """Signed difference; -0.000 shown for small negatives, as in the paper."""
    if x is None or x == "":
        return "--"
    x = float(x)
    s = f"{x:+.{k}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def v(x, k=3):
    return "--" if x is None or x == "" else f"{float(x):.{k}f}"


def p(x):
    if x is None or x == "":
        return "--"
    x = float(x)
    if x < 0.001:
        return "$<$0.001"
    if x >= 0.995:
        return "1.00"
    return f"{x:.3f}" if x < 0.1 else f"{x:.2f}"


def ci(c):
    return f"$[{d(c[0]).replace('$', '')}, {d(c[1]).replace('$', '')}]$"


def pct(x, k=1):
    q = Decimal(str(x)) * 100  # half-up from the stored value, as in the main text
    return f"{q.quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP)}\\%"


def n(x):
    return f"{int(x):,}"


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body, encoding="utf-8")


def res_row(label, r):
    return f"{label} & {r['problems']} & {d(r['median_delta'])} & {ci(r['ci95'])} & {p(r['p'])} & {pct(r['share_positive'])} \\\\"


# ------------------------------------------------------------------ S2 exclusions and samples
def t_exclusions():
    ch, co, te = (load(f"aoj_same_problem/{s}/summary.json") for s in ("challenge", "course")), None, None
    ch, co = list(ch)
    te = load("aoj_same_problem_test/summary.json")
    fc, fo = load("aoj_code_fetch/challenge.json"), load("aoj_code_fetch/course.json")
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Challenge} & \multicolumn{2}{c}{Course} & \multicolumn{2}{c}{Pipeline test (pre-AI)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"& Before & After & Before & After & Early & Late \\", r"\midrule"]
    L.append(f"Public C/C++ solvers available & {n(fc['counts']['before_available_users'])} & {n(fc['counts']['after_available_users'])} & "
             f"{n(fo['counts']['before_available_users'])} & {n(fo['counts']['after_available_users'])} & -- & -- \\\\")
    L.append(f"Drawn (up to 25 per side and problem) & {n(fc['counts']['before_fetched'])} & {n(fc['counts']['after_fetched'])} & "
             f"{n(fo['counts']['before_fetched'])} & {n(fo['counts']['after_fetched'])} & -- & -- \\\\")
    e = [s["exclusions"] for s in (ch, co, te)]
    L.append("Excluded: no \\texttt{main} found & " + " & ".join(f"{x['before_no_main']} & {x['after_no_main']}" for x in e) + r" \\")
    L.append("Excluded: fewer than 20 tokens & " + " & ".join(f"{x['before_too_short']} & {x['after_too_short']}" for x in e) + r" \\")
    L.append(r"\midrule")
    L.append(f"Problems in the set & \\multicolumn{{2}}{{c}}{{{fc['problems']}}} & \\multicolumn{{2}}{{c}}{{{fo['problems']}}} & "
             f"\\multicolumn{{2}}{{c}}{{{te['problems_analysed'] + te['exclusions']['problems_dropped_n_lt_15']}}} \\\\")
    L.append("Problems dropped ($n<15$ per side) & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{x['problems_dropped_n_lt_15']}}}" for x in e) + r" \\")
    L.append("Problems analyzed & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s['problems_analysed']}}}" for s in (ch, co, te)) + r" \\")
    L.append("Same-side pairs in the fixed-effects model & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n(s['mixed_model']['pairs'])}}}" for s in (ch, co, te)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("exclusions", "\n".join(L))
    x = ch["exclusions"]
    write("excl_share", f"{pct((x['before_no_main'] + x['before_too_short']) / fc['counts']['before_fetched'])} on the before side and "
          f"{pct((x['after_no_main'] + x['after_too_short']) / fc['counts']['after_fetched'])} on the after side")


# ------------------------------------------------------------------ S3 specification results
def spec_summary(study):
    R = rows(f"aoj_same_problem/{study}/specification_curve.csv")
    by = {}
    for r in R:
        by.setdefault(int(r["measure"]), []).append(r)
    L = [r"\begin{tabular}{@{}rlrcrrrrr@{}}", r"\toprule",
         r"\# & Measure & AUC & Valid. & Runs & Median of runs & Runs $>0$ & Primary set $\hat\Delta$ & $p$ \\", r"\midrule"]
    for m in sorted(by):
        rr = [r for r in by[m] if r["median_delta"] != ""]
        meds = [float(r["median_delta"]) for r in rr]
        prim = next(r for r in by[m] if r["set"] == "all" and r["threshold"] == ">=21" and r["adjustment"] == "none")
        L.append(f"{m} & {NAMES[m]} & {v(by[m][0]['auc'])} & {'yes' if by[m][0]['validated'] == 'True' else 'no'} & "
                 f"{len(rr)}/{len(by[m])} & {d(statistics.median(meds))} & {pct(sum(x > 0 for x in meds) / len(meds), 0)} & "
                 f"{d(prim['median_delta'])} & {p(prim['p'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(f"spec_summary_{study}", "\n".join(L))


def spec_matrix(study):
    R = rows(f"aoj_same_problem/{study}/specification_curve.csv")
    get = {(int(r["measure"]), r["adjustment"]): r for r in R if r["set"] == "all" and r["threshold"] == ">=21"}
    L = [r"\begin{tabular}{@{}rl" + "r" * len(ADJ) + r"@{}}", r"\toprule",
         r"\# & Measure & " + " & ".join(a for _, a in ADJ) + r" \\", r"\midrule"]
    for m in range(1, 16):
        cells = []
        for k, _ in ADJ:
            r = get.get((m, k))
            if not r or r["median_delta"] == "":
                cells.append("--")
            else:
                star = "\\textsuperscript{*}" if float(r["p"]) < 0.05 else ""
                cells.append(d(r["median_delta"]) + star)
        L.append(f"{m} & {NAMES[m]} & " + " & ".join(cells) + r" \\")
        if m == 4:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(f"spec_matrix_{study}", "\n".join(L))


def spec_sets():
    ch = load("aoj_same_problem/challenge/summary.json")["primary_sets"]
    co = load("aoj_same_problem/course/summary.json")["primary_sets"]
    lab = {"all": "All challenge problems", "PCK": "PCK-origin problems", "PCK+JOI": "PCK and JOI problems"}
    L = [r"\begin{tabular}{@{}llrrcrr@{}}", r"\toprule",
         r"Set & Threshold & Problems & $\hat\Delta$ & 95\% CI & $p$ & Positive \\", r"\midrule"]
    for key, r in ch.items():
        s, t = key.split("|")
        L.append(f"{lab[s]} & $\\geq${t[2:]} & " + " & ".join(res_row('', r).split(" & ")[1:]))
    L.append(r"\midrule")
    for key, r in co.items():
        s, t = key.split("|")
        L.append(f"All course problems & $\\geq${t[2:]} & " + " & ".join(res_row('', r).split(" & ")[1:]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("spec_sets", "\n".join(L))


# ------------------------------------------------------------------ S4 planned analyses in full
def t_years():
    L = [r"\begin{tabular}{@{}llrrcrr@{}}", r"\toprule",
         r"Study & After-side year & Problems & $\hat\Delta$ & 95\% CI & $p$ & Positive \\", r"\midrule"]
    for study, lab in (("challenge", "Challenge"), ("course", "Course")):
        y = load(f"aoj_same_problem/{study}/summary.json")["year_since_cut"]
        for i, (yr, r) in enumerate(sorted(y["per_year"].items())):
            yl = "2022 (Dec.)" if yr == "2022" else yr
            L.append(f"{lab if i == 0 else ''} & {yl} & " + " & ".join(res_row('', r).split(" & ")[1:]))
        L.append(f" & Spearman $\\rho$ over years & \\multicolumn{{5}}{{l}}{{{d(y['spearman_rho'])}}} \\\\")
        if study == "challenge":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("years", "\n".join(L))


def t_hetero():
    ch = load("aoj_same_problem/challenge/summary.json")["heterogeneity"]
    co = load("aoj_same_problem/course/summary.json")["heterogeneity"]
    lab = {"kind=PCK": "PCK", "kind=JOI": "JOI", "kind=ICPC": "ICPC", "kind=university/other contest": "University and other contests",
           "difficulty=easy": "Easiest third", "difficulty=medium": "Middle third", "difficulty=hard": "Hardest third"}
    L = [r"\begin{tabular}{@{}llrrcrr@{}}", r"\toprule",
         r"Study & Subgroup & Problems & $\hat\Delta$ & 95\% CI & $p$ & Positive \\", r"\midrule"]
    first = True
    for k in ("kind=PCK", "kind=JOI", "kind=ICPC", "kind=university/other contest"):
        L.append(f"{'Challenge, by contest' if first else ''} & {lab[k]} & " + " & ".join(res_row('', ch[k]).split(' & ')[1:]))
        first = False
    first = True
    for k in ("difficulty=easy", "difficulty=medium", "difficulty=hard"):
        L.append(f"{'Challenge, by success rate' if first else ''} & {lab[k]} & " + " & ".join(res_row('', ch[k]).split(' & ')[1:]))
        first = False
    L.append(r"\midrule")
    first = True
    for k in ("difficulty=easy", "difficulty=medium", "difficulty=hard"):
        L.append(f"{'Course, by success rate' if first else ''} & {lab[k]} & " + " & ".join(res_row('', co[k]).split(' & ')[1:]))
        first = False
    L += [r"\bottomrule", r"\end{tabular}"]
    write("hetero", "\n".join(L))


def t_model():
    S = {s: load(f"aoj_same_problem/{s}/summary.json") for s in ("challenge", "course")}
    T = load("aoj_same_problem_test/summary.json")
    L = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"& Challenge & Course & Pipeline test (pre-AI) \\", r"\midrule"]
    mm = [S["challenge"]["mixed_model"], S["course"]["mixed_model"], T["mixed_model"]]
    L.append("Problems & " + " & ".join(str(m["problems"]) for m in mm) + r" \\")
    L.append("Pairs & " + " & ".join(n(m["pairs"]) for m in mm) + r" \\")
    L.append("$\\beta$ (after) & " + " & ".join(d(m["coef_after"], 4) for m in mm) + r" \\")
    L.append("\\quad CR1 standard error & " + " & ".join(v(m["se_after"], 4) for m in mm) + r" \\")
    L.append("\\quad $p$ (reported for completeness) & " + " & ".join(p(m["p_after"]) for m in mm) + r" \\")
    L.append("$\\gamma_1$ (log length) & " + " & ".join(d(m["coef_loglen"], 4) for m in mm) + r" \\")
    L.append("$\\gamma_2$ (log experience) & " + " & ".join(d(m["coef_logexp"], 4) for m in mm) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{Holm-adjusted $p$, population-shift family} \\")
    for k, lab in (("experience_reweighted", "Experience reweighted"), ("returning_solvers", "Returning solvers")):
        L.append(f"\\quad {lab} & " + " & ".join(p(x["holm"]["population"][f"1|all|>=21|{k}"]) for x in (S["challenge"], S["course"], T)) + r" \\")
    L.append(r"\multicolumn{4}{@{}l}{Holm-adjusted $p$, other sensitivity family} \\")
    for k, lab in (("1|all|>=21|length", "Length-adjusted"), ("1|all|>=21|duplicates_removed", "Duplicates removed"), ("1|all|>=50|none", "$\\geq$50 solvers per side")):
        L.append(f"\\quad {lab} & " + " & ".join(p(x["holm"]["other"][k]) for x in (S["challenge"], S["course"], T)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("model", "\n".join(L))
    w = S["challenge"]["experience_weights"]
    write("expweights", ", ".join(f"{v(w[k], 2)}" for k in sorted(w)))


# ------------------------------------------------------------------ S5 pipeline test
def t_pipeline():
    T = load("aoj_same_problem_test/summary.json")
    C = load("aoj_same_problem/challenge/summary.json")
    L = [r"\begin{tabular}{@{}lrrcrr@{}}", r"\toprule",
         r"Analysis (measure \#1) & Problems & $\hat\Delta$ & 95\% CI & $p$ & Positive \\", r"\midrule"]
    L.append(res_row("Primary", T["primary"]))
    for k, lab in (("all", "$\\geq$50 solvers per side"), ("PCK", "PCK-origin, $\\geq$50"), ("PCK+JOI", "PCK and JOI, $\\geq$50")):
        L.append(res_row(lab, T["primary_sets"].get(k + "|>=50", T["primary_sets"].get(k))))
    L.append(res_row("Experience reweighted", T["population_shift"]["experience_reweighted"]))
    L.append(res_row("Returning solvers only", T["population_shift"]["returning_solvers"]))
    L.append(res_row("Length-adjusted", T["length"]))
    L.append(res_row("Duplicates removed", T["duplicates_removed"]))
    L.append(res_row("Vendi score per solution", T["vendi"]))
    m = T["mixed_model"]
    L.append(f"Fixed-effects model, $\\beta$ (SE) & {m['problems']} & {d(m['coef_after'], 4)} & ({v(m['se_after'], 4)}) & {p(m['p_after'])} & -- \\\\")
    sc = T["specification_curve"]
    L.append(r"\midrule")
    L.append(f"Specification runs (validated) & \\multicolumn{{5}}{{l}}{{{sc['runs']} ({sc['validated_runs']}); validated median {d(sc['validated_median_effect'])}, "
             f"{pct(sc['validated_same_sign_as_primary'], 0)} with the primary sign}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("pipeline", "\n".join(L))
    assert C["primary"]["problems"] == 349


# ------------------------------------------------------------------ S6 coding agreement
def t_coding():
    a = load("algorithm_discrimination/codenet_coding_agreement.json")
    c = load("algorithm_discrimination/codenet.json")
    L = [r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Quantity & Value \\", r"\midrule",
         f"Programs labelled (30 problems $\\times$ 10 users) & {a['programs']} \\\\",
         f"Programs with identical paradigm and technique labels from both coders & {a['identical_paradigm_technique']} ({pct(a['identical_share'])}) \\\\",
         f"Programs adjudicated & {a['adjudicated']} \\\\",
         f"Within-problem pairs & {n(a['pairs'])} \\\\",
         f"Agreement on the pair class (same / partial / different) & {pct(a['pair_class_agreement'])} \\\\",
         f"Cohen's $\\kappa$, pair class & {v(a['pair_class_kappa'])} \\\\",
         f"Cohen's $\\kappa$, same vs.\\ not same & {v(a['same_vs_not_kappa'])} \\\\",
         r"\midrule",
         f"Final pairs: same / partial / different (strict) & {c['pairs']['same']} / {c['pairs']['partial']} / {c['pairs']['different_strict']} \\\\",
         f"Problems with both kinds of pairs: strict / broader & {c['problems_strict']} / {c['problems_loose']} \\\\",
         r"\bottomrule", r"\end{tabular}"]
    write("coding", "\n".join(L))


# ------------------------------------------------------------------ S7 AOJ data description
def t_population():
    P = load("aoj_public_all/population.json")["results"]
    L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Challenge} & \multicolumn{2}{c}{Course} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"& Before & After & Before & After \\", r"\midrule"]
    def line(lab, f):
        L.append(lab + " & " + " & ".join(f(P[c][s]) for c in ("challenge", "course") for s in ("before", "after")) + r" \\")
    line("First accepted solutions", lambda x: n(x["first_accepted_solutions"]))
    line("Distinct solvers", lambda x: n(x["distinct_solvers"]))
    for lang in ("C/C++", "Java", "Python", "other"):
        line(f"\\quad {lang.replace('other', 'Other')} share", lambda x, lang=lang: pct(x["language_share"][lang]))
    line("Prior problems solved, median", lambda x: v(x["prior_problems_solved"]["median"], 0))
    line("\\quad interquartile range", lambda x: f"{v(x['prior_problems_solved']['q1'], 0)}--{v(x['prior_problems_solved']['q3'], 0)}")
    line("Solvers active before the cut", lambda x: "--" if x["share_solvers_active_before_cut"] is None else pct(x["share_solvers_active_before_cut"]))
    B = load("aoj_public_all/by_category.json")["by_category"]
    L.append(r"\midrule")
    L.append("Public share of accepted solutions & " + " & ".join(pct(B[c][f"{s}_public_share"]) for c in ("challenge", "course") for s in ("before", "after")) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("population", "\n".join(L))

    K = load("aoj_public_all/challenge_sources_summary.json")["by_kind"]
    L = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r"Contest of origin & Problems ($\geq$40 solvers) & $\geq$21 per side & $\geq$50 per side \\", r"\midrule"]
    tot = [0, 0, 0]
    for k in ("PCK", "JOI", "ICPC", "university/other contest", "unknown"):
        r = K[k]
        tot = [tot[0] + r["problems"], tot[1] + r["usable_ge21"], tot[2] + r["usable_ge50"]]
        lab = {"university/other contest": "University and other contests", "unknown": "Unknown"}.get(k, k)
        L.append(f"{lab} & {n(r['problems'])} & {r['usable_ge21']} & {r['usable_ge50']} \\\\")
    L.append(r"\midrule")
    L.append(f"Total & {n(tot[0])} & {tot[1]} & {tot[2]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("sources", "\n".join(L))

    C = load("codenet_checks/summary.json")["codenet_policy"]
    write("codenet_policy", f"{n(C['counts']['matched_public'])} of {n(C['counts']['matched_public'] + C['counts']['matched_private'] + C['counts']['matched_none'])} "
          f"({pct(C['share_public_of_matched'])})")


# ------------------------------------------------------------------ S8 process contrasts
def t_process():
    S = load("mechanism_paths/sensitivity.json")["contrasts"]
    lab = {"C_first_answer_vs_answer_in_hand": ("C1", "First code answer", "Answer in hand"),
           "D_incorrect_vs_correct_answers": ("C2", "Incorrect answer", "Correct answer"),
           "D_correct_answers_vs_accepted": ("C3", "Correct answer", "Accepted submission"),
           "A_first_rejected_vs_accepted": ("C4", "First submission (rejected)", "Accepted submission"),
           "B_last_rejected_vs_accepted": ("C5", "Last rejected submission", "Accepted submission")}
    L = [r"\begin{tabular}{@{}lllrrrrrrrr@{}}", r"\toprule",
         r"& $X$ & $Y$ & Problems & Mean $d_p$ & H/L/Z & $p$ (median) & $p$ (mean) & Holm (mean) & $p$ (sign) & Holm (sign) \\", r"\midrule"]
    for c in sorted(S, key=lambda c: lab[c["contrast"]][0]):
        k, x, y = lab[c["contrast"]]
        L.append(f"{k} & {x} & {y} & {c['problems']} & {d(c['mean'])} & {c['higher']}/{c['lower']}/{c['zero']} & "
                 f"{p(c['median_flip_p'])} & {p(c['mean_flip_p'])} & {p(c['mean_flip_holm'])} & {p(c['sign_test_p'])} & {p(c['sign_test_holm'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write("process", "\n".join(L))


def main():
    t_exclusions()
    for s in ("challenge", "course"):
        spec_summary(s)
        spec_matrix(s)
    spec_sets()
    t_years()
    t_hetero()
    t_model()
    t_pipeline()
    t_coding()
    t_population()
    t_process()
    print("tables ->", OUT)


if __name__ == "__main__":
    main()
