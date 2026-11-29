# Solution convergence under AI assistance

Analysis code, pseudonymised code-free data, aggregate results and figures for the manuscript
*Convergence Where AI Is Used, Not Across the Platform: Validated Measurement of Solution Similarity in a Logged
AI-Permitted Session and on an Online Judge* (University of Aizu, Japan).

The study asks whether accepted programming solutions become more alike when programmers use AI assistants. It
(1) validates 15 code-similarity measures on whether they track the solution rather than the author,
(2) compares accepted solutions from a four-hour AI-permitted session on the 13 final-round problems of the
PC Koshien 2026 programming contest (21 participants, every AI request and answer logged) with pre-AI solutions,
(3) compares accepted public solutions to the same Aizu Online Judge (AOJ) problems before and after the release of
ChatGPT (cut: 30 November 2022), and (4) relates the session's accepted submissions to the AI answers the
participants received.

> **No source code from any participant or AOJ user is included.** There is no program text, prompt, assistant
> answer, timestamp, user name, account ID or judge submission ID in this repository. The session and the AOJ
> solutions appear only as pseudonymised, code-free similarity tables in [`data/`](data/) (new random IDs; rows
> shuffled). They are enough to recompute the main results; see [Reproducing the results](#reproducing-the-results).

## Repository layout

| Path | Contents |
|---|---|
| [`code/`](code/) | The full analysis pipeline (see [Pipeline](#pipeline)) |
| [`data/`](data/) | Pseudonymised, code-free similarity tables for the primary measure (see [Data](#data)) |
| [`results/`](results/) | Aggregate outputs (JSON and per-problem CSV) of every analysis |
| [`figures/`](figures/) | The manuscript figures (PDF, with PNG copies for viewing) |
| [`reproduce/`](reproduce/) | A standard-library script that recomputes the main results from `data/` and checks them against `results/` |

## Research questions and main results

Primary measure (#1): UniXcoder fine-tuned contrastively on pre-AI CodeNet solutions, applied to anonymised code
reduced to what `main` reaches; cosine similarity over same-language pairs.

| | Question | Result | File |
|---|---|---|---|
| RQ1 | Do similarity measures track the solution rather than the author? | Standard measures barely separate the two (AUC 0.52–0.62; Dolos 0.515). The fine-tuned measure on template-stripped code reaches AUC 0.961 and MAP@R 0.653 on held-out problems and users. | `results/finetune/centred_validation.json`, `results/finetune/tfidf_validation.json`, `results/ast_dolos/summary.json` |
| RQ2 | Are AI-assisted solutions more alike than pre-AI solutions? | PCK 2026 median similarity 0.864 vs 0.766 for pre-AI CodeNet solutions to PCK-origin problems (length-adjusted +0.112, p < 0.0001); higher on all 15 measures. | `results/field_validated/summary.json` |
| RQ3 | Are AOJ solutions to the same problems more alike after ChatGPT? | No. Challenge problems: median change +0.001 (95% CI −0.004 to +0.005, p = 0.76, 348 problems). Course problems: +0.001 (−0.003 to +0.006, p = 0.50, 241 problems). Unchanged under population-shift, length, duplicate and threshold adjustments and across 168 validated specifications. | `results/aoj_same_problem/` |
| RQ4 | Do participants converge beyond the AI answers they received? | Accepted submissions are more alike than the answers the same participants received (0.854 vs 0.808; answers more alike on 1 of 13 problems, p = 0.015). Same-provider pairs are not more alike than different-provider pairs (−0.007, p = 0.59). | `results/field_validated/summary.json` |

Pre-AI fake cuts (2014, 2016, 2018) on the same challenge problems show no rise in similarity
(`results/codenet_checks/summary.json`).

## Figures

**Fig. 1.** Validation AUC and length-adjusted field gap (PCK 2026 minus pre-AI CodeNet) for the 15 measures.

![Validation vs gap](figures/fig1_validation_vs_gap.png)

**Fig. 2.** Specification curve of the AOJ challenge study: median per-problem change with 95% bootstrap intervals,
ordered by effect; the primary specification is circled.

![Specification curve](figures/fig2_specification_curve.png)

**Fig. 3.** Per-problem change in similarity: pre-AI fake cuts on the same challenge problems and the real cut at the
release of ChatGPT (AOJ challenge and course problems). The dashed line marks the field gap for scale.

![Same-problem timeline](figures/fig3_same_problem_timeline.png)

**Fig. 4.** Mean pairwise similarity of the AI answers participants received and of the same participants' accepted
submissions, per PCK 2026 problem.

![Mechanism](figures/fig4_mechanism.png)

## Data

All tables use the primary measure. Similarities are rounded to six decimals.

| File | Rows | Columns |
|---|---|---|
| `aoj_challenge_solutions.csv`, `aoj_course_solutions.csv` | one per analysed AOJ solution | `problem` (public AOJ ID), `side` (before / after), `solution` (random ID within the problem), `lang` (c / cpp), `tokens` (anonymised view), `prior_solved` (the solver's earlier first accepted solutions on AOJ), `returning` (solver active before the cut), `year` |
| `aoj_challenge_pairs.csv.gz`, `aoj_course_pairs.csv.gz` | one per same-language pair within a problem and side | `problem`, `side`, `solution_a`, `solution_b`, `similarity` |
| `field_items.csv` | one per solution or answer | `item` (random ID), `group` (`PCK2026_submission_C1` and `CodeNet` for RQ2; `PCK2026_submission` and `PCK2026_answer` for RQ4), `problem` (P01–P13 for PCK 2026, public AOJ ID for CodeNet), `participant` (random ID, PCK 2026 only), `lang`, `tokens`, `provider`, `model_alias` (random code; the participant's dominant provider and alias on the problem) |
| `field_pairs.csv.gz` | one per same-language pair within a group and problem | `item_a`, `item_b`, `similarity` |

## Reproducing the results

```
python reproduce/reproduce.py
```

The script needs only the Python standard library. It recomputes, from `data/`, the RQ2 medians and length-adjusted
effect, the RQ3 primary change, confidence interval, sign-flip p-value, experience reweighting and returning-solver
results for both AOJ studies, and the RQ4 mechanism and provider results, and compares each with `results/`.

The figures are rebuilt from `results/` with `python code/figures.py`.

## Pipeline

The full pipeline needs the raw data, which are not distributed: the PCK 2026 session records (not released), Project CodeNet, and public AOJ solutions fetched
through the AOJ API. Paths are set with environment variables (`SC_*`); see the header of each script.

| Step | Script | Output in `results/` |
|---|---|---|
| AOJ metadata: public/private counts, problem kinds, solver population | `aoj_public_count.py`, `aoj_public_count_all.py`, `aoj_split_challenge_course.py`, `aoj_sources.py`, `aoj_population.py` | `aoj_public/`, `aoj_public_all/` |
| Public AOJ source code before and after the cut | `aoj_fetch_public.py` | `aoj_code_fetch/` |
| CodeNet extract, policy check and same-problem placebo cuts | `codenet_extract.py`, `codenet_checks.py` | `codenet_checks/` |
| Template stripping (code reachable from `main`) | `prune.mjs` | (intermediate) |
| Syntax-tree and Dolos measures | `ast_dolos.mjs`, `ast_dolos.py` | `ast_dolos/` |
| Embedding measures, placebo cuts and validation | `gpu_pilot.py`, `style_check.py`, `second_model.py`, `placebo_validation.py` | `gpu_pilot/`, `style_check/`, `second_model/`, `placebo_validation/` |
| Fine-tuned measure and its validation | `finetune.py`, `centred_validation.py`, `tfidf_stripped_validation.py` | `finetune/` |
| Field study (RQ2, RQ4) | `convergence_feasibility.py`, `mechanism.py`, `compiled.py`, `field_validated.py`, `field_per_problem.py` | `summary.json`, `per_problem.csv`, `mechanism/`, `compiled/`, `field_validated/` |
| AOJ before/after study (RQ3) | `aoj_analysis.py` (`aoj challenge`, `aoj course`; `test` runs the pipeline on a pre-AI fake cut) | `aoj_same_problem/`, `aoj_same_problem_test/` |
| Code-free tables in `data/` | `export_release.py` | (`data/`) |
| Figures | `figures.py` | (`figures/`) |

No submitted program was executed at any stage: programs were parsed, and in `compiled.py` only compiled.

## Ethics

The PCK 2026 study was approved by the Ethics Committee of the University of Aizu, and participants gave written
consent. AOJ and CodeNet code was used only in public form, and AOJ user names were replaced by salted hashes before
analysis.
