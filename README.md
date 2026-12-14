# Solution convergence under AI assistance

Analysis code, pseudonymised code-free data, aggregate results and figures for the manuscript
*Measuring Solution Convergence in AI-Assisted Programming: Author-Controlled Validation and Cross-Context Evidence*
(University of Aizu, Japan).

The study asks whether accepted programming solutions become more alike when programmers use AI assistants. It
(1) validates 15 code-similarity measures on whether they track the solution rather than the author,
(2) compares accepted solutions from a four-hour AI-permitted session on the 13 final-round problems of the
PC Koshien 2026 programming contest (21 participants, every AI request and answer logged) with pre-AI solutions,
(3) compares accepted public solutions to the same Aizu Online Judge (AOJ) problems before and after the release of
ChatGPT (cut: 30 November 2022), and (4) locates where in the session's process (AI answers, oracle-correct and
incorrect answers, rejected and accepted submissions) the similarity arises.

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
| [`supplement/`](supplement/) | The supplementary material (PDF): AOJ analysis plan and deviations, samples and exclusions, complete specification results, pipeline test on pre-AI data, codebook of the algorithm labels, AOJ data description; its tables (`code/supplement_tables.py`) and figures (`code/supplement_figures.py`) are generated from `results/` |
| [`reproduce/`](reproduce/) | A standard-library script that recomputes the main results from `data/` and checks them against `results/` |

## Research questions and main results

Primary measure (#1): UniXcoder fine-tuned contrastively on pre-AI CodeNet solutions, applied to anonymised code
reduced to what `main` reaches; cosine similarity over same-language pairs.

| | Question | Result | File |
|---|---|---|---|
| RQ1 | Do similarity measures track the solution rather than the author? | On the author-controlled task (same problem, other author vs. same author, other problem), standard measures reach AUC 0.515–0.625 (Dolos 0.515). The fine-tuned measure on template-stripped code reaches AUC 0.961 (95% CI 0.935–0.976; users × problems cluster bootstrap) and MAP@R 0.655 on held-out problems and users, and AUC 0.962 (0.895–0.991) on a second test pool not used for any earlier decision. Within a problem, it separates different algorithms moderately: AUC 0.678 on DivAlgo labels (524 problems) and 0.775 on 8 language-model-coded AOJ problems, against about 0.60 for the base model; the paired advantage over stripped token TF-IDF is +0.021 on DivAlgo and +0.077 on the AOJ sample (interval includes zero). With the labels of an independent coder of another model on the 52 adjudicated programs, the AOJ-sample AUC is 0.820 (10 problems). | `results/finetune/centred_validation.json`, `results/finetune/tfidf_validation.json`, `results/ast_dolos/summary.json`, `results/revision/measure.json`, `results/algorithm_discrimination/` |
| RQ2 | Are AI-assisted solutions more alike than pre-AI solutions? | PCK 2026 median similarity 0.870 vs 0.769 for pre-AI CodeNet solutions to PCK-origin problems (gap +0.101, 95% CI +0.074 to +0.130; length-adjusted +0.113, +0.084 to +0.141); higher on all 15 measures, within C/C++ (+0.102) and C++ (+0.101), and against length-matched AOJ problems. Cut to the first 510-token window, the unadjusted gap is +0.054 (CI includes zero) and the length-adjusted gap +0.101. On pairs of single-window programs the gap is +0.086, and with CodeNet pairs reweighted to the PCK 2026 length distribution +0.110; on pre-AI AOJ solutions, pairs of multi-window programs are less alike than single-window pairs of similar length. The AI answers participants had in hand lie +0.043 above CodeNet, less than half the gap of the accepted submissions (+0.098). On the DivAlgo algorithm scale (same minus different algorithm: 0.058), the field gap is 1.7 units and the AOJ upper limits 0.11 and 0.13. On programs from which stripping removed nothing, the length-adjusted gap is +0.108. Answers sampled from the session's models without participants lie +0.077 above CodeNet (session-weighted); 223 of the 819 answers pass the public AOJ test data (gpt-4o 15.4%, Haiku 26.4%, Gemini 39.9%; none on problems 9 to 13). Against all model answers, the accepted submissions lie above them on 10 of 13 problems and are less similar to them than to each other; against the correct answers (7 and 8 problems), neither difference is detectable (−0.008, 95% CI −0.023 to +0.031; similarity to the correct answers minus to each other −0.006, −0.028 to +0.013). Against 21 random public AOJ C/C++ solutions per problem, the length-adjusted gap of the PCK-origin problems is +0.124 (before the cut) and +0.110 (after). With the raw view, the length-adjusted gap is +0.108. | `results/field_validated/summary.json`, `results/revision/summary.json`, `results/revision/measure.json`, `results/scale_and_length/summary.json` |
| RQ3 | Are AOJ solutions to the same problems more alike after ChatGPT? | The median within-problem change of public C/C++ solutions is close to zero. Challenge problems: +0.001 (95% CI −0.004 to +0.006, p = 0.55, 349 problems). Course problems: +0.001 (−0.006 to +0.008, p = 0.73, 240 problems). Unchanged under population-shift, length, duplicate and threshold adjustments, with an after window of equal length (36 months, to 29 November 2025: challenge −0.001, p = 0.83; course −0.000, p = 0.96), and across 168 validated specifications; the per-problem changes are symmetric, with the spread of pre-AI fake cuts. By year against 2021, the challenge change is +0.003 (2020) and −0.004 (2022) before the cut and between −0.013 (2024, the only interval excluding zero) and +0.006 (2025) after it; every course interval includes zero. A trend test on all 376 challenge problems gives a slope of −0.000 per year (95% CI −0.005 to +0.003). A two-way user × problem bootstrap widens the intervals about twofold (challenge −0.012 to +0.011; course −0.009 to +0.010). As a conditional sensitivity analysis, the upper confidence limit bounds the share of solvers who could have converged as strongly as in the session at 6.3% to 25.0% (11.0% to 33.2% under the two-way bootstrap). | `results/aoj_same_problem/`, `results/revision/summary.json` |
| RQ4 | Where in the session does the similarity arise? | Paired over the 13 problems with the same participants: first AI code answer → last answer before acceptance +0.112 (13/13 problems); oracle-incorrect → correct answers +0.060 (9/11); rejected → accepted submissions +0.079 (first, 13/13) and +0.078 (last, 12/13); no rise with attempt number. Of the 173 participant–problem units with a preceding AI code answer, 82.1% of first accepted submissions are token-identical to it (comments removed). Exact sign-flip test of the median: p = 0.016–0.031 per contrast (Holm 0.078 over the five, the smallest value this test can reach); sensitivity analysis with the mean difference: Holm 0.001–0.023 for the four positive contrasts; a fixed cohort shows no rise over attempts. Same-provider pairs are not more alike than different-provider pairs (−0.007, 95% CI −0.027 to +0.021). | `results/mechanism_paths/summary.json`, `results/mechanism_paths/sensitivity.json`, `results/field_validated/summary.json`, `results/revision/summary.json` |

Pre-AI fake cuts (2014, 2016, 2018) on the same challenge problems show no rise in similarity
(`results/codenet_checks/summary.json`).

## Figures

Four method diagrams show the architecture of the study, illustrate the author effect that the validation controls
for, place the data sources on a time axis, and show the points of the session compared in RQ4.

**Architecture.** The three data sources, the five steps of the measure (trained and validated on pre-AI CodeNet only),
the analyses for RQ2 to RQ4, and the main result of each.

![Architecture](figures/fig_architecture.png)

**Author effect.** Invented toy programs: one author's template makes two solutions to different problems look alike;
stripping removes unreachable definitions, and a valid measure rates the other-author, same-problem pair higher.

![Author effect](figures/fig_author_effect.png)

**Data timeline.** Pre-AI CodeNet AOJ (to 20 Aug 2020) with the fake cuts, the AOJ before and after windows around the
ChatGPT release, and the PCK 2026 session.

![Data timeline](figures/fig_timeline.png)

**Session contrasts.** Points of the session for one participant on one problem and the five paired contrasts of RQ4,
with the median per-problem difference of each.

![Session contrasts](figures/fig_session.png)

**Fig. 1.** Validation AUC and length-adjusted field gap (PCK 2026 minus pre-AI CodeNet) for the 15 measures.

![Validation vs gap](figures/fig1_validation_vs_gap.png)

**Fig. 2.** Specification curve of the AOJ challenge study: median per-problem change with 95% bootstrap intervals,
ordered by effect; the primary specification is circled.

![Specification curve](figures/fig2_specification_curve.png)

**Fig. 3.** (a) Median per-problem change in similarity by year against 2021, the last full year before the release of
ChatGPT, with 95% problem-bootstrap intervals (AOJ challenge and course problems). (b) Per-problem change at pre-AI fake
cuts on the same challenge problems and at the real cut; the dashed line marks the field gap for scale.

![Same-problem timeline](figures/fig3_same_problem_timeline.png)

**Fig. 4.** Mean pairwise similarity of the AI answers participants received and of the same participants' accepted
submissions, per PCK 2026 problem.

![Mechanism](figures/fig4_mechanism.png)

**Fig. 5.** AUC of the fine-tuned and base measures on four tasks: author-controlled discrimination on the validation pool
and on the second test pool, and within-problem algorithm discrimination on DivAlgo and on the AOJ sample.

![Validation tasks](figures/fig5_validation_tasks.png)

**Fig. 6.** Paired contrasts along the session's process, and median similarity by submission attempt (all participants
and a fixed cohort).

![Process](figures/fig6_process.png)

**Fig. 7.** Field gap (PCK 2026 minus pre-AI CodeNet) under alternative comparisons, with 95% bootstrap intervals.

![Field robustness](figures/fig7_field_robustness.png)

**Fig. 8.** Correspondence of the 217 first accepted PCK 2026 submissions with the last AI code answer received before
them.

![Token correspondence](figures/fig8_token_correspondence.png)

## Data

All tables use the primary measure. Similarities are rounded to six decimals.

| File | Rows | Columns |
|---|---|---|
| `aoj_challenge_solutions.csv`, `aoj_course_solutions.csv` | one per analysed AOJ solution | `problem` (public AOJ ID), `side` (before / after), `solution` (random ID within the problem), `lang` (c / cpp), `tokens` (anonymised view), `windows` (510-token windows the embedding averages over), `prior_solved` (the solver's earlier first accepted solutions on AOJ), `returning` (solver active before the cut), `year`, `after_36m` (1 if before the cut or submitted before 30 November 2025, i.e. within an after window as long as the before window) |
| `aoj_challenge_pairs.csv.gz`, `aoj_course_pairs.csv.gz` | one per same-language pair within a problem and side | `problem`, `side`, `solution_a`, `solution_b`, `similarity` |
| `field_items.csv` | one per solution or answer | `item` (random ID), `group` (`PCK2026_submission_C1` and `CodeNet` for RQ2; `PCK2026_submission` and `PCK2026_answer` for RQ4), `problem` (P01–P13 for PCK 2026, public AOJ ID for CodeNet), `participant` (random ID, PCK 2026 only), `lang`, `tokens`, `provider`, `model_alias` (random code; the participant's dominant provider and alias on the problem), `windows` (510-token windows the embedding averages over) |
| `field_pairs.csv.gz` | one per same-language pair within a group and problem | `item_a`, `item_b`, `similarity` |

## Reproducing the results

```
python reproduce/reproduce.py
```

The script needs only the Python standard library. It recomputes, from `data/`, the RQ2 medians and length-adjusted
effect, the RQ3 primary change, confidence interval, sign-flip p-value, experience reweighting and returning-solver
results for both AOJ studies, and the RQ4 mechanism and provider results, and compares each with `results/`.

The additional checks on the same tables (bootstrap intervals and Freedman–Lane test for the field gap, within-language
gaps, a participant × problem bootstrap, length-matched AOJ problems, the distribution of per-problem AOJ changes, the
36-month after window, the change by year, and provider intervals) are recomputed, also with the standard library only, by

```
python code/revision_checks.py data results
```

which writes `results/revision/summary.json`.

The figures are rebuilt from `results/` with `python code/figures.py`; the method diagrams, which read no data,
with `python code/schematics.py`.

## Fine-tuned model

The weights of the fine-tuned measure (#1) are on Hugging Face: [mdaniel-108/unixcoder-solution-similarity](https://huggingface.co/mdaniel-108/unixcoder-solution-similarity) (Apache-2.0, initialized from `microsoft/unixcoder-base`, trained on Project CodeNet only). `finetune.py` reproduces them; its `views` function gives the anonymized, template-stripped input the model expects (stripping with `prune.mjs`).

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
| Measurement checks: truncation, cluster-bootstrap intervals, second test pool, first-window field gap | `revision_measure.py` | `revision/measure.json` |
| Algorithm discrimination within a problem (DivAlgo human pools, CC BY 4.0; and a coded AOJ sample) | `algo_discrimination.py` | `algorithm_discrimination/` |
| Additional checks on the code-free tables | `revision_checks.py` | `revision/summary.json` |
| Flag for the 36-month after window (added to `data/`) | `equal_window.py` | (`data/`) |
| Sensitivity tests of the process contrasts (mean sign-flip, sign test) | `process_sensitivity.py` | `mechanism_paths/sensitivity.json` |
| Where the session's similarity arises (process contrasts and submission trajectories) | `mechanism_paths.py` | `mechanism_paths/` |
| Similarity scale, algorithm clusters and length checks | `scale_and_length.py` | `scale_and_length/` |
| Field gap on programs unchanged by stripping | `strip_asymmetry.py` | `strip_asymmetry/` |
| AOJ change against validation AUC as a continuous value | `auc_continuous.py` | `auc_continuous/` |
| Independent third coder on the adjudicated algorithm labels | `third_coder.py` | `algorithm_discrimination/third_coder.json` |
| Model output without participants (gpt-4o, Claude Haiku 4.5, Gemini 3.1 Flash-Lite; needs the problem PDFs and API keys) | `model_only.py` | `model_only/` |
| Correctness of the model-only answers on the public AOJ test data (sandboxed local judge, Linux) | `model_only_judge.py`, `judge.py` | `model_only/correctness.json`, `model_only/summary_correct.json`, `model_only/summary_subset.json` |
| Controlled calibration: injected copies, copies with the owner's template, and a shared template in pre-AI pools | `calibration.py` | `calibration/` |
| Field gap against public AOJ solutions to the same problems | `pck_origin_baseline.py` | `pck_origin_baseline/` |
| Field gap and validation AUC per code view (raw, stripped, anonymized) | `view_field_gap.py` | `view_field_gap/` |
| Two-way user × problem bootstrap and solver concentration (needs a local map of solution codes to hashed users, not released) | `author_bootstrap.py` | `author_bootstrap/` |
| Bound under alternative bootstraps and session gaps | `bound_sensitivity.py` | `bound_sensitivity/` |
| Fine-tuning with three further seeds | `finetune_remote.py` (`SC_SEED`), `seed_variance.py` | `seed_variance/` |
| Code-free tables in `data/` | `export_release.py` | (`data/`) |
| Figures | `figures.py`, `schematics.py` (method diagrams) | (`figures/`) |
| Tables and figures of the supplementary material | `supplement_tables.py`, `supplement_figures.py` | (`supplement/tables/`, `supplement/figures/`) |

No submitted program was executed by this pipeline: programs were parsed, and in `compiled.py` only compiled. The
correctness of session programs in `mechanism_paths.py` comes from existing scores of a frozen test oracle (not
distributed). The DivAlgo solutions are not redistributed; `algo_discrimination.py` reads the public test file of the
DivAlgo human pools.

## Ethics

The PCK 2026 study was approved by the Ethics Committee of the University of Aizu, and participants gave written
consent. AOJ and CodeNet code was used only in public form, and AOJ user names were replaced by salted hashes before
analysis.
