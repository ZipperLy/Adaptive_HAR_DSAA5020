# Companion reproduction record (outside the six-page manuscript)

This document consolidates information omitted for space. It reports completed work only and contains no instruction to retrain, recalibrate or rerun the final experiment. `main.pdf` is the page-limited course manuscript. This file and the companion detailed report are separate reproduction assets, not an appendix to that PDF.

## Authoring and scope

The starting point is the preserved `../final_merged_v2` manuscript and `../AdaptiveHAR_Academic_Report_Source_v2.zip`. A byte-identical copy of that source archive is included under `reproducibility/`, together with its 19-page PDF. It contains the full data diagnostics, interpolation and feature definitions, original figures/tables, all 14 references, frozen-configuration table and completed-result evidence. No omitted result was recomputed. ACM compression condenses narrative and selects two existing figures; it does not change the experiments.

Part 2 formal manuscript is integrated in `sections/part2_author_content.tex` (with `tables/part2_results.tex` and `figures/part2_robustness.pdf`), replacing the earlier 0.82-column placeholder. All Part 1 (`sections/data.tex`, `figures/mask_fidelity.pdf`) and Part 3 (`sections/inference.tex`, `sections/evaluation.tex`, `tables/main_results.tex`, `figures/part3_robustness.pdf`) source files remain byte-identical to `ACM_v1_原始合稿/`. The compiled `main.pdf` is strictly six pages including all 14 references, with zero Overfull warnings, zero forbidden font/geometry overrides, and no appendix.

## Retained protocol

- Six neural training subjects: S103--S107 and S109. Validation: S101, 1,932 windows. Held-out testing: S102/S108, 2,037/2,027 windows. E1--E9 use Baseline/Physics/Diffusion p000 models, seeds 42/43/44, and Full/Confidence-only/Quality-aware. Group Dropout and Physics Compound are delivered models, not completed joint-controller experiments.
- All ten conditions are equally weighted within each seed; seed means are then averaged. Neural macro-F1 uses all 12 labels, with undefined scores zero. Development forests instead average classes present per participant, and are not directly comparable to the neural matrix.
- Neural performance is full-cohort: 1,097,280 policy-window calls. Batch-128 active-row compaction avoids executing later blocks for already exited rows. Timing is a distinct batch-one engine with observers off.
- Timing subset: seed 20261224, 32 source windows per test subject, paired across all models/conditions/policies. Five rounds use schedule seed 42; 50 validation warmups per stage/head and per policy; 86,400 measured calls. P50/P95 are within-round interpolated quantiles averaged across rounds, not pooled quantiles. Loading, preprocessing and logging lie outside the timed interval; active quality extraction and routing are included.
- CPU: Intel Core i9-14900HX, Windows 11, one torch thread; Python 3.12.7/Keras 3.15.1/torch 2.14.1+cpu/NumPy 1.26.4. Timing nonstationarity is retained, including the first-model Full 22.9837 ms and quality 1.9727 ms. These are not device-independent latency or energy claims.

## Frozen calibration detail

S101 only; every condition must satisfy policy F1 >= same-model Full F1 - 0.01. Minimize mean model MACs, then maximize equal-condition F1, then canonical hash. The independent confidence grid is .50/.60/.70/.80/.90/.95/.99/1.00, making 64 pairs. The 20 signal/entropy gate settings are: no bound; entropy caps .3/.6/.9; per-group zero fraction caps 0/.5/.99; low-variance count caps 0/1/2; stuck count caps 0/1/2; adjacent-unchanged fraction caps .9/.99; fluctuation caps 1/4; noise caps .5/2; and one combined fluctuation <= 4/noise <= 2 setting. These are 18 single caps, one unconstrained setting and one combination, not a Cartesian product of all caps.

Each gate crosses the 64 confidence pairs; 64 exact confidence-only degenerations give 1,344 quality candidates. With the 64 confidence candidates, each checkpoint has 1,408 search rows, totaling 12,672. The exact selected nine configurations and counts remain in the detailed report's frozen-policy table. All nine selected feasible compute-saving configurations; there was no post-test retuning. Signal features exclude masks, anomaly type/severity, participant ID and class labels. Original missingness is unavailable after interpolation without independent deployment telemetry.

## Evidence and audit paths in the project

- `part3/outputs/s101_calibration_v2/`: full search histories and frozen policies/hashes.
- `part3/outputs/final_main_v1/`: executed main experiment and timing records.
- `part3/outputs/final_main_v1_analysis/`: genuine final CSV/JSON aggregates and figures.
- `part3/provenance/final_main_acceptance.json`: preserved historical acceptance evidence.
- `part3/docs/FINAL_MAIN_PROTOCOL.md` and `FINAL_MAIN_RESULTS_REVIEW.md`: original protocol and result review.
- The unchanged detailed source archive includes the report evidence and formatting scripts; no raw dataset or trained-model redistribution is added here.

The condensed table copies each E1--E9 row from v2, adding the existing P95 values from its timing table. The 29.31% and 29.93% global MAC savings and +0.154/+0.113 pp F1 changes retain equal training-version/seed/condition weights. Pooled constraint violations are 15/90 and 17/90; individual-subject rows overlap these and must not be added as independent trials. Six checkpoints have identical paired adaptive predictions/exits; the other three differ in confidence thresholds as well as gates. Entropy-only changes are not sensor-proxy ablations.

## Template and document build

Official production source: https://mirrors.ctan.org/macros/latex/contrib/acmart.zip (acmart 2.22, dated 2026-11-24). Generated `acmart.cls` is unmodified; `ACM-Reference-Format.bst` is the supplied official bibliography style. The source archive includes class, docstrip sources, license, BibTeX file and compiled bibliography. The acmart `sigconf,nonacm` options retain default nine-point type, margins and column gap while omitting irrelevant ACM publication rights metadata. No conference, DOI or publication acceptance is invented.

Only standard English hyphenation and a one-em emergency line-breaking allowance are used; no body/table font reduction, geometry override, negative spacing or graphic scaling of text is used to meet the limit. Positive reserved space marks the pending Part 2 manuscript. Tectonic resources are isolated under this report's `build/` directory; no Python/base environment changes were made.

Local build from this directory:

```powershell
$env:TECTONIC_CACHE_DIR = Join-Path $PWD 'build/tex-cache/tex-cache'
tectonic --only-cached --untrusted --keep-logs --keep-intermediates main.tex
pdfinfo main.pdf
```

On Overleaf, select `main.tex` with XeLaTeX and normal BibTeX processing (or use latexmk -xelatex locally). Check the page count after any merge. The manuscript has no appendix; its total PDF page count includes all references.
