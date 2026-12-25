# AdaptiveHAR Part 3: frozen adaptive inference and final evaluation

**Contributor:** [Yufei Sun (`yufeisun-ai`)](https://github.com/yufeisun-ai). See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the confirmed team roles and integration scope.

This directory integrates the accepted Part 3 final delivery without changing Parts 1 or 2. It contains backend-neutral stage/control interfaces, Keras 3 + torch CPU model loading, the official-data adapter, observable quality features, confidence/quality rules, executed-stage/head MAC accounting, S101 calibration, E1–E9 execution, metrics, visualization and tests. No recognizer training or corruption generation is performed here.

The archived main study saved **29.31% / 29.93%** mean model MACs with Confidence-only / Quality-aware, respectively. Overall mean macro-F1 was approximately stable, but quality-aware routing showed no stable additional net benefit; validation constraints did not uniformly transfer and P95 latency did not improve. These are completed results, not new claims from this integration.

## Environment and team integration

The accepted environment is Windows x64, **Python 3.12.7, Keras 3.15.1, torch 2.14.1+cpu, NumPy 1.26.4, Matplotlib 3.9.2**. Use the supplied Windows CPython 3.12 CPU lock; do not install the vendored upstream TensorFlow requirements, change Anaconda base, or assume the same lock works on another OS.

Run commands from the **group repository root**:

```powershell
py -3.12 -m venv part3/.venv
part3/.venv/Scripts/python.exe -m pip install -r part3/requirements-experiment-cpu.lock.txt
```

`requirements-cpu.lock.txt` is enough for the self-contained functional tests; the full experiment lock also installs real-framework and plotting dependencies. These original version pins retain the SHA-pinned CPU torch wheel URL; they are not a complete `--require-hashes` lock. No dependency installation is needed to inspect the saved CSV/JSON.

Part 1 must supply the accepted `data/processed/v1_official/meta.json` and ten validation plus ten test NPZs. Part 2 must supply the nine accepted `p000` Keras checkpoints (three training versions × seeds 42/43/44); the repository's Part 2 source/results do not themselves contain these weights. The other twelve handoff models are optional for 21-model software acceptance. Exact data/model hashes are listed in [EXTERNAL_ARTIFACTS.json](EXTERNAL_ARTIFACTS.json). Training NPZs are not required for inference from existing checkpoints.

If the original Part 2 handoff is extracted beside this repository:

```powershell
part3/.venv/Scripts/python.exe part3/scripts/portable.py configure `
  --part1 . --part2 ../part2_handoff
part3/.venv/Scripts/python.exe part3/scripts/portable.py check
```

Alternatively use `--part2 part2` when the accepted model files are stored under the locally ignored Part 2 outputs directories. Model discovery uses content hashes because filenames repeat across training versions. Do not substitute newly trained or newly selected models. The configurator reads Part 1 files without modifying them, exports NCT to NTC once under ignored `part3/artifacts/`, does not renormalize, and does not promote hidden masks into online inputs. Reuse accepted NTC files with `--prepared-data PATH` to avoid duplicating derived tensors. A machine-local registry is created at ignored `part3/.local_paths.json`; use `--paths FILE` for another location. Existing registries/outputs are never overwritten.

Original frozen JSON retains historical locator metadata because those strings participate in identities/fingerprints. The supported launcher resolves by SHA256 to the local registry and never falls back to those old paths. Executable source has no personal workstation-root dependency. The vendored original source and MIT license are under `vendor/efficienthar-lite/`, separate from Part 2's implementation. No Git checkout outside this directory is required by the launcher.

## Git storage and verification

This is a compact repository view of `AdaptiveHAR_Part3_Final.zip` (SHA256 recorded in `provenance/REPOSITORY_IMPORT.json`):

* Complete original search traces are stored losslessly as nine `records/calibration_search/*.json.gz` files. They expand to ignored `outputs/s101_calibration_v2/*/search.json` with exact original byte hashes. `configure`/`check` restore them automatically; to prepare them alone, run `python part3/scripts/prepare_repository.py` in the installed environment.
* Selected policies, protocols, calibration summaries, final aggregate metrics/timing, E1–E9 condition/seed summaries, diagnostics and four result plot families remain in `outputs/` unchanged.
* Bulky per-window route NPZs, prediction/timing CSVs and per-model artifacts remain in the **full accepted ZIP**, outside Git. Their original names/hashes are explicitly listed in `REPOSITORY_OMITTED_FINAL_RECORDS.json`; absent bytes are not certified by repository-only checks. The 99 excluded offline validation-cache files are likewise declared, not silently treated as present.
* `part3/.gitattributes` preserves bytes instead of applying the parent repository's line-ending conversion. This is required for frozen artifact hashes and is scoped only to Part 3.

Check all tracked Part 3 bytes, decoded search records and retained result hashes without model inference:

```powershell
python part3/scripts/verify_repository.py
```

Historical acceptance evidence (including the original 149 checks) is preserved. `audit_reference/` is archived source expecting the full historical tree and excluded raw/cache files; it is not the compact view's supported runnable audit entry point. Original historical machine paths in those records are metadata, not file-resolution instructions.

## Tests and read-only result reproduction

```powershell
part3/.venv/Scripts/python.exe -m pytest part3/tests part3/portability_tests -q
part3/.venv/Scripts/python.exe part3/scripts/portable.py summarize `
  --run part3/outputs/final_main_v1 --output part3/reproduced/saved_analysis
```

The second command reads only completed saved results and regenerates condition/seed/cross-seed CSV/JSON, violations/paired-difference reports and `performance_compute.png`, `robustness.png`, `latency.png`, `exit_distribution.png`. It verifies every retained source result and explicitly reports excluded raw records. It does not load a model or use test results to choose policies. Outputs require a fresh directory.

Optional real-framework software checks should run in separate processes:

```powershell
part3/.venv/Scripts/python.exe -m pytest part3/framework_tests -q
part3/.venv/Scripts/python.exe part3/scripts/portable.py handoff-tests
part3/.venv/Scripts/python.exe -m pytest part3/data_acceptance_tests -q --team-root .
```

The first uses random initialized structure/miniature fixtures, the second needs all 21 handoff checkpoints and S101 inputs, and the third needs Part 1's full validation-index exports. They are correctness tests, not recognition experiments; integration does not rerun these neural suites.

## Optional future replay of the original experiment

These commands are documented for reproduction, **not executed during integration**:

```powershell
# S101 only; a new output directory, no automatic promotion to main-test policy.
part3/.venv/Scripts/python.exe part3/scripts/portable.py calibrate --output part3/reproduced/s101_replay
# Delivered frozen policies, unchanged fixed timing membership and authorization.
part3/.venv/Scripts/python.exe part3/scripts/portable.py final --output part3/reproduced/final_replay
part3/.venv/Scripts/python.exe part3/scripts/portable.py summarize `
  --run part3/reproduced/final_replay --output part3/reproduced/final_replay_analysis
```

Do not run the historical `--prepare` step or retune after test evaluation. Calibration uses only S101 and its nine corruptions, ten equal condition weights, 64 independent confidence-threshold pairs, 1,344 quality candidates, and per-condition absolute macro-F1 loss ≤0.01 against the same model's Full. A reproduction's new selections do not replace the delivered frozen policies.

Main-test performance covers all 1,097,280 policy-window instances through genuine active-row conditional execution. Separate batch-one timing has observers disabled, one CPU thread, fixed 64 paired source windows, five rounds, and 50 warmups per stage/head and policy (86,400 calls). Enabled quality/statistics/routing work is timed; loading, earlier preprocessing and log serialization are excluded. MACs count actual executed heads; Full skips the first two. P50/P95 are mean round quantiles. Latency varies with hardware/load/power and is not expected to reproduce archived milliseconds. New runs produce manifests, per-window routes/timings, metric CSV/JSON and `COMPLETE.json`, or retain `FAILED.json` if incomplete.

The router never receives class labels, subject IDs, anomaly type/severity or injection masks. Quality and entropy changes are not an isolated causal ablation. Only two held-out participants were studied, input interpolation can erase missingness evidence, and estimated MACs are not measured latency or energy. Group Dropout/Physics Compound models remain supplementary handoff material, not completed joint-controller experiments. See `docs/archive/FINAL_MAIN_RESULTS_REVIEW.md` and [NOTICE.md](NOTICE.md).
