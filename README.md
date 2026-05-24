# HOPE-Inspired Tabular IDS

Laptop-ready research code for binary intrusion detection under distribution shift.

This project is designed for the Panopticon Protocol paper narrative:

> Static IDS models can show useful ranking signal, but thresholding and calibration often degrade under dataset shift. A HOPE-inspired multi-timescale adaptive memory model offers a practical way to study robustness and adaptation without claiming exact reproduction of Google's HOPE/Nested Learning implementation.

## Important Claim Boundary

Use the phrase **"HOPE-inspired tabular adaptation"** for this code.

This is **not** an exact HOPE reproduction. The original Nested Learning / HOPE paper is a sequence-model architecture built around self-referential learning modules, continuum memory systems, and nested optimization. This repo implements practical tabular analogues:

- stable MLP parameters as slow memory;
- low-rank residual adapters as fast memory paths;
- EMA hidden-state memories with different decay/update frequencies as a continuum-style memory;
- input-conditioned gates and timescale mixing as self-modulation;
- optional label-free online memory state updates during evaluation;
- optional multi-timescale AdamW-style optimizer as a lightweight nested-optimizer approximation.

It does **not** implement exact self-referential Titans, exact Delta Gradient Descent, exact M3/Muon, or token-level HOPE memory updates.

## Protocol

Binary labels:

- normal/benign = `0`
- attack = `1`

Experiment flow:

1. Split each training file into train/validation before fitting scalers or thresholds.
2. Fit feature scalers/encoders on the train split only.
3. Train on CIC-IDS2018 train split.
4. Tune calibration and threshold on CIC validation only.
5. Test on CIC test file.
6. Zero-shot test on UNSW-NB15 using CIC validation calibration/threshold.
7. Optionally report a label-free zero-shot threshold that matches the CIC validation predicted-positive rate.
8. Adapt on UNSW train split.
9. Tune calibration and threshold on UNSW validation only.
10. Test on UNSW again.

Test labels are not used for training, calibration, threshold tuning, feature selection, model selection, or early stopping.

## Feature Modes

`--feature-mode schema_summary`

Current conservative schema-agnostic row statistics. Strongest for strict cross-schema defensibility, but can be lossy.

`--feature-mode numeric_common`

Manual common flow semantics, such as duration, protocol, packet/byte counts, rates, IAT/jitter, TCP windows, flags, TTL, and connection-count style features where available.

`--feature-mode hybrid_summary_numeric` recommended

Concatenates schema summary, common flow semantics, and stable hashed numeric sketches. This is the default because it preserves more CIC signal while still allowing CIC-to-UNSW transfer.

`--feature-mode raw_numeric_projected`

Combines schema summaries with a fixed hash projection over numeric columns. This can retain more raw signal while avoiding test-fit column selection.

`--feature-mode dataset_specific_with_alignment`

Uses raw numeric columns from the CIC train split and aligns validation/test frames to that train-only schema. This is useful for in-domain CIC diagnostics, but it is less cross-dataset friendly because UNSW may not share the same columns.

`--feature-mode hashed_numeric_sketch`

Uses only the stable numeric hash sketch. This is a compact cross-schema ablation.

## Install

```bash
pip install -r requirements.txt
```

## Recommended Laptop Run

PowerShell:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/hope_ids_hybrid" `
  --feature-mode hybrid_summary_numeric `
  --threshold-metric recall_0.90 `
  --calibration temperature `
  --cpu
```

CMD:

```cmd
python train.py ^
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" ^
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" ^
  --unsw-train "UNSW_NB15_training-set.csv" ^
  --unsw-test "UNSW_NB15_testing-set.csv" ^
  --output-dir "runs/hope_ids_hybrid" ^
  --feature-mode hybrid_summary_numeric ^
  --threshold-metric recall_0.90 ^
  --calibration temperature ^
  --cpu
```

## Faster Sanity Run

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/sanity_hybrid" `
  --epochs 3 `
  --finetune-epochs 2 `
  --max-train-rows 10000 `
  --max-test-rows 5000 `
  --hidden-dim 64 `
  --fast-rank 16 `
  --hash-bins 32 `
  --cpu
```

## Baseline Commands

Run each baseline with the same splits, feature mode, calibration, threshold policy, and output format as the HOPE-inspired model.

Logistic regression:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/baselines/logreg" `
  --model-type logreg `
  --feature-mode hybrid_summary_numeric `
  --cpu
```

ExtraTrees:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/baselines/extratrees" `
  --model-type extratrees `
  --feature-mode hybrid_summary_numeric `
  --baseline-n-estimators 300 `
  --cpu
```

Histogram gradient boosting:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/baselines/histgb" `
  --model-type histgb `
  --feature-mode hybrid_summary_numeric `
  --baseline-max-iter 300 `
  --cpu
```

Simple MLP:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/baselines/mlp" `
  --model-type mlp `
  --feature-mode hybrid_summary_numeric `
  --cpu
```

## Ablation Commands

Full HOPE-inspired model:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/full" `
  --feature-mode hybrid_summary_numeric `
  --cpu
```

No fast memory:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/no_fast_memory" `
  --no-fast-memory `
  --cpu
```

No multi-timescale memory:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/no_multitimescale" `
  --no-multitimescale-memory `
  --cpu
```

No self-modulation:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/no_self_modulation" `
  --no-self-modulation `
  --cpu
```

No calibration:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/no_calibration" `
  --calibration none `
  --cpu
```

Fixed-threshold operating point is always reported via `--threshold-policies fixed_0.5`. To make it the primary protocol, use:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/fixed_threshold_report" `
  --threshold-metric fixed_0.5 `
  --threshold-policies fixed_0.5 `
  --cpu
```

Feature-mode ablation:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/features/raw_numeric_projected" `
  --feature-mode raw_numeric_projected `
  --hash-bins 128 `
  --cpu
```

Adaptation-mode ablations:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/adaptation/fast_memory_only" `
  --finetune-mode fast_memory_only `
  --finetune-lr 0.0003 `
  --cpu
```

Other adaptation modes are `full`, `last_layer_only`, `threshold_only`, and `calibration_only`.

Simple MLP baseline:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/ablations/mlp_baseline" `
  --model-type mlp `
  --cpu
```

Optional label-free online memory update during evaluation:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/online_memory_eval" `
  --eval-memory-update `
  --cpu
```

Treat online-memory results as a separate transductive/streaming setting, not the primary conservative zero-shot score.

## Multi-Seed Runs

Top-tier claims should use stability across seeds, not a single lucky run.

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/multiseed/hope_hybrid" `
  --seeds 1 2 3 4 5 `
  --feature-mode hybrid_summary_numeric `
  --finetune-lr 0.0003 `
  --cpu
```

This writes one folder per seed plus:

- `all_seed_metrics.csv`
- `mean_std_summary.csv`
- `mean_std_summary.json`

## Key Options

- `--threshold-metric recall_0.90|recall_0.80|f1|mcc|balanced_accuracy|youden|fixed_0.5`
- `--threshold-policies mcc f1 balanced_accuracy youden fixed_0.5`
- `--recall-targets 0.80,0.90` to add validation-selected fixed-recall operating points
- `--calibration temperature|none`
- `--feature-mode schema_summary|numeric_common|hybrid_summary_numeric|raw_numeric_projected|dataset_specific_with_alignment|hashed_numeric_sketch`
- `--hash-bins 64`
- `--model-type hope|mlp|logreg|extratrees|histgb`
- `--seeds 1 2 3 4 5` for multi-seed mean/std summaries
- `--finetune-lr 0.0003`
- `--finetune-mode full|fast_memory_only|last_layer_only|threshold_only|calibration_only`
- `--freeze-backbone-epochs 2`
- `--early-stopping-min-delta 0.001`
- `--grad-clip-norm 5.0`
- `--label-smoothing 0.02`
- `--optimizer adamw|multi_timescale_adamw`
- `--memory-decays 0.60,0.90,0.98`
- `--memory-update-freqs 1,2,8`
- `--include-curves` to save downsampled PR curves
- `--make-plots` to generate optional PNG figures if matplotlib is installed

Default thresholding uses a validation-selected 0.90 recall operating point because this IDS setting should avoid silently collapsing to near-zero attack predictions. MCC, F1, balanced accuracy, Youden, fixed-threshold, and fixed-recall operating points are still exported for paper tables. Ranking metrics are always reported separately from thresholded metrics.

## Outputs

Each run writes:

- `config.json`
- `runtime_metadata.json`
- `architecture_mapping.json`
- `dataset_summary.json`
- `feature_info.json`
- `feature_summary.json`
- `feature_drift.json`
- `no_leakage_audit.json`
- `history_cic.json`
- `history_unsw_finetune.json`
- `threshold_diagnostics_cic.json`
- `threshold_diagnostics_unsw_finetune.json`
- `report_cic_val.json`
- `report_cic.json`
- `report_unsw_zero_shot.json`
- `report_unsw_val_finetuned.json`
- `report_unsw_finetuned.json`
- `metrics_summary.csv`
- `metrics_summary.json`
- `baseline_summary.csv` for sklearn/MLP baseline runs
- `ablation_summary.csv` for HOPE-style runs
- `*_confusion_matrix.csv`
- `*_probability_histogram.csv`
- `*_calibration_curve.csv`
- `*_operating_points.csv`
- model checkpoints

Reports include:

- accuracy
- precision
- recall
- F1
- ROC-AUC
- PR-AUC
- balanced accuracy
- MCC
- confusion matrix
- prediction distribution
- threshold used
- validation-only operating point diagnostics
- probability histograms
- calibration reliability bins
- calibration temperature and calibration metrics
- collapse detection
- ranking metrics separate from thresholded metrics

## No-Leakage Protocol

The current protocol is designed so that:

- feature scalers and aligned-column schemas are fit on the train split only;
- CIC calibration and CIC threshold selection use CIC validation only;
- CIC test labels are used only for final reporting;
- zero-shot UNSW uses CIC validation thresholds, or a label-free target-positive-rate threshold;
- UNSW adaptation trains only on UNSW train;
- UNSW adaptation calibration and threshold selection use UNSW validation only;
- UNSW test labels are used only for final reporting;
- early stopping uses validation metrics only;
- the best validation checkpoint is restored before test reporting.

The run writes `no_leakage_audit.json` so this protocol is explicit in each result folder.

## Interpretation for the Paper

Use CIC test as primary in-domain validation. Use UNSW zero-shot as the distribution-shift stress test. A zero-shot collapse or calibration failure should not be hidden; it supports the Panopticon Protocol argument that static IDS decisions can fail under changing environments.

The UNSW fine-tuned result should be interpreted as adaptive recovery: the model receives labeled UNSW training data, retunes calibration/threshold on UNSW validation only, and is then evaluated on UNSW test. Improvements after fine-tuning support the claim that adaptive, continuously verified IDS systems are more defensible than static deployment.

Ablations should be reported as evidence, not decoration. If full HOPE-inspired memory beats the MLP and component ablations on transfer/adaptation metrics, it strengthens the adaptive-memory argument. If an ablation wins on some metric, report it honestly and discuss the tradeoff between ranking, calibration, recall, and false positives.

## Safe Claims

Safe:

- "This is a HOPE-inspired tabular adaptation model, not an exact HOPE reproduction."
- "The protocol evaluates static zero-shot transfer separately from labeled adaptation."
- "Validation-only threshold and calibration choices are reported with multiple operating points."
- "Adaptive fine-tuning can be evaluated against baselines and component ablations under the same split protocol."

Unsafe unless future evidence supports it:

- "The model is a faithful implementation of Google HOPE/Nested Learning."
- "The IDS is universal across all enterprise networks without adaptation."
- "UNSW fine-tuned test results prove zero-shot robustness."
- "A single seed is sufficient evidence for a top-tier claim."

## Limitations

- CIC and UNSW have different schemas and attack distributions, so zero-shot transfer is intentionally difficult.
- `dataset_specific_with_alignment` may improve in-domain CIC but can weaken cross-dataset transfer.
- Label-free target-positive-rate thresholding is diagnostic, not a replacement for validated deployment calibration.
- Sklearn adaptation baselines retrain on UNSW train rather than warm-starting from CIC.
- Online memory updates during evaluation are a separate streaming setting and should not be mixed with conservative zero-shot results.

## Top-Tier Checklist

Before making a strong paper claim, answer these from the generated summaries:

- Is the CIC test failure fixed under validation-only thresholding?
- Do logistic regression, ExtraTrees, HistGradientBoosting, and MLP baselines exist?
- Does the full HOPE-inspired model beat those baselines on the metrics tied to the claim?
- Do `--no-fast-memory`, `--no-multitimescale-memory`, and `--no-self-modulation` ablations show each component helps?
- Are results stable in `mean_std_summary.csv` across at least five seeds?
- Do train/validation curves and overfitting reports show controlled adaptation?
- Are zero-shot and fine-tuned results interpreted separately?
- Are claims limited to what the evidence supports?

## Recommended Experiment Sequence

1. Run one tiny smoke test after code changes.
2. Run full baselines with `hybrid_summary_numeric`.
3. Run feature-mode ablations for `hybrid_summary_numeric`, `raw_numeric_projected`, and `dataset_specific_with_alignment`.
4. Run HOPE component ablations.
5. Run adaptation-mode ablations.
6. Run the best defensible configurations across five seeds.
7. Only then decide the paper claim.
