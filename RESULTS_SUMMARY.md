# HOPE-Inspired IDS Result Summary

This repository implements **HOPE-inspired tabular adaptation** for binary intrusion detection. It should not be described as an exact reproduction of Google HOPE / Nested Learning.

## Final Paper-Facing Run

Output folder:

`runs/hope_ids_security_recall90_run`

Command:

```powershell
python train.py `
  --cic-train "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv" `
  --cic-test "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv" `
  --unsw-train "UNSW_NB15_training-set.csv" `
  --unsw-test "UNSW_NB15_testing-set.csv" `
  --output-dir "runs/hope_ids_security_recall90_run" `
  --feature-mode hybrid_summary_numeric `
  --threshold-metric recall_0.90 `
  --calibration temperature `
  --finetune-lr 0.0003 `
  --include-curves `
  --make-plots `
  --cpu
```

## Main Parameters

- Model: HOPE-inspired tabular IDS
- Feature mode: `hybrid_summary_numeric`
- Input features: `124`
- Seed: `42`
- Batch size: `128`
- CIC epochs: `50`
- UNSW adaptation epochs: `10`
- Learning rate: `0.001`
- Fine-tune learning rate: `0.0003`
- Calibration: temperature scaling
- Primary threshold policy: validation-selected `recall_0.90`
- Memory decays: `0.60,0.90,0.98`
- Memory update frequencies: `1,2,8`

## Results

| Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| CIC validation | 0.431 | 0.318 | 0.902 | 0.470 | 0.693 | 0.565 |
| CIC test | 0.463 | 0.369 | 0.685 | 0.480 | 0.518 | 0.522 |
| UNSW zero-shot | 0.305 | 0.100 | 0.003 | 0.005 | 0.640 | 0.742 |
| UNSW adapted | 0.887 | 0.963 | 0.867 | 0.912 | 0.977 | 0.989 |

UNSW adapted confusion matrix:

- True negatives: `17851`
- False positives: `1364`
- False negatives: `5423`
- True positives: `35362`

## Research Interpretation

The results support the Panopticon Protocol argument that static IDS decisions are brittle under distribution shift. The CIC-trained model has weak direct generalization and conservative zero-shot UNSW thresholding is poorly calibrated, even though zero-shot ranking signal remains visible through ROC-AUC and PR-AUC.

After labeled UNSW adaptation, detection becomes strong. This supports the claim that adaptive, memory-informed IDS pipelines are more realistic for continuously changing cyber environments than static train-once detectors.

## Claim Boundary

Use this wording:

> HOPE-inspired tabular adaptation

Do not claim exact HOPE reproduction. This implementation does not include exact Titans/HOPE sequence memory, exact nested optimization, Delta Gradient Descent, M3/Muon, or a fully self-modifying learning module. It implements practical tabular analogues: slow parameters, fast residual memory paths, multi-timescale EMA memories, gated memory fusion, input-conditioned self-modulation, validation-only thresholding, and supervised adaptation under distribution shift.
