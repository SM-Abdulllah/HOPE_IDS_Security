import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hope_ids.baselines import (
    SKLEARN_MODEL_TYPES,
    build_sklearn_baseline,
    fit_sklearn_baseline,
    predict_sklearn_proba,
    save_sklearn_model,
)
from hope_ids.config import TrainConfig
from hope_ids.data import (
    FEATURE_MODES,
    build_feature_bundle,
    build_feature_info,
    class_balance_info,
    feature_drift_report,
    find_existing_path,
    load_cic,
    load_unsw,
    make_loader,
    stratified_dataframe_train_val_split,
    summarize_feature_matrix,
    transform_features,
)
from hope_ids.model import HopeTabularNet, MLPBaseline
from hope_ids.plots import make_basic_plots
from hope_ids.trainer import (
    apply_temperature_to_probabilities,
    collect_predictions,
    detailed_report_from_predictions,
    evaluate_operating_points,
    find_best_threshold,
    fit_temperature_from_arrays,
    fit_temperature_from_validation,
    threshold_from_target_positive_rate,
    threshold_policy_diagnostics,
    train_loop,
)
from hope_ids.utils import compute_pos_weight, runtime_metadata, save_json, set_seed


TORCH_MODEL_TYPES = {"hope", "mlp"}
MODEL_TYPES = sorted(TORCH_MODEL_TYPES | SKLEARN_MODEL_TYPES)


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in value.split(",") if x.strip())


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in value.split(",") if x.strip())


def _namespace_with(args: argparse.Namespace, **updates) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HOPE-inspired tabular IDS training")

    p.add_argument("--cic-train", type=str, required=True, help="Path to CIC training CSV")
    p.add_argument("--cic-test", type=str, required=True, help="Path to CIC test CSV")
    p.add_argument("--unsw-train", type=str, required=True, help="Path to UNSW training CSV")
    p.add_argument("--unsw-test", type=str, required=True, help="Path to UNSW test CSV")
    p.add_argument("--output-dir", type=str, default="runs/hope_ids_laptop")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Run multiple seeds into output-dir/seed_<N>")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--finetune-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--early-stopping-patience", type=int, default=10)
    p.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    p.add_argument("--scheduler-patience", type=int, default=4)
    p.add_argument("--scheduler-factor", type=float, default=0.5)
    p.add_argument("--grad-clip-norm", type=float, default=5.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--fast-rank", type=int, default=32)
    p.add_argument("--val-size", type=float, default=0.2, help="Validation fraction from each train split")
    p.add_argument("--max-train-rows", type=int, default=120000)
    p.add_argument("--max-test-rows", type=int, default=60000)
    p.add_argument("--cpu", action="store_true")

    p.add_argument(
        "--feature-mode",
        choices=FEATURE_MODES,
        default="hybrid_summary_numeric",
        help="Feature representation. Use ablations to show whether cross-schema or dataset-specific features help.",
    )
    p.add_argument("--hash-bins", type=int, default=64, help="Hash/projected numeric bins for relevant feature modes")
    p.add_argument("--model-type", choices=MODEL_TYPES, default="hope")
    p.add_argument("--baseline-n-estimators", type=int, default=200)
    p.add_argument("--baseline-max-iter", type=int, default=300)

    p.add_argument("--memory-decays", type=_parse_float_tuple, default=(0.60, 0.90, 0.98))
    p.add_argument("--memory-update-freqs", type=_parse_int_tuple, default=(1, 2, 8))
    p.add_argument("--no-fast-memory", action="store_true", help="Ablation: remove low-rank fast memory adapters")
    p.add_argument("--no-multitimescale-memory", action="store_true", help="Ablation: use one memory timescale")
    p.add_argument("--no-self-modulation", action="store_true", help="Ablation: replace input-conditioned gates")
    p.add_argument("--freeze-memory-updates", action="store_true", help="Disable EMA memory state updates")
    p.add_argument("--eval-memory-update", action="store_true", help="Use label-free online memory updates at eval time")

    p.add_argument("--calibration", choices=["temperature", "none"], default="temperature")
    p.add_argument(
        "--threshold-metric",
        choices=["mcc", "f1", "balanced_accuracy", "youden", "fixed_0.5", "recall_0.80", "recall_0.90"],
        default="recall_0.90",
        help="Validation metric used for primary threshold selection and early stopping",
    )
    p.add_argument(
        "--threshold-policies",
        nargs="+",
        default=["mcc", "f1", "balanced_accuracy", "youden", "fixed_0.5"],
        help="Validation-only operating points to report on val/test",
    )
    p.add_argument("--recall-targets", type=_parse_float_tuple, default=(0.80, 0.90))
    p.add_argument("--min-threshold-positive-rate", type=float, default=0.01)
    p.add_argument("--max-threshold-positive-rate", type=float, default=0.99)

    p.add_argument("--optimizer", choices=["adamw", "multi_timescale_adamw"], default="adamw")
    p.add_argument("--slow-momentum-beta", type=float, default=0.995)
    p.add_argument("--slow-momentum-weight", type=float, default=0.20)
    p.add_argument("--slow-momentum-update-freq", type=int, default=8)

    p.add_argument(
        "--finetune-mode",
        choices=["full", "fast_memory_only", "last_layer_only", "threshold_only", "calibration_only"],
        default="full",
        help="Adaptation protocol for UNSW after CIC training",
    )
    p.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=0,
        help="For full fine-tuning, train fast/adaptation modules first for N epochs, then unfreeze all",
    )
    p.add_argument("--include-curves", action="store_true", help="Include downsampled PR curves in JSON reports")
    p.add_argument("--max-curve-points", type=int, default=512)
    p.add_argument("--make-plots", action="store_true", help="Generate optional PNG figures if matplotlib is installed")
    return p


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        finetune_epochs=args.finetune_epochs,
        lr=args.lr,
        finetune_lr=args.finetune_lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        grad_clip_norm=args.grad_clip_norm,
        label_smoothing=args.label_smoothing,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        fast_rank=args.fast_rank,
        model_type=args.model_type,
        feature_mode=args.feature_mode,
        hash_bins=args.hash_bins,
        val_size=args.val_size,
        memory_decays=args.memory_decays,
        memory_update_freqs=args.memory_update_freqs,
        use_fast_memory=not args.no_fast_memory,
        use_multitimescale_memory=not args.no_multitimescale_memory,
        use_self_modulation=not args.no_self_modulation,
        enable_memory_updates=not args.freeze_memory_updates,
        eval_memory_update=args.eval_memory_update,
        calibration=args.calibration,
        threshold_metric=args.threshold_metric,
        threshold_policies=tuple(args.threshold_policies),
        recall_targets=args.recall_targets,
        min_threshold_positive_rate=args.min_threshold_positive_rate,
        max_threshold_positive_rate=args.max_threshold_positive_rate,
        optimizer=args.optimizer,
        slow_momentum_beta=args.slow_momentum_beta,
        slow_momentum_weight=args.slow_momentum_weight,
        slow_momentum_update_freq=args.slow_momentum_update_freq,
        include_curves=args.include_curves,
        max_curve_points=args.max_curve_points,
        finetune_mode=args.finetune_mode,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        baseline_n_estimators=args.baseline_n_estimators,
        baseline_max_iter=args.baseline_max_iter,
        make_plots=args.make_plots,
        max_train_rows=args.max_train_rows,
        max_test_rows=args.max_test_rows,
        device="cuda" if torch.cuda.is_available() and not args.cpu else "cpu",
    )


def build_model(cfg: TrainConfig, input_dim: int) -> torch.nn.Module:
    if cfg.model_type == "mlp":
        return MLPBaseline(input_dim=input_dim, hidden_dim=cfg.hidden_dim, depth=cfg.depth, dropout=cfg.dropout)
    if cfg.model_type != "hope":
        raise ValueError(f"Unsupported torch model_type: {cfg.model_type}")
    return HopeTabularNet(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        depth=cfg.depth,
        dropout=cfg.dropout,
        fast_rank=cfg.fast_rank,
        memory_decays=cfg.memory_decays,
        memory_update_freqs=cfg.memory_update_freqs,
        use_fast_memory=cfg.use_fast_memory,
        use_multitimescale_memory=cfg.use_multitimescale_memory,
        use_self_modulation=cfg.use_self_modulation,
        enable_memory_updates=cfg.enable_memory_updates,
    )


def architecture_mapping(cfg: TrainConfig) -> dict:
    return {
        "claim_language": "HOPE-inspired tabular adaptation, not an exact HOPE reproduction",
        "model_type": cfg.model_type,
        "implemented_mapping": {
            "slow_memory_path": "Stable MLP/input/head weights trained by supervised BCE on CIC and adapted on UNSW.",
            "medium_fast_memory_paths": "Low-rank residual adapters conditioned on EMA memories at configurable timescales.",
            "continuum_memory": "Multiple EMA hidden-state memories with distinct decay constants and update frequencies.",
            "gated_adaptation": "Input-conditioned gates control each memory path when self-modulation is enabled.",
            "self_modulation": "Input plus current memory state predicts timescale fusion and adaptive residual step size.",
            "online_adaptation": "Optional label-free evaluation memory updates are available and marked in reports.",
            "nested_optimizer_approximation": "Optional multi_timescale_adamw adds a slow gradient-memory term.",
        },
        "explicit_approximations": [
            "No exact self-referential Titans inner loop is implemented.",
            "No exact Delta Gradient Descent or Muon/M3 optimizer is reproduced.",
            "Memory state updates are EMA summaries over tabular batches, not sequence-token parameter updates.",
            "Evaluation-time online updates are label-free and disabled by default for conservative reporting.",
        ],
        "baselines": sorted(SKLEARN_MODEL_TYPES | {"mlp"}),
        "ablation_switches": {
            "no_fast_memory": not cfg.use_fast_memory,
            "no_multitimescale_memory": not cfg.use_multitimescale_memory,
            "no_self_modulation": not cfg.use_self_modulation,
            "mlp_baseline": cfg.model_type == "mlp",
            "sklearn_baseline": cfg.model_type in SKLEARN_MODEL_TYPES,
        },
    }


def select_threshold_and_diagnostics(
    y_val: np.ndarray,
    p_val: np.ndarray,
    cfg: TrainConfig,
    phase_name: str,
) -> tuple[float, dict, dict]:
    tuned = find_best_threshold(
        y_val,
        p_val,
        metric=cfg.threshold_metric,
        min_positive_rate=cfg.min_threshold_positive_rate,
        max_positive_rate=cfg.max_threshold_positive_rate,
    )
    diagnostics = threshold_policy_diagnostics(
        y_val,
        p_val,
        policies=cfg.threshold_policies,
        recall_targets=cfg.recall_targets,
        min_positive_rate=cfg.min_threshold_positive_rate,
        max_positive_rate=cfg.max_threshold_positive_rate,
    )
    print(
        f"[Threshold] {phase_name}: metric={cfg.threshold_metric} "
        f"threshold={tuned['threshold']:.4f} score={tuned['score']:.4f} "
        f"pred_pos_rate={tuned['predicted_positive_rate']:.4f}"
    )
    return float(tuned["threshold"]), tuned, diagnostics


def annotate_report(
    report: dict,
    calibration: dict,
    threshold_selection: dict,
    threshold_source: str,
    operating_point_diagnostics: dict | None = None,
) -> dict:
    report["calibration"] = calibration
    report["threshold_selection"] = {**threshold_selection, "threshold_source": threshold_source}
    if operating_point_diagnostics is not None:
        report["operating_point_selection"] = operating_point_diagnostics
    return report


def report_from_probs(
    y_true: np.ndarray,
    p_prob: np.ndarray,
    threshold: float,
    temperature: float,
    cfg: TrainConfig,
    calibration: dict,
    threshold_selection: dict,
    threshold_source: str,
    operating_point_diagnostics: dict | None = None,
    update_memory: bool = False,
) -> dict:
    report = detailed_report_from_predictions(
        y_true,
        p_prob,
        threshold=threshold,
        temperature=temperature,
        include_curve=cfg.include_curves,
        max_curve_points=cfg.max_curve_points,
        update_memory=update_memory,
    )
    if operating_point_diagnostics is not None:
        report["operating_point_reports"] = evaluate_operating_points(y_true, p_prob, operating_point_diagnostics)
    return annotate_report(report, calibration, threshold_selection, threshold_source, operating_point_diagnostics)


def write_report_artifacts(out_dir: Path, name: str, report: dict) -> None:
    labels = report.get("confusion_matrix_labels", ["normal_or_benign", "attack"])
    if "confusion_matrix" in report:
        pd.DataFrame(report["confusion_matrix"], index=labels, columns=labels).to_csv(
            out_dir / f"{name}_confusion_matrix.csv"
        )
    if "probability_histogram" in report:
        pd.DataFrame(report["probability_histogram"]).to_csv(out_dir / f"{name}_probability_histogram.csv", index=False)
    if "calibration_curve" in report:
        pd.DataFrame(report["calibration_curve"]).to_csv(out_dir / f"{name}_calibration_curve.csv", index=False)
    if "operating_point_reports" in report:
        rows = []
        for point in report["operating_point_reports"]:
            row = {
                "name": point["name"],
                "threshold": point["threshold"],
                "selection_source": point["selection_source"],
                "predicted_positive_rate": point["predicted_positive_rate"],
            }
            row.update(point["metrics"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / f"{name}_operating_points.csv", index=False)


def write_metrics_summary(out_dir: Path, reports: dict[str, dict]) -> None:
    rows = []
    for name, report in reports.items():
        metrics = report.get("metrics", {})
        ranking = report.get("ranking_metrics", {})
        distribution = report.get("prediction_distribution", {})
        rows.append(
            {
                "report": name,
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "mcc": metrics.get("mcc"),
                "roc_auc": ranking.get("roc_auc"),
                "pr_auc": ranking.get("pr_auc"),
                "threshold": report.get("threshold"),
                "temperature": report.get("temperature"),
                "predicted_positive_rate": distribution.get("positive_rate"),
                "prediction_collapse": report.get("prediction_collapse"),
                "online_memory_update_used": report.get("online_memory_update_used"),
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / "metrics_summary.csv", index=False)
    save_json(rows, out_dir / "metrics_summary.json")


def write_suite_summary(out_dir: Path, kind: str, reports: dict[str, dict]) -> None:
    rows = []
    for report_name, report in reports.items():
        row = {"run_kind": kind, "report": report_name}
        row.update(report.get("metrics", {}))
        row.update({f"ranking_{k}": v for k, v in report.get("ranking_metrics", {}).items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / f"{kind}_summary.csv", index=False)


def set_trainable_mode(model: torch.nn.Module, mode: str) -> dict:
    for _, param in model.named_parameters():
        param.requires_grad = mode == "full"
    if mode == "last_layer_only":
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("head.")
    elif mode == "fast_memory_only":
        train_tokens = ("fast_down", "fast_up", "gates", "adaptive_step", "timescale_mixer", "static_timescale_logits")
        for name, param in model.named_parameters():
            param.requires_grad = any(token in name for token in train_tokens)
    elif mode == "full":
        for _, param in model.named_parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unsupported trainable mode: {mode}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[Trainable] mode={mode} trainable_params={trainable} total_params={total}")
    return {"mode": mode, "trainable_params": int(trainable), "total_params": int(total)}


def build_prepared_data(args: argparse.Namespace, cfg: TrainConfig, out_dir: Path) -> dict:
    cic_train_path = find_existing_path(args.cic_train)
    cic_test_path = find_existing_path(args.cic_test)
    unsw_train_path = find_existing_path(args.unsw_train)
    unsw_test_path = find_existing_path(args.unsw_test)

    X_cic_train_df, y_cic_train, X_cic_test_df, y_cic_test = load_cic(
        cic_train_path,
        cic_test_path,
        train_rows=cfg.max_train_rows,
        test_rows=cfg.max_test_rows,
        seed=cfg.seed,
    )
    X_unsw_train_df, y_unsw_train, X_unsw_test_df, y_unsw_test = load_unsw(
        unsw_train_path,
        unsw_test_path,
        train_rows=cfg.max_train_rows,
        test_rows=cfg.max_test_rows,
        seed=cfg.seed,
    )

    X_cic_train_main_df, X_cic_val_df, y_cic_train_main, y_cic_val = stratified_dataframe_train_val_split(
        X_cic_train_df, y_cic_train, val_size=cfg.val_size, seed=cfg.seed
    )
    X_unsw_train_main_df, X_unsw_val_df, y_unsw_train_main, y_unsw_val = stratified_dataframe_train_val_split(
        X_unsw_train_df, y_unsw_train, val_size=cfg.val_size, seed=cfg.seed
    )

    X_cic_train_main, feature_bundle = build_feature_bundle(
        X_cic_train_main_df,
        feature_mode=cfg.feature_mode,
        hash_bins=cfg.hash_bins,
    )
    X_cic_val = transform_features(feature_bundle, X_cic_val_df)
    X_cic_test = transform_features(feature_bundle, X_cic_test_df)
    X_cic_train_full = transform_features(feature_bundle, X_cic_train_df)
    X_unsw_train_main = transform_features(feature_bundle, X_unsw_train_main_df)
    X_unsw_val = transform_features(feature_bundle, X_unsw_val_df)
    X_unsw_test = transform_features(feature_bundle, X_unsw_test_df)
    X_unsw_train_full = transform_features(feature_bundle, X_unsw_train_df)

    for name, y_arr in [
        ("cic_train_full", y_cic_train),
        ("cic_train", y_cic_train_main),
        ("cic_val", y_cic_val),
        ("cic_test", y_cic_test),
        ("unsw_train", y_unsw_train_main),
        ("unsw_val", y_unsw_val),
        ("unsw_test", y_unsw_test),
    ]:
        vals, counts = np.unique(y_arr.astype(np.int32), return_counts=True)
        print(f"[LabelCheck] {name} unique labels: {vals.tolist()} counts: {counts.tolist()}")

    dataset_summary = {
        "row_limits": {
            "max_train_rows": cfg.max_train_rows,
            "max_test_rows": cfg.max_test_rows,
            "val_size": cfg.val_size,
        },
        "splits": [
            class_balance_info(y_cic_train_main, "cic_train"),
            class_balance_info(y_cic_val, "cic_val"),
            class_balance_info(y_cic_test, "cic_test"),
            class_balance_info(y_unsw_train_main, "unsw_train"),
            class_balance_info(y_unsw_val, "unsw_val"),
            class_balance_info(y_unsw_test, "unsw_test"),
        ],
    }
    save_json(dataset_summary, out_dir / "dataset_summary.json")
    save_json(build_feature_info(X_cic_train_main_df, X_unsw_train_main_df, feature_bundle), out_dir / "feature_info.json")

    feature_summary = {
        "cic_train_scaled": summarize_feature_matrix(
            X_cic_train_main, y_cic_train_main, feature_bundle.feature_names, dataset_name="cic_train_scaled"
        ),
        "cic_val_scaled": summarize_feature_matrix(
            X_cic_val, y_cic_val, feature_bundle.feature_names, dataset_name="cic_val_scaled"
        ),
        "cic_test_scaled": summarize_feature_matrix(
            X_cic_test, y_cic_test, feature_bundle.feature_names, dataset_name="cic_test_scaled"
        ),
        "unsw_train_scaled": summarize_feature_matrix(
            X_unsw_train_main, y_unsw_train_main, feature_bundle.feature_names, dataset_name="unsw_train_scaled"
        ),
        "unsw_val_scaled": summarize_feature_matrix(
            X_unsw_val, y_unsw_val, feature_bundle.feature_names, dataset_name="unsw_val_scaled"
        ),
        "unsw_test_scaled": summarize_feature_matrix(
            X_unsw_test, y_unsw_test, feature_bundle.feature_names, dataset_name="unsw_test_scaled"
        ),
    }
    save_json(feature_summary, out_dir / "feature_summary.json")
    save_json(
        {
            "cic_train_to_cic_val": feature_drift_report(
                X_cic_train_main, X_cic_val, feature_bundle.feature_names, "cic_train", "cic_val"
            ),
            "cic_train_to_cic_test": feature_drift_report(
                X_cic_train_main, X_cic_test, feature_bundle.feature_names, "cic_train", "cic_test"
            ),
            "cic_train_to_unsw_train": feature_drift_report(
                X_cic_train_main, X_unsw_train_main, feature_bundle.feature_names, "cic_train", "unsw_train"
            ),
            "cic_train_to_unsw_test": feature_drift_report(
                X_cic_train_main, X_unsw_test, feature_bundle.feature_names, "cic_train", "unsw_test"
            ),
        },
        out_dir / "feature_drift.json",
    )

    save_json(
        {
            "test_label_use": "reporting_metrics_only",
            "feature_bundle_fit": "cic_train_split_only",
            "cic_threshold_selection": "cic_validation_only",
            "cic_calibration_selection": "cic_validation_only",
            "zero_shot_threshold_selection": "cic_validation_or_label_free_target_positive_rate_only",
            "unsw_adaptation_threshold_selection": "unsw_validation_only",
            "unsw_adaptation_calibration_selection": "unsw_validation_only",
            "known_fixed_issue": "previous versions fit preprocessing on full CIC train before validation split",
        },
        out_dir / "no_leakage_audit.json",
    )

    print(f"[Features] mode={cfg.feature_mode} input_dim={X_cic_train_main.shape[1]} hash_bins={feature_bundle.hash_bins}")
    return {
        "feature_bundle": feature_bundle,
        "X_cic_train_full": X_cic_train_full,
        "X_cic_train": X_cic_train_main,
        "X_cic_val": X_cic_val,
        "X_cic_test": X_cic_test,
        "y_cic_train_full": y_cic_train,
        "y_cic_train": y_cic_train_main,
        "y_cic_val": y_cic_val,
        "y_cic_test": y_cic_test,
        "X_unsw_train_full": X_unsw_train_full,
        "X_unsw_train": X_unsw_train_main,
        "X_unsw_val": X_unsw_val,
        "X_unsw_test": X_unsw_test,
        "y_unsw_train_full": y_unsw_train,
        "y_unsw_train": y_unsw_train_main,
        "y_unsw_val": y_unsw_val,
        "y_unsw_test": y_unsw_test,
    }


def run_torch_protocol(cfg: TrainConfig, data: dict, out_dir: Path) -> dict[str, dict]:
    cic_train_loader = make_loader(data["X_cic_train"], data["y_cic_train"], cfg.batch_size, shuffle=True)
    cic_val_loader = make_loader(data["X_cic_val"], data["y_cic_val"], cfg.batch_size, shuffle=False)
    cic_test_loader = make_loader(data["X_cic_test"], data["y_cic_test"], cfg.batch_size, shuffle=False)
    unsw_train_loader = make_loader(data["X_unsw_train"], data["y_unsw_train"], cfg.batch_size, shuffle=True)
    unsw_val_loader = make_loader(data["X_unsw_val"], data["y_unsw_val"], cfg.batch_size, shuffle=False)
    unsw_test_loader = make_loader(data["X_unsw_test"], data["y_unsw_test"], cfg.batch_size, shuffle=False)

    model = build_model(cfg, input_dim=data["X_cic_train"].shape[1]).to(cfg.device)

    print("\n=== Phase 1: Train on CIC-IDS2018 (primary validation) ===")
    cfg.positive_class_weight = compute_pos_weight(data["y_cic_train"])
    print(f"[Loss] CIC pos_weight={cfg.positive_class_weight:.4f}")
    history = train_loop(model, cic_train_loader, cic_val_loader, cfg, epochs=cfg.epochs)
    cic_calibration = fit_temperature_from_validation(model, cic_val_loader, cfg.device, method=cfg.calibration)
    cic_temperature = float(cic_calibration.get("temperature", 1.0))
    y_cic_val, p_cic_val = collect_predictions(model, cic_val_loader, cfg.device, temperature=cic_temperature)
    cic_threshold, cic_threshold_selection, cic_threshold_diagnostics = select_threshold_and_diagnostics(
        y_cic_val, p_cic_val, cfg, phase_name="CIC validation"
    )
    history["calibration"] = cic_calibration
    history["final_threshold_selection"] = cic_threshold_selection
    history["threshold_diagnostics"] = cic_threshold_diagnostics
    save_json(history, out_dir / "history_cic.json")
    save_json(cic_threshold_diagnostics, out_dir / "threshold_diagnostics_cic.json")

    y_cic_test, p_cic_test = collect_predictions(
        model, cic_test_loader, cfg.device, temperature=cic_temperature, update_memory=cfg.eval_memory_update
    )
    cic_val_report = report_from_probs(
        y_cic_val,
        p_cic_val,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
    )
    cic_report = report_from_probs(
        y_cic_test,
        p_cic_test,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
        update_memory=cfg.eval_memory_update,
    )
    save_json(cic_val_report, out_dir / "report_cic_val.json")
    save_json(cic_report, out_dir / "report_cic.json")
    write_report_artifacts(out_dir, "cic_val", cic_val_report)
    write_report_artifacts(out_dir, "cic", cic_report)
    torch.save(model.state_dict(), out_dir / "model_after_cic.pt")

    print("\n=== Phase 2A: Zero-shot transfer to UNSW-NB15 (stress test) ===")
    y_unsw_test, p_unsw_zero = collect_predictions(
        model, unsw_test_loader, cfg.device, temperature=cic_temperature, update_memory=cfg.eval_memory_update
    )
    unsw_zero_shot = report_from_probs(
        y_unsw_test,
        p_unsw_zero,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
        update_memory=cfg.eval_memory_update,
    )
    cic_val_target_positive_rate = float((p_cic_val >= cic_threshold).mean())
    unsw_alt_threshold = threshold_from_target_positive_rate(
        p_unsw_zero,
        target_positive_rate=cic_val_target_positive_rate,
    )
    unsw_zero_shot["analysis"] = {
        "note": (
            "Primary zero-shot threshold comes from CIC validation. The alternative threshold is label-free "
            "and selected to match CIC validation predicted positive rate; UNSW test labels are not used."
        ),
        "cic_validation_threshold": float(cic_threshold),
        "cic_validation_temperature": float(cic_temperature),
        "cic_validation_predicted_positive_rate": cic_val_target_positive_rate,
        "unsw_alternative_threshold_label_free": float(unsw_alt_threshold),
        "unsw_alternative_report": detailed_report_from_predictions(
            y_unsw_test,
            p_unsw_zero,
            threshold=unsw_alt_threshold,
            temperature=cic_temperature,
            include_curve=False,
            max_curve_points=cfg.max_curve_points,
            update_memory=cfg.eval_memory_update,
        ),
    }
    save_json(unsw_zero_shot, out_dir / "report_unsw_zero_shot.json")
    write_report_artifacts(out_dir, "unsw_zero_shot", unsw_zero_shot)

    print("\n=== Phase 2B: Adaptation on UNSW-NB15 ===")
    finetune_history: dict[str, object] = {"adaptation_mode": cfg.finetune_mode}
    original_lr = cfg.lr
    cfg.lr = cfg.finetune_lr if cfg.finetune_lr is not None else cfg.lr * 0.3
    cfg.positive_class_weight = compute_pos_weight(data["y_unsw_train"])
    if cfg.finetune_mode in {"threshold_only", "calibration_only"}:
        print(f"[Adaptation] Skipping parameter updates for {cfg.finetune_mode}.")
    else:
        if cfg.finetune_mode in {"last_layer_only", "fast_memory_only"}:
            finetune_history["trainable"] = set_trainable_mode(model, cfg.finetune_mode)
            finetune_history["main"] = train_loop(model, unsw_train_loader, unsw_val_loader, cfg, epochs=cfg.finetune_epochs)
        elif cfg.freeze_backbone_epochs > 0:
            first_epochs = min(cfg.freeze_backbone_epochs, cfg.finetune_epochs)
            finetune_history["warmup_trainable"] = set_trainable_mode(model, "fast_memory_only")
            finetune_history["warmup"] = train_loop(model, unsw_train_loader, unsw_val_loader, cfg, epochs=first_epochs)
            remaining = max(cfg.finetune_epochs - first_epochs, 0)
            if remaining > 0:
                finetune_history["main_trainable"] = set_trainable_mode(model, "full")
                finetune_history["main"] = train_loop(model, unsw_train_loader, unsw_val_loader, cfg, epochs=remaining)
        else:
            finetune_history["trainable"] = set_trainable_mode(model, "full")
            finetune_history["main"] = train_loop(model, unsw_train_loader, unsw_val_loader, cfg, epochs=cfg.finetune_epochs)
    cfg.lr = original_lr

    if cfg.finetune_mode == "threshold_only":
        unsw_calibration = {"method": "none", "temperature": cic_temperature, "adaptation_mode": "threshold_only"}
        unsw_temperature = cic_temperature
    else:
        unsw_calibration = fit_temperature_from_validation(model, unsw_val_loader, cfg.device, method=cfg.calibration)
        unsw_temperature = float(unsw_calibration.get("temperature", 1.0))

    y_unsw_val, p_unsw_val = collect_predictions(model, unsw_val_loader, cfg.device, temperature=unsw_temperature)
    if cfg.finetune_mode == "calibration_only":
        unsw_threshold = cic_threshold
        unsw_threshold_selection = {
            **cic_threshold_selection,
            "threshold": float(cic_threshold),
            "metric": "cic_threshold_reused",
            "score": 0.0,
        }
        unsw_threshold_diagnostics = threshold_policy_diagnostics(
            y_unsw_val,
            p_unsw_val,
            policies=cfg.threshold_policies,
            recall_targets=cfg.recall_targets,
            min_positive_rate=cfg.min_threshold_positive_rate,
            max_positive_rate=cfg.max_threshold_positive_rate,
        )
    else:
        unsw_threshold, unsw_threshold_selection, unsw_threshold_diagnostics = select_threshold_and_diagnostics(
            y_unsw_val, p_unsw_val, cfg, phase_name="UNSW validation after adaptation"
        )
    finetune_history["calibration"] = unsw_calibration
    finetune_history["final_threshold_selection"] = unsw_threshold_selection
    finetune_history["threshold_diagnostics"] = unsw_threshold_diagnostics

    y_unsw_test, p_unsw_adapted = collect_predictions(
        model, unsw_test_loader, cfg.device, temperature=unsw_temperature, update_memory=cfg.eval_memory_update
    )
    unsw_val_report = report_from_probs(
        y_unsw_val,
        p_unsw_val,
        unsw_threshold,
        unsw_temperature,
        cfg,
        unsw_calibration,
        unsw_threshold_selection,
        "unsw_validation_after_adaptation",
        unsw_threshold_diagnostics,
    )
    unsw_finetuned = report_from_probs(
        y_unsw_test,
        p_unsw_adapted,
        unsw_threshold,
        unsw_temperature,
        cfg,
        unsw_calibration,
        unsw_threshold_selection,
        "unsw_validation_after_adaptation",
        unsw_threshold_diagnostics,
        update_memory=cfg.eval_memory_update,
    )
    save_json(finetune_history, out_dir / "history_unsw_finetune.json")
    save_json(unsw_threshold_diagnostics, out_dir / "threshold_diagnostics_unsw_finetune.json")
    save_json(unsw_val_report, out_dir / "report_unsw_val_finetuned.json")
    save_json(unsw_finetuned, out_dir / "report_unsw_finetuned.json")
    write_report_artifacts(out_dir, "unsw_val_finetuned", unsw_val_report)
    write_report_artifacts(out_dir, "unsw_finetuned", unsw_finetuned)
    torch.save(model.state_dict(), out_dir / "model_after_unsw_finetune.pt")

    return {
        "cic_val": cic_val_report,
        "cic_test": cic_report,
        "unsw_zero_shot": unsw_zero_shot,
        "unsw_val_finetuned": unsw_val_report,
        "unsw_finetuned": unsw_finetuned,
    }


def calibrate_and_select_from_probs(
    y_val: np.ndarray,
    p_val_raw: np.ndarray,
    cfg: TrainConfig,
    phase_name: str,
) -> tuple[float, float, dict, dict, dict, np.ndarray]:
    calibration = fit_temperature_from_arrays(y_val, p_val_raw, method=cfg.calibration)
    temperature = float(calibration.get("temperature", 1.0))
    p_val = apply_temperature_to_probabilities(p_val_raw, temperature=temperature)
    threshold, threshold_selection, threshold_diagnostics = select_threshold_and_diagnostics(
        y_val, p_val, cfg, phase_name=phase_name
    )
    return threshold, temperature, calibration, threshold_selection, threshold_diagnostics, p_val


def run_sklearn_protocol(cfg: TrainConfig, data: dict, out_dir: Path) -> dict[str, dict]:
    print(f"\n=== Baseline: {cfg.model_type} on CIC-IDS2018 ===")
    model = build_sklearn_baseline(
        cfg.model_type,
        seed=cfg.seed,
        n_estimators=cfg.baseline_n_estimators,
        max_iter=cfg.baseline_max_iter,
    )
    fit_sklearn_baseline(model, data["X_cic_train"], data["y_cic_train"])
    p_cic_val_raw = predict_sklearn_proba(model, data["X_cic_val"])
    cic_threshold, cic_temperature, cic_calibration, cic_threshold_selection, cic_threshold_diagnostics, p_cic_val = (
        calibrate_and_select_from_probs(data["y_cic_val"], p_cic_val_raw, cfg, "CIC validation")
    )
    p_cic_test = apply_temperature_to_probabilities(
        predict_sklearn_proba(model, data["X_cic_test"]), temperature=cic_temperature
    )
    cic_val_report = report_from_probs(
        data["y_cic_val"],
        p_cic_val,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
    )
    cic_report = report_from_probs(
        data["y_cic_test"],
        p_cic_test,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
    )
    save_json(cic_threshold_diagnostics, out_dir / "threshold_diagnostics_cic.json")
    save_json(cic_val_report, out_dir / "report_cic_val.json")
    save_json(cic_report, out_dir / "report_cic.json")
    write_report_artifacts(out_dir, "cic_val", cic_val_report)
    write_report_artifacts(out_dir, "cic", cic_report)
    save_sklearn_model(model, out_dir / "model_after_cic.pkl")

    print("\n=== Baseline zero-shot transfer to UNSW-NB15 ===")
    p_unsw_zero = apply_temperature_to_probabilities(
        predict_sklearn_proba(model, data["X_unsw_test"]), temperature=cic_temperature
    )
    unsw_zero_shot = report_from_probs(
        data["y_unsw_test"],
        p_unsw_zero,
        cic_threshold,
        cic_temperature,
        cfg,
        cic_calibration,
        cic_threshold_selection,
        "cic_validation",
        cic_threshold_diagnostics,
    )
    cic_val_target_positive_rate = float((p_cic_val >= cic_threshold).mean())
    unsw_alt_threshold = threshold_from_target_positive_rate(p_unsw_zero, cic_val_target_positive_rate)
    unsw_zero_shot["analysis"] = {
        "note": "Alternative zero-shot threshold is label-free and matches CIC validation predicted positive rate.",
        "unsw_alternative_threshold_label_free": float(unsw_alt_threshold),
        "unsw_alternative_report": detailed_report_from_predictions(
            data["y_unsw_test"],
            p_unsw_zero,
            threshold=unsw_alt_threshold,
            temperature=cic_temperature,
            include_curve=False,
            max_curve_points=cfg.max_curve_points,
        ),
    }
    save_json(unsw_zero_shot, out_dir / "report_unsw_zero_shot.json")
    write_report_artifacts(out_dir, "unsw_zero_shot", unsw_zero_shot)

    print("\n=== Baseline adaptation on UNSW-NB15 ===")
    if cfg.finetune_mode in {"threshold_only", "calibration_only"}:
        adapted_model = model
        adaptation_kind = cfg.finetune_mode
    else:
        adapted_model = build_sklearn_baseline(
            cfg.model_type,
            seed=cfg.seed,
            n_estimators=cfg.baseline_n_estimators,
            max_iter=cfg.baseline_max_iter,
        )
        fit_sklearn_baseline(adapted_model, data["X_unsw_train"], data["y_unsw_train"])
        adaptation_kind = "retrained_on_unsw_train"

    p_unsw_val_raw = predict_sklearn_proba(adapted_model, data["X_unsw_val"])
    if cfg.finetune_mode == "threshold_only":
        unsw_temperature = cic_temperature
        unsw_calibration = {"method": "none", "temperature": cic_temperature, "adaptation_mode": "threshold_only"}
        p_unsw_val = apply_temperature_to_probabilities(p_unsw_val_raw, temperature=unsw_temperature)
    else:
        unsw_calibration = fit_temperature_from_arrays(data["y_unsw_val"], p_unsw_val_raw, method=cfg.calibration)
        unsw_temperature = float(unsw_calibration.get("temperature", 1.0))
        p_unsw_val = apply_temperature_to_probabilities(p_unsw_val_raw, temperature=unsw_temperature)

    if cfg.finetune_mode == "calibration_only":
        unsw_threshold = cic_threshold
        unsw_threshold_selection = {**cic_threshold_selection, "metric": "cic_threshold_reused"}
        unsw_threshold_diagnostics = threshold_policy_diagnostics(
            data["y_unsw_val"],
            p_unsw_val,
            policies=cfg.threshold_policies,
            recall_targets=cfg.recall_targets,
            min_positive_rate=cfg.min_threshold_positive_rate,
            max_positive_rate=cfg.max_threshold_positive_rate,
        )
    else:
        unsw_threshold, unsw_threshold_selection, unsw_threshold_diagnostics = select_threshold_and_diagnostics(
            data["y_unsw_val"], p_unsw_val, cfg, "UNSW validation after adaptation"
        )

    p_unsw_test = apply_temperature_to_probabilities(
        predict_sklearn_proba(adapted_model, data["X_unsw_test"]), temperature=unsw_temperature
    )
    unsw_val_report = report_from_probs(
        data["y_unsw_val"],
        p_unsw_val,
        unsw_threshold,
        unsw_temperature,
        cfg,
        unsw_calibration,
        unsw_threshold_selection,
        "unsw_validation_after_adaptation",
        unsw_threshold_diagnostics,
    )
    unsw_finetuned = report_from_probs(
        data["y_unsw_test"],
        p_unsw_test,
        unsw_threshold,
        unsw_temperature,
        cfg,
        unsw_calibration,
        unsw_threshold_selection,
        "unsw_validation_after_adaptation",
        unsw_threshold_diagnostics,
    )
    save_json(
        {
            "model_type": cfg.model_type,
            "adaptation_kind": adaptation_kind,
            "calibration": unsw_calibration,
            "final_threshold_selection": unsw_threshold_selection,
            "threshold_diagnostics": unsw_threshold_diagnostics,
        },
        out_dir / "history_unsw_finetune.json",
    )
    save_json(unsw_threshold_diagnostics, out_dir / "threshold_diagnostics_unsw_finetune.json")
    save_json(unsw_val_report, out_dir / "report_unsw_val_finetuned.json")
    save_json(unsw_finetuned, out_dir / "report_unsw_finetuned.json")
    write_report_artifacts(out_dir, "unsw_val_finetuned", unsw_val_report)
    write_report_artifacts(out_dir, "unsw_finetuned", unsw_finetuned)
    save_sklearn_model(adapted_model, out_dir / "model_after_unsw_finetune.pkl")

    return {
        "cic_val": cic_val_report,
        "cic_test": cic_report,
        "unsw_zero_shot": unsw_zero_shot,
        "unsw_val_finetuned": unsw_val_report,
        "unsw_finetuned": unsw_finetuned,
    }


def run_single(args: argparse.Namespace) -> Path:
    cfg = config_from_args(args)
    set_seed(cfg.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), out_dir / "config.json")
    save_json(runtime_metadata(), out_dir / "runtime_metadata.json")
    save_json(architecture_mapping(cfg), out_dir / "architecture_mapping.json")

    data = build_prepared_data(args, cfg, out_dir)
    if cfg.model_type in SKLEARN_MODEL_TYPES:
        reports = run_sklearn_protocol(cfg, data, out_dir)
        write_suite_summary(out_dir, "baseline", reports)
    else:
        reports = run_torch_protocol(cfg, data, out_dir)
        write_suite_summary(out_dir, "ablation" if cfg.model_type == "hope" else "baseline", reports)

    write_metrics_summary(out_dir, reports)
    if cfg.make_plots:
        save_json(make_basic_plots(out_dir), out_dir / "plot_outputs.json")

    print("\nSaved outputs to:", out_dir.resolve())
    print("CIC metrics:", reports["cic_test"]["metrics"])
    print("UNSW zero-shot metrics:", reports["unsw_zero_shot"]["metrics"])
    print("UNSW adapted metrics:", reports["unsw_finetuned"]["metrics"])
    return out_dir


def aggregate_seed_metrics(base_out_dir: Path, seed_dirs: list[Path]) -> None:
    frames = []
    for seed_dir in seed_dirs:
        path = seed_dir / "metrics_summary.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        try:
            seed = int(seed_dir.name.replace("seed_", ""))
        except ValueError:
            seed = -1
        df.insert(0, "seed", seed)
        frames.append(df)
    if not frames:
        return

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(base_out_dir / "all_seed_metrics.csv", index=False)
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "roc_auc",
        "pr_auc",
        "predicted_positive_rate",
    ]
    grouped = all_df.groupby("report")[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join([x for x in col if x]) for col in grouped.columns.to_flat_index()]
    grouped.to_csv(base_out_dir / "mean_std_summary.csv", index=False)
    save_json(grouped.to_dict(orient="records"), base_out_dir / "mean_std_summary.json")


def main(args: argparse.Namespace) -> None:
    if args.seeds:
        base_out_dir = Path(args.output_dir)
        base_out_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs: list[Path] = []
        for seed in args.seeds:
            seed_dir = base_out_dir / f"seed_{seed}"
            seed_args = _namespace_with(args, seed=seed, seeds=None, output_dir=str(seed_dir))
            seed_dirs.append(run_single(seed_args))
        aggregate_seed_metrics(base_out_dir, seed_dirs)
        print("\nMulti-seed summary saved to:", (base_out_dir / "mean_std_summary.csv").resolve())
        return

    run_single(args)


if __name__ == "__main__":
    parser = build_argparser()
    main(parser.parse_args())
