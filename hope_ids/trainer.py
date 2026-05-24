from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .config import TrainConfig


def _sigmoid_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    temp = max(float(temperature), 1e-3)
    z = np.clip(logits.astype(np.float64) / temp, -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def _forward_logits(model: nn.Module, xb: torch.Tensor, update_memory: bool) -> torch.Tensor:
    try:
        return model(xb, update_memory=update_memory)
    except TypeError:
        return model(xb)


def _snapshot_tensors(model: nn.Module) -> Dict[str, torch.Tensor]:
    snapshot: Dict[str, torch.Tensor] = {}
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        snapshot[name] = tensor.detach().clone()
    return snapshot


@torch.no_grad()
def _restore_tensors(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if name in snapshot:
            tensor.copy_(snapshot[name].to(tensor.device))


def _collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    update_memory: bool = False,
    restore_after: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    snapshot = _snapshot_tensors(model) if update_memory and restore_after else None
    y_true: List[float] = []
    y_logits: List[float] = []

    try:
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                logits = _forward_logits(model, xb, update_memory=update_memory)
                y_logits.extend(logits.detach().cpu().numpy().tolist())
                y_true.extend(yb.numpy().tolist())
    finally:
        if snapshot is not None:
            _restore_tensors(model, snapshot)

    return np.asarray(y_true, dtype=np.int32), np.asarray(y_logits, dtype=np.float32)


def _collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    temperature: float = 1.0,
    update_memory: bool = False,
    restore_after: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_true, logits = _collect_logits(
        model,
        loader,
        device,
        update_memory=update_memory,
        restore_after=restore_after,
    )
    return y_true, _sigmoid_np(logits, temperature=temperature)


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    temperature: float = 1.0,
    update_memory: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Public wrapper used by protocol-level analysis code."""
    return _collect_predictions(
        model,
        loader,
        device,
        temperature=temperature,
        update_memory=update_memory,
        restore_after=True,
    )


class MultiTimescaleAdamW(Optimizer):
    """
    Lightweight AdamW variant with an additional slow momentum memory.

    This is not the paper's M3/Muon optimizer. It is a CPU-friendly approximation
    of the nested-learning idea that gradient memories can operate at multiple
    timescales.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        slow_beta: float = 0.995,
        slow_weight: float = 0.20,
        slow_update_freq: int = 8,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "slow_beta": slow_beta,
            "slow_weight": slow_weight,
            "slow_update_freq": max(int(slow_update_freq), 1),
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            slow_beta = group["slow_beta"]
            slow_weight = group["slow_weight"]
            slow_update_freq = group["slow_update_freq"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MultiTimescaleAdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_slow"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_slow = state["exp_avg_slow"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = int(state["step"])

                if weight_decay != 0:
                    p.mul_(1.0 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                if step % slow_update_freq == 0:
                    exp_avg_slow.mul_(slow_beta).add_(grad, alpha=1.0 - slow_beta)

                blended_avg = exp_avg.add(exp_avg_slow, alpha=slow_weight)
                bias_correction1 = 1.0 - beta1**step
                bias_correction2 = 1.0 - beta2**step
                step_size = lr * (bias_correction2**0.5) / max(bias_correction1, 1e-12)
                denom = exp_avg_sq.sqrt().add_(eps)
                p.addcdiv_(blended_avg, denom, value=-step_size)

        return loss


def make_optimizer(model: nn.Module, cfg: TrainConfig) -> Optimizer:
    if cfg.optimizer == "multi_timescale_adamw":
        return MultiTimescaleAdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            slow_beta=cfg.slow_momentum_beta,
            slow_weight=cfg.slow_momentum_weight,
            slow_update_freq=cfg.slow_momentum_update_freq,
        )
    if cfg.optimizer != "adamw":
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}")
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def _safe_auc(fn, y_true_arr: np.ndarray, y_prob_arr: np.ndarray) -> float:
    try:
        return float(fn(y_true_arr, y_prob_arr))
    except ValueError:
        return float("nan")


def ranking_metrics(y_true_arr: np.ndarray, y_prob_arr: np.ndarray) -> Dict[str, float]:
    return {
        "roc_auc": _safe_auc(roc_auc_score, y_true_arr, y_prob_arr),
        "pr_auc": _safe_auc(average_precision_score, y_true_arr, y_prob_arr),
    }


def calibration_metrics(y_true_arr: np.ndarray, y_prob_arr: np.ndarray, bins: int = 10) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        out["brier"] = float(brier_score_loss(y_true_arr, y_prob_arr))
    except ValueError:
        out["brier"] = float("nan")
    try:
        clipped = np.clip(y_prob_arr, 1e-6, 1.0 - 1e-6)
        out["log_loss"] = float(log_loss(y_true_arr, clipped, labels=[0, 1]))
    except ValueError:
        out["log_loss"] = float("nan")

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr >= lo) & (y_prob_arr < hi)
        if not np.any(mask):
            continue
        confidence = float(np.mean(y_prob_arr[mask]))
        observed = float(np.mean(y_true_arr[mask]))
        ece += float(np.mean(mask)) * abs(confidence - observed)
    out["ece_10bin"] = float(ece)
    return out


def calibration_curve_bins(y_true_arr: np.ndarray, y_prob_arr: np.ndarray, bins: int = 10) -> list[Dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[Dict[str, float]] = []
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if hi == 1.0:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr >= lo) & (y_prob_arr < hi)
        count = int(mask.sum())
        if count:
            mean_prob = float(np.mean(y_prob_arr[mask]))
            observed = float(np.mean(y_true_arr[mask]))
        else:
            mean_prob = float("nan")
            observed = float("nan")
        rows.append(
            {
                "bin": float(idx),
                "lower": float(lo),
                "upper": float(hi),
                "count": float(count),
                "mean_probability": mean_prob,
                "observed_positive_rate": observed,
                "calibration_gap": float(abs(mean_prob - observed)) if count else float("nan"),
            }
        )
    return rows


def probability_histogram(y_true_arr: np.ndarray, y_prob_arr: np.ndarray, bins: int = 20) -> list[Dict[str, float]]:
    counts_all, edges = np.histogram(y_prob_arr, bins=bins, range=(0.0, 1.0))
    counts_neg, _ = np.histogram(y_prob_arr[y_true_arr == 0], bins=edges)
    counts_pos, _ = np.histogram(y_prob_arr[y_true_arr == 1], bins=edges)
    rows: list[Dict[str, float]] = []
    for i in range(len(counts_all)):
        rows.append(
            {
                "bin": float(i),
                "lower": float(edges[i]),
                "upper": float(edges[i + 1]),
                "count_all": float(counts_all[i]),
                "count_normal_or_benign": float(counts_neg[i]),
                "count_attack": float(counts_pos[i]),
            }
        )
    return rows


def confusion_analysis(y_true_arr: np.ndarray, y_pred_arr: np.ndarray) -> Dict[str, float | list[list[int]]]:
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "matrix": cm.tolist(),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "false_negative_rate": float(fn / max(fn + tp, 1)),
        "true_positive_rate": float(tp / max(tp + fn, 1)),
        "true_negative_rate": float(tn / max(tn + fp, 1)),
    }


def _logit_np(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def apply_temperature_to_probabilities(y_prob_arr: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return _sigmoid_np(_logit_np(y_prob_arr), temperature=temperature)


def fit_temperature_from_arrays(
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    method: str = "temperature",
) -> Dict[str, float | str]:
    """
    Temperature calibration for probability-producing baselines.

    The fitted temperature must come from validation predictions only. This mirrors
    neural calibration by applying temperature to the logit transform of probabilities.
    """
    if method == "none":
        return {"method": "none", "temperature": 1.0}
    if method != "temperature":
        raise ValueError(f"Unsupported calibration method: {method}")

    logits = _logit_np(y_prob_arr)
    candidates = np.concatenate([np.linspace(0.5, 2.0, num=31), np.linspace(2.1, 5.0, num=30)])
    best_temp = 1.0
    best_loss = float("inf")
    for temp in candidates:
        probs = _sigmoid_np(logits, temperature=float(temp))
        try:
            loss = float(log_loss(y_true_arr, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        except ValueError:
            loss = float("inf")
        if loss < best_loss:
            best_loss = loss
            best_temp = float(temp)

    raw_cal = calibration_metrics(y_true_arr, y_prob_arr)
    calibrated_cal = calibration_metrics(y_true_arr, apply_temperature_to_probabilities(y_prob_arr, best_temp))
    return {
        "method": "temperature",
        "temperature": float(best_temp),
        "validation_log_loss_before": raw_cal["log_loss"],
        "validation_log_loss_after": calibrated_cal["log_loss"],
        "validation_brier_before": raw_cal["brier"],
        "validation_brier_after": calibrated_cal["brier"],
        "validation_ece_before": raw_cal["ece_10bin"],
        "validation_ece_after": calibrated_cal["ece_10bin"],
    }


def _metrics_from_arrays(y_true_arr: np.ndarray, y_prob_arr: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int32)
    metrics = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred_arr)) if len(np.unique(y_pred_arr)) > 1 else 0.0,
        "threshold": float(threshold),
    }
    metrics.update(ranking_metrics(y_true_arr, y_prob_arr))
    return metrics


def threshold_from_target_positive_rate(y_prob: np.ndarray, target_positive_rate: float) -> float:
    """
    Label-free thresholding helper:
    pick threshold so predicted positive rate roughly matches a target prevalence.
    """
    if y_prob.size == 0:
        return 0.5
    target = float(np.clip(target_positive_rate, 0.01, 0.99))
    q = float(np.clip(1.0 - target, 0.0, 1.0))
    return float(np.quantile(y_prob, q))


def _threshold_score(metrics: Dict[str, float], metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if metric in {"f1", "mcc", "balanced_accuracy", "accuracy", "precision", "recall"}:
        return float(metrics[metric])
    if metric == "youden":
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        return float(tpr - fpr)
    raise ValueError(f"Unsupported threshold metric: {metric}")


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "mcc",
    min_positive_rate: float = 0.01,
    max_positive_rate: float = 0.99,
) -> Dict[str, float]:
    if metric.startswith("recall_") or metric.startswith("fixed_recall_"):
        try:
            recall_target = float(metric.rsplit("_", 1)[-1])
        except ValueError as exc:
            raise ValueError(f"Unsupported recall threshold metric: {metric}") from exc
        tuned = find_threshold_for_recall_target(
            y_true,
            y_prob,
            recall_target=recall_target,
            min_positive_rate=min_positive_rate,
            max_positive_rate=max_positive_rate,
        )
        tuned["metric"] = metric
        # Use F1 for early stopping after selecting the validation-recall operating point.
        tuned["score"] = float(tuned["f1"])
        return tuned

    if metric == "fixed_0.5":
        threshold = 0.5
        y_pred = (y_prob >= threshold).astype(np.int32)
        pred_pos_rate = float(y_pred.mean()) if y_true.size else 0.0
        metrics = _metrics_from_arrays(y_true, y_prob, threshold)
        return {
            "threshold": threshold,
            "score": float(metrics["mcc"]),
            "metric": metric,
            "f1": float(metrics["f1"]),
            "mcc": float(metrics["mcc"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "predicted_positive_rate": pred_pos_rate,
            "fallback_applied": 0.0,
        }

    thresholds = np.linspace(0.001, 0.999, num=399)
    n = int(y_true.shape[0])
    best: Dict[str, float] | None = None
    best_any: Dict[str, float] | None = None

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(np.int32)
        pred_pos_rate = float(y_pred.mean()) if n else 0.0
        metrics = _metrics_from_arrays(y_true, y_prob, float(threshold))
        score = _threshold_score(metrics, metric, y_true, y_pred)
        candidate = {
            "threshold": float(threshold),
            "score": float(score),
            "metric": metric,
            "f1": float(metrics["f1"]),
            "mcc": float(metrics["mcc"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "predicted_positive_rate": pred_pos_rate,
            "fallback_applied": 0.0,
        }
        if best_any is None or candidate["score"] > best_any["score"]:
            best_any = candidate
        if min_positive_rate <= pred_pos_rate <= max_positive_rate:
            if best is None or candidate["score"] > best["score"]:
                best = candidate

    if best is None:
        best = best_any or {
            "threshold": 0.5,
            "score": 0.0,
            "metric": metric,
            "f1": 0.0,
            "mcc": 0.0,
            "balanced_accuracy": 0.0,
            "predicted_positive_rate": 0.0,
            "fallback_applied": 1.0,
        }
        best["fallback_applied"] = 1.0
    return best


def find_threshold_for_recall_target(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    recall_target: float,
    min_positive_rate: float = 0.01,
    max_positive_rate: float = 0.99,
) -> Dict[str, float]:
    thresholds = np.linspace(0.001, 0.999, num=399)
    n = int(y_true.shape[0])
    best: Dict[str, float] | None = None
    fallback: Dict[str, float] | None = None
    target = float(np.clip(recall_target, 0.0, 1.0))

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(np.int32)
        pred_pos_rate = float(y_pred.mean()) if n else 0.0
        metrics = _metrics_from_arrays(y_true, y_prob, float(threshold))
        candidate = {
            "threshold": float(threshold),
            "score": float(metrics["precision"]),
            "metric": f"fixed_recall_{target:.2f}",
            "f1": float(metrics["f1"]),
            "mcc": float(metrics["mcc"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "recall": float(metrics["recall"]),
            "precision": float(metrics["precision"]),
            "predicted_positive_rate": pred_pos_rate,
            "fallback_applied": 0.0,
        }
        if fallback is None or candidate["recall"] > fallback["recall"]:
            fallback = candidate
        if (
            candidate["recall"] >= target
            and min_positive_rate <= pred_pos_rate <= max_positive_rate
            and (best is None or candidate["precision"] > best["precision"])
        ):
            best = candidate

    if best is None:
        best = fallback or {
            "threshold": 0.5,
            "score": 0.0,
            "metric": f"fixed_recall_{target:.2f}",
            "f1": 0.0,
            "mcc": 0.0,
            "balanced_accuracy": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "predicted_positive_rate": 0.0,
            "fallback_applied": 1.0,
        }
        best["fallback_applied"] = 1.0
    return best


def threshold_policy_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    policies: tuple[str, ...] = ("mcc", "f1", "balanced_accuracy", "youden", "fixed_0.5"),
    recall_targets: tuple[float, ...] = (0.80, 0.90),
    min_positive_rate: float = 0.01,
    max_positive_rate: float = 0.99,
) -> Dict[str, object]:
    """
    Select multiple operating points using validation labels only.

    The resulting thresholds can be applied unchanged to test predictions for an
    honest sensitivity analysis without test-label threshold tuning.
    """
    operating_points: list[Dict[str, object]] = []
    for policy in policies:
        if policy == "fixed_0.5":
            threshold = 0.5
            metrics = _metrics_from_arrays(y_true, y_prob, threshold)
            operating_points.append(
                {
                    "name": "fixed_0.5",
                    "selection_source": "constant",
                    "threshold": float(threshold),
                    "validation_metrics": metrics,
                    "predicted_positive_rate": float(np.mean(y_prob >= threshold)),
                    "fallback_applied": 0.0,
                }
            )
            continue

        tuned = find_best_threshold(
            y_true,
            y_prob,
            metric=policy,
            min_positive_rate=min_positive_rate,
            max_positive_rate=max_positive_rate,
        )
        metrics = _metrics_from_arrays(y_true, y_prob, float(tuned["threshold"]))
        operating_points.append(
            {
                "name": policy,
                "selection_source": "validation_metric",
                "threshold": float(tuned["threshold"]),
                "selection_score": float(tuned["score"]),
                "validation_metrics": metrics,
                "predicted_positive_rate": float(tuned["predicted_positive_rate"]),
                "fallback_applied": float(tuned.get("fallback_applied", 0.0)),
            }
        )

    for target in recall_targets:
        tuned = find_threshold_for_recall_target(
            y_true,
            y_prob,
            recall_target=target,
            min_positive_rate=min_positive_rate,
            max_positive_rate=max_positive_rate,
        )
        metrics = _metrics_from_arrays(y_true, y_prob, float(tuned["threshold"]))
        operating_points.append(
            {
                "name": f"fixed_recall_{target:.2f}",
                "selection_source": "validation_recall_target",
                "threshold": float(tuned["threshold"]),
                "selection_score": float(tuned["score"]),
                "validation_metrics": metrics,
                "predicted_positive_rate": float(tuned["predicted_positive_rate"]),
                "fallback_applied": float(tuned.get("fallback_applied", 0.0)),
            }
        )

    return {
        "selection_data": "validation_only",
        "policies": list(policies),
        "recall_targets": [float(x) for x in recall_targets],
        "operating_points": operating_points,
    }


def evaluate_operating_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_diagnostics: Dict[str, object],
) -> list[Dict[str, object]]:
    rows: list[Dict[str, object]] = []
    for point in threshold_diagnostics.get("operating_points", []):  # type: ignore[union-attr]
        threshold = float(point["threshold"])  # type: ignore[index]
        metrics = _metrics_from_arrays(y_true, y_prob, threshold)
        rows.append(
            {
                "name": point["name"],  # type: ignore[index]
                "threshold": threshold,
                "selection_source": point["selection_source"],  # type: ignore[index]
                "metrics": metrics,
                "predicted_positive_rate": float(np.mean(y_prob >= threshold)),
            }
        )
    return rows


def fit_temperature_from_validation(
    model: nn.Module,
    valid_loader: Optional[DataLoader],
    device: str,
    method: str = "temperature",
) -> Dict[str, float | str]:
    if method == "none" or valid_loader is None:
        return {"method": "none", "temperature": 1.0}
    if method != "temperature":
        raise ValueError(f"Unsupported calibration method: {method}")

    y_true, logits = _collect_logits(model, valid_loader, device)
    candidates = np.concatenate(
        [
            np.linspace(0.5, 2.0, num=31),
            np.linspace(2.1, 5.0, num=30),
        ]
    )
    best_temp = 1.0
    best_loss = float("inf")
    for temp in candidates:
        probs = _sigmoid_np(logits, temperature=float(temp))
        try:
            loss = float(log_loss(y_true, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        except ValueError:
            loss = float("inf")
        if loss < best_loss:
            best_loss = loss
            best_temp = float(temp)

    raw_probs = _sigmoid_np(logits, temperature=1.0)
    calibrated_probs = _sigmoid_np(logits, temperature=best_temp)
    raw_cal = calibration_metrics(y_true, raw_probs)
    calibrated_cal = calibration_metrics(y_true, calibrated_probs)
    return {
        "method": "temperature",
        "temperature": float(best_temp),
        "validation_log_loss_before": raw_cal["log_loss"],
        "validation_log_loss_after": calibrated_cal["log_loss"],
        "validation_brier_before": raw_cal["brier"],
        "validation_brier_after": calibrated_cal["brier"],
        "validation_ece_before": raw_cal["ece_10bin"],
        "validation_ece_after": calibrated_cal["ece_10bin"],
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    threshold: float = 0.5,
    temperature: float = 1.0,
) -> Dict[str, float]:
    y_true_arr, y_prob_arr = _collect_predictions(model, loader, device, temperature=temperature)
    return _metrics_from_arrays(y_true_arr, y_prob_arr, threshold=threshold)


def _downsample_curve(values: np.ndarray, max_points: int) -> list[float]:
    if values.size <= max_points:
        return values.astype(float).tolist()
    idx = np.linspace(0, values.size - 1, num=max_points).astype(np.int64)
    return values[idx].astype(float).tolist()


def detailed_report(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    threshold: float = 0.5,
    temperature: float = 1.0,
    include_curve: bool = False,
    max_curve_points: int = 512,
    update_memory: bool = False,
) -> Dict[str, object]:
    y_true_arr, y_prob_arr = _collect_predictions(
        model,
        loader,
        device,
        temperature=temperature,
        update_memory=update_memory,
        restore_after=True,
    )
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int32)
    thresh_metrics = _metrics_from_arrays(y_true_arr, y_prob_arr, threshold=threshold)
    rank_metrics = ranking_metrics(y_true_arr, y_prob_arr)
    cal_metrics = calibration_metrics(y_true_arr, y_prob_arr)
    pred_pos = int((y_pred_arr == 1).sum())
    pred_neg = int((y_pred_arr == 0).sum())
    quantiles = np.quantile(y_prob_arr, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])

    report: Dict[str, object] = {
        "metrics": thresh_metrics,
        "ranking_metrics": rank_metrics,
        "thresholded_metrics": thresh_metrics,
        "calibration_metrics": cal_metrics,
        "threshold": float(threshold),
        "temperature": float(temperature),
        "online_memory_update_used": bool(update_memory),
        "class_balance": {
            "total": int(y_true_arr.shape[0]),
            "normal_or_benign": int((y_true_arr == 0).sum()),
            "attack": int((y_true_arr == 1).sum()),
            "attack_fraction": float(np.mean(y_true_arr == 1)) if y_true_arr.size else 0.0,
        },
        "prediction_distribution": {
            "normal_or_benign": pred_neg,
            "attack": pred_pos,
            "positive_rate": float(pred_pos / max(len(y_pred_arr), 1)),
        },
        "prediction_collapse": bool((pred_pos == 0) or (pred_neg == 0)),
        "collapse_detection": {
            "is_collapsed": bool((pred_pos == 0) or (pred_neg == 0)),
            "reason": "single_predicted_class" if ((pred_pos == 0) or (pred_neg == 0)) else "not_collapsed",
        },
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": ["normal_or_benign", "attack"],
        "confusion_analysis": confusion_analysis(y_true_arr, y_pred_arr),
        "probability_histogram": probability_histogram(y_true_arr, y_prob_arr),
        "calibration_curve": calibration_curve_bins(y_true_arr, y_prob_arr),
        "classification_report": classification_report(
            y_true_arr,
            y_pred_arr,
            labels=[0, 1],
            target_names=["normal_or_benign", "attack"],
            zero_division=0,
            output_dict=True,
        ),
        "prediction_summary": {
            "mean_probability": float(np.mean(y_prob_arr)),
            "std_probability": float(np.std(y_prob_arr)),
            "min_probability": float(np.min(y_prob_arr)),
            "max_probability": float(np.max(y_prob_arr)),
            "quantiles": {
                "p00": float(quantiles[0]),
                "p01": float(quantiles[1]),
                "p05": float(quantiles[2]),
                "p25": float(quantiles[3]),
                "p50": float(quantiles[4]),
                "p75": float(quantiles[5]),
                "p95": float(quantiles[6]),
                "p99": float(quantiles[7]),
                "p100": float(quantiles[8]),
            },
        },
    }

    if include_curve:
        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
        report["pr_curve"] = {
            "precision": _downsample_curve(pr_precision, max_curve_points),
            "recall": _downsample_curve(pr_recall, max_curve_points),
            "thresholds": _downsample_curve(pr_thresholds, max_curve_points),
            "downsampled_to": int(max_curve_points),
        }
    return report


def detailed_report_from_predictions(
    y_true_arr: np.ndarray,
    y_prob_arr: np.ndarray,
    threshold: float = 0.5,
    temperature: float = 1.0,
    include_curve: bool = False,
    max_curve_points: int = 512,
    update_memory: bool = False,
) -> Dict[str, object]:
    y_true_arr = y_true_arr.astype(np.int32, copy=False)
    y_prob_arr = y_prob_arr.astype(np.float32, copy=False)
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int32)
    thresh_metrics = _metrics_from_arrays(y_true_arr, y_prob_arr, threshold=threshold)
    rank_metrics = ranking_metrics(y_true_arr, y_prob_arr)
    cal_metrics = calibration_metrics(y_true_arr, y_prob_arr)
    pred_pos = int((y_pred_arr == 1).sum())
    pred_neg = int((y_pred_arr == 0).sum())
    quantiles = np.quantile(y_prob_arr, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])

    report: Dict[str, object] = {
        "metrics": thresh_metrics,
        "ranking_metrics": rank_metrics,
        "thresholded_metrics": thresh_metrics,
        "calibration_metrics": cal_metrics,
        "threshold": float(threshold),
        "temperature": float(temperature),
        "online_memory_update_used": bool(update_memory),
        "class_balance": {
            "total": int(y_true_arr.shape[0]),
            "normal_or_benign": int((y_true_arr == 0).sum()),
            "attack": int((y_true_arr == 1).sum()),
            "attack_fraction": float(np.mean(y_true_arr == 1)) if y_true_arr.size else 0.0,
        },
        "prediction_distribution": {
            "normal_or_benign": pred_neg,
            "attack": pred_pos,
            "positive_rate": float(pred_pos / max(len(y_pred_arr), 1)),
        },
        "prediction_collapse": bool((pred_pos == 0) or (pred_neg == 0)),
        "collapse_detection": {
            "is_collapsed": bool((pred_pos == 0) or (pred_neg == 0)),
            "reason": "single_predicted_class" if ((pred_pos == 0) or (pred_neg == 0)) else "not_collapsed",
        },
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": ["normal_or_benign", "attack"],
        "confusion_analysis": confusion_analysis(y_true_arr, y_pred_arr),
        "probability_histogram": probability_histogram(y_true_arr, y_prob_arr),
        "calibration_curve": calibration_curve_bins(y_true_arr, y_prob_arr),
        "classification_report": classification_report(
            y_true_arr,
            y_pred_arr,
            labels=[0, 1],
            target_names=["normal_or_benign", "attack"],
            zero_division=0,
            output_dict=True,
        ),
        "prediction_summary": {
            "mean_probability": float(np.mean(y_prob_arr)),
            "std_probability": float(np.std(y_prob_arr)),
            "min_probability": float(np.min(y_prob_arr)),
            "max_probability": float(np.max(y_prob_arr)),
            "quantiles": {
                "p00": float(quantiles[0]),
                "p01": float(quantiles[1]),
                "p05": float(quantiles[2]),
                "p25": float(quantiles[3]),
                "p50": float(quantiles[4]),
                "p75": float(quantiles[5]),
                "p95": float(quantiles[6]),
                "p99": float(quantiles[7]),
                "p100": float(quantiles[8]),
            },
        },
    }

    if include_curve:
        pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_true_arr, y_prob_arr)
        report["pr_curve"] = {
            "precision": _downsample_curve(pr_precision, max_curve_points),
            "recall": _downsample_curve(pr_recall, max_curve_points),
            "thresholds": _downsample_curve(pr_thresholds, max_curve_points),
            "downsampled_to": int(max_curve_points),
        }
    return report


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: Optional[DataLoader],
    cfg: TrainConfig,
    epochs: int,
) -> Dict[str, object]:
    pos_weight = None
    if cfg.positive_class_weight is not None and cfg.positive_class_weight > 0:
        pos_weight = torch.tensor([cfg.positive_class_weight], device=cfg.device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
        min_lr=cfg.min_lr,
    )

    history: Dict[str, object] = {
        "train": [],
        "valid": [],
        "best_threshold": 0.5,
        "threshold_metric": cfg.threshold_metric,
    }
    best_state = None
    best_score = -float("inf")
    best_threshold = 0.5
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0

        for xb, yb in train_loader:
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)
            if cfg.label_smoothing > 0:
                smoothing = float(np.clip(cfg.label_smoothing, 0.0, 0.49))
                yb_loss = yb * (1.0 - smoothing) + 0.5 * smoothing
            else:
                yb_loss = yb

            optimizer.zero_grad(set_to_none=True)
            logits = _forward_logits(model, xb, update_memory=True)
            loss = criterion(logits, yb_loss)
            loss.backward()
            if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()

            total_loss += float(loss.item()) * xb.size(0)
            total_items += xb.size(0)

        train_loss = total_loss / max(total_items, 1)
        train_metrics = evaluate_model(model, train_loader, cfg.device, threshold=0.5)
        train_metrics["loss"] = train_loss
        history["train"].append(train_metrics)  # type: ignore[index]

        if valid_loader is not None:
            y_true_val, y_prob_val = _collect_predictions(model, valid_loader, cfg.device)
            tuned = find_best_threshold(
                y_true_val,
                y_prob_val,
                metric=cfg.threshold_metric,
                min_positive_rate=cfg.min_threshold_positive_rate,
                max_positive_rate=cfg.max_threshold_positive_rate,
            )
            valid_metrics = _metrics_from_arrays(y_true_val, y_prob_val, threshold=tuned["threshold"])
            valid_metrics["threshold_score"] = float(tuned["score"])
            valid_metrics["threshold_metric"] = cfg.threshold_metric  # type: ignore[assignment]
            valid_metrics["predicted_positive_rate"] = float(tuned["predicted_positive_rate"])
            history["valid"].append(valid_metrics)  # type: ignore[index]
            score = float(tuned["score"])
            if score > best_score + cfg.early_stopping_min_delta:
                best_score = score
                best_threshold = float(tuned["threshold"])
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            scheduler.step(score)
            current_lr = optimizer.param_groups[0]["lr"]

            pred_val = (y_prob_val >= tuned["threshold"]).astype(np.int32)
            pred_neg = int((pred_val == 0).sum())
            pred_pos = int((pred_val == 1).sum())
            print(
                f"Epoch {epoch:02d} | train loss={train_loss:.4f} | "
                f"train f1={train_metrics['f1']:.4f} | "
                f"valid {cfg.threshold_metric}={score:.4f} | valid f1={valid_metrics['f1']:.4f} | "
                f"valid auc={valid_metrics['roc_auc']:.4f} | valid pr_auc={valid_metrics['pr_auc']:.4f} | "
                f"thr={tuned['threshold']:.3f} | "
                f"prob(mean/min/max)=({float(np.mean(y_prob_val)):.4f}/{float(np.min(y_prob_val)):.4f}/{float(np.max(y_prob_val)):.4f}) | "
                f"pred_dist(0/1)=({pred_neg}/{pred_pos}) | fallback={int(tuned.get('fallback_applied', 0.0))} | "
                f"lr={current_lr:.6f}"
            )
            if no_improve_epochs >= cfg.early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch:02d} after "
                    f"{no_improve_epochs} epochs without validation {cfg.threshold_metric} improvement."
                )
                break
        else:
            print(f"Epoch {epoch:02d} | train loss={train_loss:.4f} | train f1={train_metrics['f1']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_threshold"] = float(best_threshold)
    history["best_score"] = float(best_score)
    valid_history = history.get("valid", [])
    train_history = history.get("train", [])
    if isinstance(valid_history, list) and isinstance(train_history, list) and valid_history:
        best_epoch_idx = int(np.argmax([float(row.get("threshold_score", float("-inf"))) for row in valid_history]))
        last_idx = min(len(train_history), len(valid_history)) - 1
        history["overfitting_report"] = {
            "best_validation_epoch": best_epoch_idx + 1,
            "best_validation_score": float(best_score),
            "final_train_f1": float(train_history[last_idx].get("f1", 0.0)),
            "final_valid_f1": float(valid_history[last_idx].get("f1", 0.0)),
            "final_train_minus_valid_f1": float(
                train_history[last_idx].get("f1", 0.0) - valid_history[last_idx].get("f1", 0.0)
            ),
            "early_stopping_min_delta": float(cfg.early_stopping_min_delta),
            "label_smoothing": float(cfg.label_smoothing),
            "grad_clip_norm": float(cfg.grad_clip_norm),
            "restored_best_validation_checkpoint": bool(best_state is not None),
        }

    return history
