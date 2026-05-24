from dataclasses import dataclass
import torch


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 128
    epochs: int = 50
    finetune_epochs: int = 10
    lr: float = 1e-3
    finetune_lr: float | None = None
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0
    scheduler_patience: int = 4
    scheduler_factor: float = 0.5
    grad_clip_norm: float = 5.0
    label_smoothing: float = 0.0
    hidden_dim: int = 128
    depth: int = 2
    dropout: float = 0.10
    fast_rank: int = 32
    model_type: str = "hope"
    feature_mode: str = "hybrid_summary_numeric"
    hash_bins: int = 64
    val_size: float = 0.2
    memory_decays: tuple[float, ...] = (0.60, 0.90, 0.98)
    memory_update_freqs: tuple[int, ...] = (1, 2, 8)
    use_fast_memory: bool = True
    use_multitimescale_memory: bool = True
    use_self_modulation: bool = True
    enable_memory_updates: bool = True
    eval_memory_update: bool = False
    calibration: str = "temperature"
    threshold_metric: str = "recall_0.90"
    threshold_policies: tuple[str, ...] = ("mcc", "f1", "balanced_accuracy", "youden", "fixed_0.5")
    recall_targets: tuple[float, ...] = (0.80, 0.90)
    min_threshold_positive_rate: float = 0.01
    max_threshold_positive_rate: float = 0.99
    optimizer: str = "adamw"
    slow_momentum_beta: float = 0.995
    slow_momentum_weight: float = 0.20
    slow_momentum_update_freq: int = 8
    include_curves: bool = False
    max_curve_points: int = 512
    finetune_mode: str = "full"
    freeze_backbone_epochs: int = 0
    baseline_n_estimators: int = 200
    baseline_max_iter: int = 300
    make_plots: bool = False
    positive_class_weight: float | None = None
    max_train_rows: int = 120000
    max_test_rows: int = 60000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
