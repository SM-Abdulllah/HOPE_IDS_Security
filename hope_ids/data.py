from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import torch


SCHEMA_AGNOSTIC_FEATURES = [
    "numeric_count",
    "nan_fraction",
    "zero_fraction",
    "nonzero_fraction",
    "positive_fraction",
    "negative_fraction",
    "mean",
    "std",
    "min",
    "q25",
    "median",
    "q75",
    "max",
    "sum",
    "l1_norm",
    "l2_norm",
    "iqr",
    "mean_abs",
    "max_abs",
    "log_abs_mean",
]


@dataclass
class FeatureBundle:
    scaler: StandardScaler
    feature_names: list[str]
    feature_mode: str = "schema_summary"
    hash_bins: int = 0
    numeric_columns: list[str] | None = None


FEATURE_MODES = [
    "schema_summary",
    "numeric_common",
    "hybrid_summary_numeric",
    "raw_numeric_projected",
    "dataset_specific_with_alignment",
    "hashed_numeric_sketch",
]


COMMON_FLOW_FEATURES = [
    "duration_log1p",
    "protocol_number",
    "destination_port_log1p",
    "fwd_packets_log1p",
    "bwd_packets_log1p",
    "total_packets_log1p",
    "fwd_bytes_log1p",
    "bwd_bytes_log1p",
    "total_bytes_log1p",
    "fwd_packet_mean_log1p",
    "bwd_packet_mean_log1p",
    "bytes_per_packet_log1p",
    "packet_rate_log1p",
    "byte_rate_log1p",
    "fwd_iat_mean_log1p",
    "bwd_iat_mean_log1p",
    "flow_iat_mean_log1p",
    "iat_or_jitter_std_log1p",
    "src_ttl",
    "dst_ttl",
    "src_loss_log1p",
    "dst_loss_log1p",
    "src_window_log1p",
    "dst_window_log1p",
    "tcp_rtt_log1p",
    "synack_log1p",
    "ackdat_log1p",
    "active_mean_log1p",
    "idle_mean_log1p",
    "down_up_ratio",
    "syn_flag",
    "ack_flag",
    "rst_flag",
    "fin_flag",
    "psh_flag",
    "state_ttl",
    "ct_srv_src_log1p",
    "ct_dst_ltm_log1p",
    "ct_src_ltm_log1p",
    "ct_srv_dst_log1p",
]


def find_existing_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path

    candidates = [
        Path(path_str + ".csv"),
        Path(path_str + ".parquet"),
        Path(path_str + ".txt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find file: {path_str}")


def read_table(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if nrows is not None and nrows < len(df):
            return df.sample(n=nrows, random_state=42).reset_index(drop=True)
        return df
    return pd.read_csv(path, low_memory=False, nrows=nrows)


def read_table_sampled(path: Path, nrows: int | None = None, seed: int = 42) -> pd.DataFrame:
    """
    Deterministic row sampling for limited-row runs.
    Avoids first-N row bias by sampling rows uniformly from CSV files.
    """
    if nrows is None:
        return read_table(path, nrows=None)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
        if nrows >= len(df):
            return df
        return df.sample(n=nrows, random_state=seed).reset_index(drop=True)

    total_rows = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            total_rows += 1
    total_rows = max(total_rows - 1, 0)  # exclude header

    if nrows >= total_rows:
        return pd.read_csv(path, low_memory=False)

    rng = np.random.default_rng(seed)
    selected = rng.choice(total_rows, size=nrows, replace=False) + 1  # +1 to offset header row index
    selected_set = set(int(x) for x in selected.tolist())
    return pd.read_csv(
        path,
        low_memory=False,
        skiprows=lambda i: (i != 0) and (i not in selected_set),
    )


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cleaned = []
    for c in df.columns:
        c = str(c).strip().lower()
        c = c.replace("/", "_").replace("-", "_").replace(" ", "_")
        c = c.replace("(", "").replace(")", "")
        cleaned.append(c)
    df.columns = cleaned
    return df


def infer_label_column(df: pd.DataFrame, preferred: list[str]) -> str:
    available = {c.lower(): c for c in df.columns}
    for name in preferred:
        if name.lower() in available:
            return available[name.lower()]

    label_like = [c for c in df.columns if c.lower() in {"label", "labels", "class", "attack_cat", "attack", "target"}]
    if label_like:
        return label_like[0]

    raise ValueError(f"Could not infer label column. Available columns include: {list(df.columns)[:30]}")


def make_binary_labels(series: pd.Series, dataset_name: str) -> np.ndarray:
    s = series.astype(str).str.strip().str.lower()

    if dataset_name == "cic":
        benign_tokens = {"benign", "normal"}
        y = (~s.isin(benign_tokens)).astype(np.float32).to_numpy()
        if not np.isin(np.unique(y), [0.0, 1.0]).all():
            raise ValueError("CIC labels are not binary after mapping.")
        return y

    if dataset_name == "unsw":
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() > 0.95:
            y = (numeric.fillna(0).astype(int) > 0).astype(np.float32).to_numpy()
            if not np.isin(np.unique(y), [0.0, 1.0]).all():
                raise ValueError("UNSW numeric labels are not binary after mapping.")
            return y

        benign_tokens = {"normal", "benign"}
        y = (~s.isin(benign_tokens)).astype(np.float32).to_numpy()
        if not np.isin(np.unique(y), [0.0, 1.0]).all():
            raise ValueError("UNSW text labels are not binary after mapping.")
        return y

    raise ValueError(f"Unsupported dataset name: {dataset_name}")


def split_features_labels(df: pd.DataFrame, dataset_name: str) -> Tuple[pd.DataFrame, np.ndarray, str]:
    if dataset_name == "cic":
        label_col = infer_label_column(df, ["label"])
    elif dataset_name == "unsw":
        try:
            label_col = infer_label_column(df, ["label"])
        except ValueError:
            label_col = infer_label_column(df, ["attack_cat"])
    else:
        raise ValueError(dataset_name)

    y = make_binary_labels(df[label_col], dataset_name=dataset_name)
    X = df.drop(columns=[label_col]).copy()

    drop_candidates = [
        "id", "flow_id", "timestamp", "src_ip", "dst_ip",
        "source_ip", "destination_ip", "srcip", "dstip"
    ]
    existing = [c for c in drop_candidates if c in X.columns]
    if existing:
        X = X.drop(columns=existing)

    # Some CIC/UNSW exports load numeric fields as pandas string dtype on certain environments.
    # Coerce numeric-like columns back to numbers while leaving true categorical columns unchanged.
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col]):
            continue
        coerced = pd.to_numeric(X[col], errors="coerce")
        if float(coerced.notna().mean()) >= 0.80:
            X[col] = coerced.astype(np.float32)

    return X, y, label_col


def _schema_agnostic_numeric_matrix(df: pd.DataFrame) -> np.ndarray:
    numeric_df = df.select_dtypes(include=[np.number, "bool"]).copy()

    if numeric_df.shape[1] == 0:
        raise ValueError("No numeric columns found after preprocessing.")

    X = numeric_df.to_numpy(dtype=np.float32, copy=True)
    X[~np.isfinite(X)] = np.nan

    nan_mask = np.isnan(X)
    valid_count = (~nan_mask).sum(axis=1).astype(np.float32)
    total_count = np.full(X.shape[0], X.shape[1], dtype=np.float32)
    nan_fraction = (nan_mask.sum(axis=1) / np.maximum(total_count, 1)).astype(np.float32)
    X_stats = X.copy()
    X_stats[valid_count == 0] = 0.0

    safe = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    zero_fraction = (safe == 0).sum(axis=1).astype(np.float32) / np.maximum(total_count, 1)
    nonzero_fraction = (safe != 0).sum(axis=1).astype(np.float32) / np.maximum(total_count, 1)
    positive_fraction = (safe > 0).sum(axis=1).astype(np.float32) / np.maximum(total_count, 1)
    negative_fraction = (safe < 0).sum(axis=1).astype(np.float32) / np.maximum(total_count, 1)

    mean = np.nanmean(X_stats, axis=1).astype(np.float32)
    std = np.nanstd(X_stats, axis=1).astype(np.float32)
    minv = np.nanmin(X_stats, axis=1).astype(np.float32)
    q25 = np.nanpercentile(X_stats, 25, axis=1).astype(np.float32)
    median = np.nanmedian(X_stats, axis=1).astype(np.float32)
    q75 = np.nanpercentile(X_stats, 75, axis=1).astype(np.float32)
    maxv = np.nanmax(X_stats, axis=1).astype(np.float32)
    sumv = np.nansum(X, axis=1).astype(np.float32)
    l1 = np.nansum(np.abs(X), axis=1).astype(np.float32)
    l2 = np.sqrt(np.nansum(X ** 2, axis=1)).astype(np.float32)
    iqr = (q75 - q25).astype(np.float32)
    abs_safe = np.abs(safe).astype(np.float32)
    mean_abs = np.mean(abs_safe, axis=1).astype(np.float32)
    max_abs = np.max(abs_safe, axis=1).astype(np.float32)
    log_abs_mean = np.log1p(mean_abs).astype(np.float32)

    feats = np.column_stack([
        valid_count,
        nan_fraction,
        zero_fraction,
        nonzero_fraction,
        positive_fraction,
        negative_fraction,
        mean,
        std,
        minv,
        q25,
        median,
        q75,
        maxv,
        sumv,
        l1,
        l2,
        iqr,
        mean_abs,
        max_abs,
        log_abs_mean,
    ]).astype(np.float32)

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


def _first_existing_column(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for name in names:
        if name in df.columns:
            return df[name]
    return None


def _numeric_values(df: pd.DataFrame, names: list[str], default: float = 0.0) -> np.ndarray:
    series = _first_existing_column(df, names)
    if series is None:
        return np.full(len(df), default, dtype=np.float32)
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(values, nan=default, posinf=default, neginf=default).astype(np.float32)


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return (num / np.maximum(den, 1e-6)).astype(np.float32)


def _protocol_values(df: pd.DataFrame) -> np.ndarray:
    series = _first_existing_column(df, ["protocol", "proto"])
    if series is None:
        return np.zeros(len(df), dtype=np.float32)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.80:
        values = numeric.fillna(0).to_numpy(dtype=np.float32)
        return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    proto_map = {
        "icmp": 1.0,
        "tcp": 6.0,
        "udp": 17.0,
        "gre": 47.0,
        "esp": 50.0,
        "ah": 51.0,
        "ospf": 89.0,
        "sctp": 132.0,
    }
    text = series.astype(str).str.strip().str.lower()
    return text.map(proto_map).fillna(0.0).to_numpy(dtype=np.float32)


def _common_flow_matrix(df: pd.DataFrame) -> np.ndarray:
    duration = _numeric_values(df, ["flow_duration", "dur"])
    # CIC duration is in microseconds; UNSW duration is seconds. Log compression and scaling
    # make the mixed units usable without hard-coding dataset identity at model time.
    protocol = _protocol_values(df)
    dst_port = _numeric_values(df, ["dst_port", "dport", "ct_dst_sport_ltm"])

    fwd_pkts = _numeric_values(df, ["tot_fwd_pkts", "spkts"])
    bwd_pkts = _numeric_values(df, ["tot_bwd_pkts", "dpkts"])
    total_pkts = fwd_pkts + bwd_pkts
    fwd_bytes = _numeric_values(df, ["totlen_fwd_pkts", "subflow_fwd_byts", "sbytes"])
    bwd_bytes = _numeric_values(df, ["totlen_bwd_pkts", "subflow_bwd_byts", "dbytes"])
    total_bytes = fwd_bytes + bwd_bytes

    fwd_pkt_mean = _numeric_values(df, ["fwd_pkt_len_mean", "fwd_seg_size_avg", "smean"])
    bwd_pkt_mean = _numeric_values(df, ["bwd_pkt_len_mean", "bwd_seg_size_avg", "dmean"])
    bytes_per_packet = _safe_ratio(total_bytes, total_pkts)
    packet_rate = _numeric_values(df, ["flow_pkts_s", "rate"])
    byte_rate = _numeric_values(df, ["flow_byts_s"])
    if np.all(byte_rate == 0):
        byte_rate = _numeric_values(df, ["sload"]) + _numeric_values(df, ["dload"])

    fwd_iat = _numeric_values(df, ["fwd_iat_mean", "sinpkt"])
    bwd_iat = _numeric_values(df, ["bwd_iat_mean", "dinpkt"])
    flow_iat = _numeric_values(df, ["flow_iat_mean"])
    jitter_or_iat_std = _numeric_values(df, ["flow_iat_std"])
    if np.all(jitter_or_iat_std == 0):
        jitter_or_iat_std = _numeric_values(df, ["sjit"]) + _numeric_values(df, ["djit"])

    src_ttl = _numeric_values(df, ["sttl"])
    dst_ttl = _numeric_values(df, ["dttl"])
    src_loss = _numeric_values(df, ["sloss"])
    dst_loss = _numeric_values(df, ["dloss"])
    src_window = _numeric_values(df, ["init_fwd_win_byts", "swin"])
    dst_window = _numeric_values(df, ["init_bwd_win_byts", "dwin"])
    tcp_rtt = _numeric_values(df, ["tcprtt"])
    synack = _numeric_values(df, ["synack"])
    ackdat = _numeric_values(df, ["ackdat"])
    active_mean = _numeric_values(df, ["active_mean"])
    idle_mean = _numeric_values(df, ["idle_mean"])
    down_up_ratio = _numeric_values(df, ["down_up_ratio"])

    syn_flag = _numeric_values(df, ["syn_flag_cnt"])
    ack_flag = _numeric_values(df, ["ack_flag_cnt"])
    rst_flag = _numeric_values(df, ["rst_flag_cnt"])
    fin_flag = _numeric_values(df, ["fin_flag_cnt"])
    psh_flag = _numeric_values(df, ["psh_flag_cnt"])
    state_ttl = _numeric_values(df, ["ct_state_ttl"])
    ct_srv_src = _numeric_values(df, ["ct_srv_src"])
    ct_dst_ltm = _numeric_values(df, ["ct_dst_ltm"])
    ct_src_ltm = _numeric_values(df, ["ct_src_ltm"])
    ct_srv_dst = _numeric_values(df, ["ct_srv_dst"])

    features = np.column_stack(
        [
            _signed_log1p(duration),
            protocol,
            _signed_log1p(dst_port),
            _signed_log1p(fwd_pkts),
            _signed_log1p(bwd_pkts),
            _signed_log1p(total_pkts),
            _signed_log1p(fwd_bytes),
            _signed_log1p(bwd_bytes),
            _signed_log1p(total_bytes),
            _signed_log1p(fwd_pkt_mean),
            _signed_log1p(bwd_pkt_mean),
            _signed_log1p(bytes_per_packet),
            _signed_log1p(packet_rate),
            _signed_log1p(byte_rate),
            _signed_log1p(fwd_iat),
            _signed_log1p(bwd_iat),
            _signed_log1p(flow_iat),
            _signed_log1p(jitter_or_iat_std),
            src_ttl,
            dst_ttl,
            _signed_log1p(src_loss),
            _signed_log1p(dst_loss),
            _signed_log1p(src_window),
            _signed_log1p(dst_window),
            _signed_log1p(tcp_rtt),
            _signed_log1p(synack),
            _signed_log1p(ackdat),
            _signed_log1p(active_mean),
            _signed_log1p(idle_mean),
            down_up_ratio,
            syn_flag,
            ack_flag,
            rst_flag,
            fin_flag,
            psh_flag,
            state_ttl,
            _signed_log1p(ct_srv_src),
            _signed_log1p(ct_dst_ltm),
            _signed_log1p(ct_src_ltm),
            _signed_log1p(ct_srv_dst),
        ]
    ).astype(np.float32)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _numeric_hash_matrix(df: pd.DataFrame, hash_bins: int) -> np.ndarray:
    if hash_bins <= 0:
        return np.zeros((len(df), 0), dtype=np.float32)

    numeric_df = df.select_dtypes(include=[np.number, "bool"]).copy()
    if numeric_df.shape[1] == 0:
        return np.zeros((len(df), hash_bins), dtype=np.float32)

    out = np.zeros((len(df), hash_bins), dtype=np.float32)
    for col in numeric_df.columns:
        digest = hashlib.blake2b(str(col).encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % hash_bins
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        values = pd.to_numeric(numeric_df[col], errors="coerce").to_numpy(dtype=np.float32, copy=True)
        out[:, bucket] += sign * _signed_log1p(values)

    out /= np.sqrt(max(float(numeric_df.shape[1]), 1.0))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _aligned_numeric_matrix(df: pd.DataFrame, numeric_columns: list[str]) -> np.ndarray:
    """
    Dataset-specific raw numeric representation with train-fitted column alignment.

    The column list must come only from the training split. Validation/test frames are
    reindexed to that schema, missing columns are filled with zero, and labels are not
    used to choose features.
    """
    if not numeric_columns:
        return np.zeros((len(df), 0), dtype=np.float32)

    aligned = pd.DataFrame(index=df.index)
    for col in numeric_columns:
        if col in df.columns:
            aligned[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            aligned[col] = 0.0
    values = aligned.to_numpy(dtype=np.float32, copy=True)
    values[~np.isfinite(values)] = 0.0
    return _signed_log1p(values).astype(np.float32)


def _effective_hash_bins(feature_mode: str, hash_bins: int) -> int:
    if feature_mode in {"hybrid_summary_numeric", "raw_numeric_projected", "hashed_numeric_sketch"}:
        return max(int(hash_bins), 1)
    return 0


def _raw_feature_matrix(
    df: pd.DataFrame,
    feature_mode: str,
    hash_bins: int,
    numeric_columns: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    if feature_mode == "schema_summary":
        return _schema_agnostic_numeric_matrix(df), SCHEMA_AGNOSTIC_FEATURES.copy()

    if feature_mode == "numeric_common":
        return _common_flow_matrix(df), COMMON_FLOW_FEATURES.copy()

    if feature_mode == "hybrid_summary_numeric":
        effective_hash_bins = _effective_hash_bins(feature_mode, hash_bins)
        parts = [_schema_agnostic_numeric_matrix(df), _common_flow_matrix(df)]
        names = SCHEMA_AGNOSTIC_FEATURES.copy() + COMMON_FLOW_FEATURES.copy()
        if effective_hash_bins > 0:
            parts.append(_numeric_hash_matrix(df, effective_hash_bins))
            names.extend([f"hashed_numeric_{i:02d}" for i in range(effective_hash_bins)])
        return np.concatenate(parts, axis=1).astype(np.float32), names

    if feature_mode == "hashed_numeric_sketch":
        effective_hash_bins = _effective_hash_bins(feature_mode, hash_bins)
        return _numeric_hash_matrix(df, effective_hash_bins), [
            f"hashed_numeric_{i:02d}" for i in range(effective_hash_bins)
        ]

    if feature_mode == "raw_numeric_projected":
        effective_hash_bins = _effective_hash_bins(feature_mode, hash_bins)
        parts = [_schema_agnostic_numeric_matrix(df), _numeric_hash_matrix(df, effective_hash_bins)]
        names = SCHEMA_AGNOSTIC_FEATURES.copy() + [
            f"projected_numeric_{i:02d}" for i in range(effective_hash_bins)
        ]
        return np.concatenate(parts, axis=1).astype(np.float32), names

    if feature_mode == "dataset_specific_with_alignment":
        if numeric_columns is None:
            numeric_columns = df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        matrix = _aligned_numeric_matrix(df, numeric_columns)
        names = [f"aligned_numeric::{name}" for name in numeric_columns]
        return matrix, names

    raise ValueError(
        f"Unsupported feature_mode. Expected one of: {', '.join(FEATURE_MODES)}."
    )


def build_feature_bundle(
    train_df: pd.DataFrame,
    feature_mode: str = "schema_summary",
    hash_bins: int = 0,
) -> Tuple[np.ndarray, FeatureBundle]:
    numeric_columns = None
    if feature_mode == "dataset_specific_with_alignment":
        numeric_columns = train_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    effective_hash_bins = _effective_hash_bins(feature_mode, hash_bins)
    raw, feature_names = _raw_feature_matrix(
        train_df,
        feature_mode=feature_mode,
        hash_bins=effective_hash_bins,
        numeric_columns=numeric_columns,
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(raw).astype(np.float32)
    bundle = FeatureBundle(
        scaler=scaler,
        feature_names=feature_names,
        feature_mode=feature_mode,
        hash_bins=effective_hash_bins,
        numeric_columns=numeric_columns,
    )
    return scaled, bundle


def transform_features(bundle: FeatureBundle, df: pd.DataFrame) -> np.ndarray:
    raw, _ = _raw_feature_matrix(
        df,
        feature_mode=bundle.feature_mode,
        hash_bins=bundle.hash_bins,
        numeric_columns=bundle.numeric_columns,
    )
    scaled = bundle.scaler.transform(raw).astype(np.float32)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return scaled


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def load_dataset(path: Path, dataset_name: str, nrows: int | None, seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    df = normalize_columns(read_table_sampled(path, nrows=nrows, seed=seed))
    X, y, _ = split_features_labels(df, dataset_name=dataset_name)
    y_int = y.astype(np.int32)
    print(
        f"[Sampling] {dataset_name} file={path.name} rows={len(y_int)} "
        f"class_counts(0/1)=({int((y_int == 0).sum())}/{int((y_int == 1).sum())})"
    )
    return X, y


def load_cic(
    cic_train_path: Path,
    cic_test_path: Path,
    train_rows: int | None,
    test_rows: int | None,
    seed: int = 42,
):
    X_train, y_train = load_dataset(cic_train_path, "cic", train_rows, seed=seed)
    X_test, y_test = load_dataset(cic_test_path, "cic", test_rows, seed=seed + 1)
    return X_train, y_train, X_test, y_test


def load_unsw(
    unsw_train_path: Path,
    unsw_test_path: Path,
    train_rows: int | None,
    test_rows: int | None,
    seed: int = 42,
):
    X_train, y_train = load_dataset(unsw_train_path, "unsw", train_rows, seed=seed + 2)
    X_test, y_test = load_dataset(unsw_test_path, "unsw", test_rows, seed=seed + 3)
    return X_train, y_train, X_test, y_test


def build_feature_info(
    X_cic_train_df: pd.DataFrame,
    X_unsw_train_df: pd.DataFrame,
    feature_bundle: FeatureBundle,
) -> Dict[str, object]:
    return {
        "mode": feature_bundle.feature_mode,
        "hash_bins": feature_bundle.hash_bins,
        "num_input_features": len(feature_bundle.feature_names),
        "input_features": feature_bundle.feature_names,
        "feature_families": {
            "schema_summary": len(SCHEMA_AGNOSTIC_FEATURES)
            if feature_bundle.feature_mode in {"schema_summary", "hybrid_summary_numeric", "raw_numeric_projected"}
            else 0,
            "common_flow": len(COMMON_FLOW_FEATURES)
            if feature_bundle.feature_mode in {"numeric_common", "hybrid_summary_numeric"}
            else 0,
            "hashed_numeric": feature_bundle.hash_bins
            if feature_bundle.feature_mode in {"hybrid_summary_numeric", "hashed_numeric_sketch"}
            else 0,
            "projected_numeric": feature_bundle.hash_bins
            if feature_bundle.feature_mode == "raw_numeric_projected"
            else 0,
            "aligned_numeric": len(feature_bundle.numeric_columns or [])
            if feature_bundle.feature_mode == "dataset_specific_with_alignment"
            else 0,
        },
        "aligned_numeric_columns": feature_bundle.numeric_columns or [],
        "cic_train_numeric_columns": int(X_cic_train_df.select_dtypes(include=[np.number, "bool"]).shape[1]),
        "unsw_train_numeric_columns": int(X_unsw_train_df.select_dtypes(include=[np.number, "bool"]).shape[1]),
    }


def stratified_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_size,
        random_state=seed,
        stratify=y.astype(np.int32),
    )
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def stratified_dataframe_train_val_split(
    X_df: pd.DataFrame,
    y: np.ndarray,
    val_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Split raw feature frames before fitting scalers or feature bundles.

    This keeps validation statistics out of preprocessing and makes validation-only
    threshold/calibration claims cleaner for peer review.
    """
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_size,
        random_state=seed,
        stratify=y.astype(np.int32),
    )
    return (
        X_df.iloc[train_idx].reset_index(drop=True),
        X_df.iloc[val_idx].reset_index(drop=True),
        y[train_idx],
        y[val_idx],
    )


def class_balance_info(y: np.ndarray, name: str) -> Dict[str, float | int | str]:
    y_int = y.astype(np.int32)
    total = int(y_int.shape[0])
    pos = int((y_int == 1).sum())
    neg = int((y_int == 0).sum())
    return {
        "name": name,
        "total_rows": total,
        "positive_rows": pos,
        "negative_rows": neg,
        "positive_fraction": float(pos / total if total else 0.0),
        "negative_fraction": float(neg / total if total else 0.0),
    }


def summarize_feature_matrix(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    dataset_name: str,
) -> Dict[str, object]:
    y_int = y.astype(np.int32)
    summary: Dict[str, object] = {
        "dataset": dataset_name,
        "num_rows": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "global_mean": float(np.mean(X)),
        "global_std": float(np.std(X)),
        "features": [],
    }
    for i, feat in enumerate(feature_names):
        col = X[:, i]
        feat_info = {
            "name": feat,
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "mean_class_0": float(np.mean(col[y_int == 0])) if (y_int == 0).any() else 0.0,
            "mean_class_1": float(np.mean(col[y_int == 1])) if (y_int == 1).any() else 0.0,
        }
        summary["features"].append(feat_info)
    return summary


def feature_drift_report(
    source: np.ndarray,
    target: np.ndarray,
    feature_names: list[str],
    source_name: str,
    target_name: str,
    top_k: int = 20,
) -> Dict[str, object]:
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)
    source_std = np.std(source, axis=0)
    standardized_shift = np.abs(target_mean - source_mean) / np.maximum(source_std, 1e-6)
    order = np.argsort(-standardized_shift)[: min(top_k, len(feature_names))]
    return {
        "source": source_name,
        "target": target_name,
        "num_features": int(source.shape[1]),
        "mean_abs_standardized_shift": float(np.mean(standardized_shift)),
        "max_abs_standardized_shift": float(np.max(standardized_shift)),
        "top_shifted_features": [
            {
                "name": feature_names[int(i)],
                "source_mean": float(source_mean[int(i)]),
                "target_mean": float(target_mean[int(i)]),
                "source_std": float(source_std[int(i)]),
                "abs_standardized_shift": float(standardized_shift[int(i)]),
            }
            for i in order
        ],
    }
