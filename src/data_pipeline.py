"""Data preprocessing pipeline for NASA C-MAPSS turbofan RUL estimation.

Implements zero-leakage engine-level splitting, training-only Min-Max
normalization, piece-wise linear RUL target labeling, and sequence-to-point
sliding-window tensor generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

INDEX_COLS = ["unit_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Constant / near-constant sensors in FD001 identified during EDA
DROP_SENSORS_FD001 = ["s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"]
INFORMATIVE_SENSORS_FD001 = [s for s in SENSOR_COLS if s not in DROP_SENSORS_FD001]


def load_cmapss_data(
    raw_dir: Path, subset: str = "FD001"
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load raw train, test, and test RUL files for a C-MAPSS subset."""
    train_path = raw_dir / f"train_{subset}.txt"
    test_path = raw_dir / f"test_{subset}.txt"
    rul_path = raw_dir / f"RUL_{subset}.txt"

    for path in (train_path, test_path, rul_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Missing dataset file: {path}. Run ./scripts/download_data.sh first."
            )

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=ALL_COLS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=ALL_COLS)
    rul_test = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])["RUL"].to_numpy(
        dtype=np.float32
    )
    return train_df, test_df, rul_test


def add_piecewise_rul(df: pd.DataFrame, rul_cap: int = 125) -> pd.DataFrame:
    """Compute piece-wise linear RUL = min(max_cycle - cycle, rul_cap) per engine."""
    out = df.copy()
    max_cycles = out.groupby("unit_id")["cycle"].transform("max")
    out["RUL"] = (max_cycles - out["cycle"]).clip(upper=rul_cap).astype(np.float32)
    return out


def split_engines(
    train_df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split training data strictly by unique unit_id to prevent data leakage."""
    unit_ids = np.sort(train_df["unit_id"].unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unit_ids)

    n_val = max(1, int(round(len(unit_ids) * val_ratio)))
    val_ids = np.sort(shuffled[:n_val])
    tr_ids = np.sort(shuffled[n_val:])

    tr_df = train_df[train_df["unit_id"].isin(tr_ids)].reset_index(drop=True)
    val_df = train_df[train_df["unit_id"].isin(val_ids)].reset_index(drop=True)
    return tr_df, val_df, tr_ids, val_ids


def fit_transform_sensors(
    tr_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """Fit MinMaxScaler on training engines only and transform all splits."""
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))

    tr_scaled = tr_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    tr_scaled[feature_cols] = scaler.fit_transform(tr_df[feature_cols])
    val_scaled[feature_cols] = scaler.transform(val_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])
    return tr_scaled, val_scaled, test_scaled, scaler


def build_sliding_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = 30,
    stride: int = 1,
    is_test: bool = False,
    test_rul: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment engine trajectories into 3D sequence-to-point windows (N, T, F)."""
    windows: list[np.ndarray] = []
    targets: list[float] = []

    grouped = df.sort_values(["unit_id", "cycle"]).groupby("unit_id", sort=True)

    if is_test:
        if test_rul is None:
            raise ValueError("test_rul must be provided when is_test=True.")
        if len(grouped) != len(test_rul):
            raise ValueError(
                f"Test engine count ({len(grouped)}) does not match RUL count ({len(test_rul)})."
            )
        for idx, (_, group) in enumerate(grouped):
            values = group[feature_cols].to_numpy(dtype=np.float32)
            if len(values) < window_size:
                raise ValueError(
                    f"Test engine has {len(values)} cycles, fewer than window_size={window_size}."
                )
            windows.append(values[-window_size:])
            targets.append(float(test_rul[idx]))
    else:
        for _, group in grouped:
            values = group[feature_cols].to_numpy(dtype=np.float32)
            ruls = group["RUL"].to_numpy(dtype=np.float32)
            if len(values) < window_size:
                continue
            for end in range(window_size, len(values) + 1, stride):
                windows.append(values[end - window_size : end])
                targets.append(float(ruls[end - 1]))

    X = np.asarray(windows, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    return X, y


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the full preprocessing pipeline and save artifacts to disk."""
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset != "FD001":
        raise NotImplementedError(
            "Currently only FD001 is supported in this pipeline (FD002 requires regime clustering)."
        )

    feature_cols = INFORMATIVE_SENSORS_FD001
    print(f"[1/5] Loading {args.dataset} from {raw_dir}...")
    train_raw, test_raw, rul_test = load_cmapss_data(raw_dir, args.dataset)

    print(f"[2/5] Applying piece-wise linear RUL labeling (cap={args.rul_cap})...")
    train_labeled = add_piecewise_rul(train_raw, rul_cap=args.rul_cap)

    print(f"[3/5] Splitting engines (val_ratio={args.val_ratio}, seed={args.seed})...")
    tr_df, val_df, tr_ids, val_ids = split_engines(
        train_labeled, val_ratio=args.val_ratio, seed=args.seed
    )
    assert len(set(tr_ids).intersection(set(val_ids))) == 0, "Engine leakage detected!"
    print(f"      Train engines: {len(tr_ids)} | Val engines: {len(val_ids)} | Test engines: {test_raw['unit_id'].nunique()}")

    print(f"[4/5] Fitting MinMaxScaler on training engines only ({len(feature_cols)} sensors)...")
    tr_scaled, val_scaled, test_scaled, scaler = fit_transform_sensors(
        tr_df, val_df, test_raw, feature_cols
    )

    print(f"[5/5] Building sliding windows (T={args.window_size}, stride={args.stride})...")
    X_train, y_train = build_sliding_windows(
        tr_scaled, feature_cols, window_size=args.window_size, stride=args.stride
    )
    X_val, y_val = build_sliding_windows(
        val_scaled, feature_cols, window_size=args.window_size, stride=args.stride
    )
    X_test, y_test = build_sliding_windows(
        test_scaled,
        feature_cols,
        window_size=args.window_size,
        is_test=True,
        test_rul=rul_test,
    )

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_test.npy", y_test)
    joblib.dump(scaler, out_dir / "scaler.joblib")

    metadata = {
        "dataset": args.dataset,
        "window_size": args.window_size,
        "stride": args.stride,
        "rul_cap": args.rul_cap,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "dropped_sensors": DROP_SENSORS_FD001,
        "feature_cols": feature_cols,
        "train_unit_ids": tr_ids.tolist(),
        "val_unit_ids": val_ids.tolist(),
        "shapes": {
            "X_train": list(X_train.shape),
            "y_train": list(y_train.shape),
            "X_val": list(X_val.shape),
            "y_val": list(y_val.shape),
            "X_test": list(X_test.shape),
            "y_test": list(y_test.shape),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print("\nSaved processed tensors:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}, y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"  Output directory: {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess NASA C-MAPSS dataset.")
    parser.add_argument("--dataset", type=str, default="FD001", help="C-MAPSS subset (default: FD001)")
    parser.add_argument("--window-size", type=int, default=30, help="Sliding window length T (default: 30)")
    parser.add_argument("--stride", type=int, default=1, help="Sliding window stride (default: 1)")
    parser.add_argument("--rul-cap", type=int, default=125, help="Piece-wise RUL upper cap (default: 125)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Engine-level validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for engine split")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="Raw dataset directory")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Processed output directory")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
