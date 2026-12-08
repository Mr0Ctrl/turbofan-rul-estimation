"""End-to-end training, evaluation, stage-wise error analysis, and profiling.

Trains and benchmarks:
1. Random Forest Regressor (statistical window features)
2. Support Vector Regressor (RBF-SVR with StandardScaler)
3. 1D-CNN (PyTorch, MSELoss)
4. Bi-LSTM (PyTorch, NASAAsymmetricLoss)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

from models_ann import (
    BiLSTMRegressor,
    CNN1DRegressor,
    NASAAsymmetricLoss,
    count_trainable_params,
    predict_torch_model,
    train_torch_model,
)
from models_baseline import (
    build_random_forest,
    build_svr,
    predict_baseline_model,
    save_baseline_model,
    train_baseline_model,
)

sns.set_theme(style="whitegrid", context="notebook")


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_pred - y_true)))


def compute_nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute NASA asymmetric scoring function S (lower is better)."""
    diff = y_pred - y_true
    scores = np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def evaluate_stage_wise(
    model_name: str, y_true: np.ndarray, y_pred: np.ndarray
) -> list[dict[str, object]]:
    """Evaluate RMSE, MAE, and NASA Score across early, mid, and late RUL stages."""
    stages = [
        ("Early (>80)", y_true > 80),
        ("Mid (30-80)", (y_true >= 30) & (y_true <= 80)),
        ("Late (<30)", y_true < 30),
    ]
    rows: list[dict[str, object]] = []
    for stage_name, mask in stages:
        if not np.any(mask):
            continue
        yt, yp = y_true[mask], y_pred[mask]
        rows.append(
            {
                "model": model_name,
                "stage": stage_name,
                "n_engines": int(np.sum(mask)),
                "rmse": round(compute_rmse(yt, yp), 4),
                "mae": round(compute_mae(yt, yp), 4),
                "nasa_score": round(compute_nasa_score(yt, yp), 2),
            }
        )
    return rows


def profile_cpu_latency_ms(predict_single_fn, sample: np.ndarray, n_runs: int = 200) -> float:
    """Measure average single-window inference latency in milliseconds on CPU."""
    for _ in range(10):  # Warmup
        predict_single_fn(sample)
    start = time.perf_counter()
    for _ in range(n_runs):
        predict_single_fn(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / n_runs


def plot_training_curves(histories: dict[str, dict[str, list[float]]], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(histories), figsize=(6 * len(histories), 4))
    if len(histories) == 1:
        axes = [axes]
    for ax, (name, hist) in zip(axes, histories.items()):
        ax.plot(hist["train_loss"], label="Train Loss")
        ax.plot(hist["val_loss"], label="Val Loss")
        ax.set_title(f"{name} Training Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_predictions_vs_truth(
    y_true: np.ndarray, predictions: dict[str, np.ndarray], fig_dir: Path
) -> None:
    order = np.argsort(y_true)
    y_sorted = y_true[order]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.plot(y_sorted, label="True RUL", color="black", linewidth=2)
        ax.plot(y_pred[order], label="Predicted RUL", color="tab:blue", alpha=0.8)
        ax.set_title(name)
        ax.set_xlabel("Test Engine (sorted by true RUL)")
        ax.set_ylabel("RUL (cycles)")
        ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "predictions_vs_truth.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_comparison(summary_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metric, title in zip(
        axes,
        ["rmse", "mae", "nasa_score"],
        ["Test RMSE (Lower Better)", "Test MAE (Lower Better)", "NASA Score (Lower Better)"],
    ):
        sns.barplot(data=summary_df, x="model", y=metric, hue="model", legend=False, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(fig_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_stage_wise_rmse(stage_df: pd.DataFrame, fig_dir: Path) -> None:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=stage_df, x="stage", y="rmse", hue="model")
    plt.title("Stage-Wise Degradation RMSE (Early / Mid / Late RUL)")
    plt.xlabel("Degradation Stage")
    plt.ylabel("RMSE (cycles)")
    plt.tight_layout()
    plt.savefig(fig_dir / "stage_wise_rmse.png", dpi=150, bbox_inches="tight")
    plt.close()


def main(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    fig_dir = results_dir / "figures"
    ckpt_dir = results_dir / "checkpoints"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")

    n_features = X_train.shape[2]
    single_sample = X_test[:1]

    summary_rows: list[dict[str, object]] = []
    stage_rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}
    histories: dict[str, dict[str, list[float]]] = {}

    # 1. Baseline ML Models
    for name, builder in [
        ("RandomForest", build_random_forest),
        ("SVR_RBF", build_svr),
    ]:
        print(f"\nTraining {name}...")
        res = train_baseline_model(name, builder(), X_train, y_train)
        y_pred = predict_baseline_model(res.model, X_test)
        ckpt_path = save_baseline_model(res.model, ckpt_dir / f"{name.lower()}.joblib")
        size_kb = ckpt_path.stat().st_size / 1024.0
        latency_ms = profile_cpu_latency_ms(
            lambda s, m=res.model: predict_baseline_model(m, s), single_sample
        )

        predictions[name] = y_pred
        stage_rows.extend(evaluate_stage_wise(name, y_test, y_pred))
        summary_rows.append(
            {
                "model": name,
                "rmse": round(compute_rmse(y_test, y_pred), 4),
                "mae": round(compute_mae(y_test, y_pred), 4),
                "nasa_score": round(compute_nasa_score(y_test, y_pred), 2),
                "params": "N/A",
                "train_sec": round(res.train_seconds, 2),
                "size_kb": round(size_kb, 1),
                "cpu_latency_ms": round(latency_ms, 3),
            }
        )

    # 2. Deep Learning Models (1D-CNN with MSE, Bi-LSTM with NASA Asymmetric Loss)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining PyTorch models on device: {device}")

    ann_specs = [
        ("1D-CNN (MSE)", CNN1DRegressor(n_features=n_features), nn.MSELoss()),
        ("Bi-LSTM (NASA)", BiLSTMRegressor(n_features=n_features), NASAAsymmetricLoss()),
    ]
    for name, model, criterion in ann_specs:
        print(f"Training {name}...")
        ckpt_file = ckpt_dir / f"{name.split()[0].lower().replace('-', '_')}.pt"
        res = train_torch_model(
            name=name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            criterion=criterion,
            epochs=args.epochs,
            batch_size=args.batch_size,
            checkpoint_path=ckpt_file,
            device=device,
        )
        y_pred = predict_torch_model(res.model, X_test, device=device)
        histories[name] = res.history

        # Profile single-window latency on CPU for fair edge-deployment comparison
        cpu_model = res.model.to(torch.device("cpu"))
        cpu_sample = torch.from_numpy(single_sample)
        cpu_model.eval()
        with torch.no_grad():
            latency_ms = profile_cpu_latency_ms(lambda s: cpu_model(s), cpu_sample)

        size_kb = ckpt_file.stat().st_size / 1024.0
        predictions[name] = y_pred
        stage_rows.extend(evaluate_stage_wise(name, y_test, y_pred))
        summary_rows.append(
            {
                "model": name,
                "rmse": round(compute_rmse(y_test, y_pred), 4),
                "mae": round(compute_mae(y_test, y_pred), 4),
                "nasa_score": round(compute_nasa_score(y_test, y_pred), 2),
                "params": count_trainable_params(cpu_model),
                "train_sec": round(res.train_seconds, 2),
                "size_kb": round(size_kb, 1),
                "cpu_latency_ms": round(latency_ms, 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    stage_df = pd.DataFrame(stage_rows)
    summary_df.to_csv(results_dir / "metrics_summary.csv", index=False)
    stage_df.to_csv(results_dir / "stage_metrics.csv", index=False)

    plot_training_curves(histories, fig_dir)
    plot_predictions_vs_truth(y_test, predictions, fig_dir)
    plot_model_comparison(summary_df, fig_dir)
    plot_stage_wise_rmse(stage_df, fig_dir)

    print("\n=== Benchmark Summary (Test FD001) ===")
    print(summary_df.to_string(index=False))
    print("\n=== Stage-Wise Degradation Breakdown ===")
    print(stage_df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and benchmark RUL models.")
    parser.add_argument("--dataset", type=str, default="FD001", help="Dataset subset label")
    parser.add_argument("--epochs", type=int, default=100, help="Max training epochs for PyTorch models")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for PyTorch models")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Processed tensors dir")
    parser.add_argument("--results-dir", type=str, default="results", help="Results output dir")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
