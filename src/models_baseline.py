"""Conventional machine learning baseline models for turbofan RUL estimation.

Transforms 3D sliding-window tensors (N, T, F) into 2D statistical feature
vectors (mean, std, min, max, linear slope per sensor) and trains Random Forest
and Support Vector Regression (SVR) models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def extract_window_features(X: np.ndarray) -> np.ndarray:
    """Aggregate (N, T, F) windows into (N, 5 * F) statistical features.

    For each sensor channel over the T-cycle window, computes:
    mean, std, min, max, and ordinary least-squares linear slope.
    """
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, F), got shape {X.shape}.")

    n_samples, window_size, n_features = X.shape

    mean = X.mean(axis=1)
    std = X.std(axis=1)
    min_val = X.min(axis=1)
    max_val = X.max(axis=1)

    # Vectorized OLS slope over time index t = 0, ..., T-1
    t = np.arange(window_size, dtype=np.float32)
    t_centered = t - t.mean()
    denom = float(np.sum(t_centered ** 2))
    x_centered = X - mean[:, None, :]
    slope = np.sum(x_centered * t_centered[None, :, None], axis=1) / denom

    features = np.concatenate([mean, std, min_val, max_val, slope], axis=1)
    assert features.shape == (n_samples, 5 * n_features)
    return features.astype(np.float32)


@dataclass
class BaselineTrainResult:
    """Container for a trained sklearn baseline model and training duration."""

    name: str
    model: object
    train_seconds: float


def build_random_forest(
    n_estimators: int = 200,
    max_depth: int = 12,
    min_samples_leaf: int = 5,
    seed: int = 42,
) -> RandomForestRegressor:
    """Create a Random Forest regressor baseline."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=seed,
    )


def build_svr(c_param: float = 10.0, epsilon: float = 1.0) -> Pipeline:
    """Create an RBF-kernel SVR wrapped with StandardScaler."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=c_param, epsilon=epsilon)),
        ]
    )


def train_baseline_model(
    name: str,
    model: object,
    X_train_windows: np.ndarray,
    y_train: np.ndarray,
) -> BaselineTrainResult:
    """Extract window statistics and fit a baseline sklearn regressor."""
    X_feat = extract_window_features(X_train_windows)
    start = time.perf_counter()
    model.fit(X_feat, y_train)
    elapsed = time.perf_counter() - start
    return BaselineTrainResult(name=name, model=model, train_seconds=elapsed)


def predict_baseline_model(model: object, X_windows: np.ndarray) -> np.ndarray:
    """Run inference on 3D windows using a fitted baseline model."""
    X_feat = extract_window_features(X_windows)
    return np.asarray(model.predict(X_feat), dtype=np.float32)


def save_baseline_model(model: object, path: Path) -> Path:
    """Persist a fitted sklearn model with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path
