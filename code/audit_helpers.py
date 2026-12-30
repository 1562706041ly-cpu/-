"""Shared implementation helpers for v1 baseline/ablation audit.

This module deliberately contains no dataset loading or evaluation-label access.
"""
from __future__ import annotations
import numpy as np


def energy_singleton_to_class(x: np.ndarray, q: np.ndarray) -> float:
    """V-statistic energy distance E({x}, Q).

    The singleton self-distance term is exactly zero:
        2 * mean(||x-q||) - mean_{q,q'}(||q-q'||).
    """
    x = np.asarray(x, dtype=np.float64).reshape(1, -1)
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] != x.shape[1]:
        raise ValueError("q must be a non-empty (n,d) matrix matching x")
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("non-finite input to energy_singleton_to_class")
    cross = np.linalg.norm(q - x, axis=1).mean()
    qq = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=2).mean()
    return float(2.0 * cross - qq)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("x must be a finite 2-D matrix")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n <= eps):
        raise ValueError("zero/near-zero vector before L2 normalization")
    return x / n


def assert_unit_sphere(x: np.ndarray, atol: float = 1e-6) -> None:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise AssertionError("MSP input must be a finite 2-D array")
    norms = np.linalg.norm(x, axis=1)
    if not np.allclose(norms, 1.0, atol=atol, rtol=0.0):
        raise AssertionError(f"MSP input is not unit normalized: max |norm-1|={np.max(np.abs(norms-1))}")


def assert_msp_non_degenerate(prob: np.ndarray, min_std: float = 1e-4,
                              min_mean_gap: float = 1e-3) -> dict:
    """Diagnostic guard only; does not use target labels or choose thresholds."""
    p = np.asarray(prob, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise AssertionError("MSP probabilities must be finite (n,2)")
    if len(p) < 2 or np.any(p < 0) or np.any(p > 1):
        raise AssertionError("invalid MSP probability matrix")
    if not np.allclose(p.sum(1), 1.0, atol=1e-6):
        raise AssertionError("MSP rows must sum to one")
    msp = p.max(1)
    spread = float(np.std(msp))
    mean_gap = float(abs(float(np.mean(p[:, 0])) - float(np.mean(p[:, 1]))))
    if spread < min_std or mean_gap < min_mean_gap:
        raise AssertionError(
            f"degenerate MSP output: std(max_prob)={spread:.3g}, "
            f"mean class-probability gap={mean_gap:.3g}"
        )
    return {"msp_std": spread, "mean_class_probability_gap": mean_gap,
            "mean_max_probability": float(np.mean(msp))}
