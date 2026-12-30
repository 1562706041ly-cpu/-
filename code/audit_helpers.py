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


def assert_msp_non_degenerate(prob: np.ndarray, min_std: float = 1e-4) -> dict:
    """Diagnostic guard only; does not use target labels or choose thresholds."""
    p = np.asarray(prob, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise AssertionError("MSP probabilities must be finite (n,2)")
    if len(p) < 2 or np.any(p < 0) or np.any(p > 1):
        raise AssertionError("invalid MSP probability matrix")
    if not np.allclose(p.sum(1), 1.0, atol=1e-6):
        raise AssertionError("MSP rows must sum to one")
    # For balanced, correctly classified classes, mean(P(class 1)) is ~0.5;
    # that is expected. Check the distribution spread of P(class 1), not the
    # difference between class-wise means or std(max softmax).
    class1_spread = float(np.std(p[:, 1]))
    msp = p.max(1)
    if class1_spread < min_std:
        raise AssertionError(
            f"degenerate MSP output: std(P(class1))={class1_spread:.3g}"
        )
    return {"class1_probability_std": class1_spread,
            "mean_max_probability": float(np.mean(msp))}


def assert_source_classifier_learned(y_true: np.ndarray, prob: np.ndarray,
                                      min_balanced_accuracy: float = 0.75,
                                      min_ce_margin: float = 0.10) -> dict:
    """Verify source-labelled discrimination; diagnostic only, never uses target labels.

    Uses balanced accuracy and cross-entropy against the uniform 2-class baseline.
    Call on the labelled source training subset after fitting. This is a guard
    against random/constant outputs, not an independent generalization estimate.
    """
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p = np.asarray(prob, dtype=np.float64)
    if p.shape != (len(y), 2) or len(y) < 2:
        raise AssertionError("source labels/probabilities must have shapes (n,) and (n,2)")
    if not np.isfinite(p).all() or np.any((y < 0) | (y > 1)):
        raise AssertionError("invalid source classifier audit inputs")
    if not np.allclose(p.sum(1), 1.0, atol=1e-6):
        raise AssertionError("source classifier probabilities must sum to one")
    recalls = []
    for cls in (0, 1):
        mask = y == cls
        if not mask.any():
            raise AssertionError(f"source audit missing class {cls}")
        recalls.append(float(np.mean(np.argmax(p[mask], axis=1) == cls)))
    bal_acc = float(np.mean(recalls))
    ce = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())
    ce_margin = float(np.log(2.0) - ce)
    if bal_acc < min_balanced_accuracy or ce_margin < min_ce_margin:
        raise AssertionError(
            f"source classifier not sufficiently discriminative: "
            f"balanced_accuracy={bal_acc:.4f}, log2-CE={ce_margin:.4f}"
        )
    return {"source_balanced_accuracy": bal_acc, "source_cross_entropy": ce,
            "source_log2_ce_margin": ce_margin, "source_recall_class0": recalls[0],
            "source_recall_class1": recalls[1]}
