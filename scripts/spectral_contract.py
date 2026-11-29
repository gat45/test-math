#!/usr/bin/env python3
"""Shared numerical contract for spectral and RNN experiments.

Conventions:
- square, finite matrices only;
- Henrici departure H(0)=0 and conjugate adjoint;
- resolvent contour |z|=(1+delta)*rho(W), spectral 2-norm;
- resolvent outputs are explicitly named mean_log or peak;
- transient gain includes k=0;
- real-valued tanh RNN Benettin estimator with block standard error.
"""
from __future__ import annotations
import math
import numpy as np


def as_square_matrix(w, *, real_only=False):
    a = np.asarray(w)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("W must be a square 2-D matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError("W must contain only finite values")
    if real_only and np.iscomplexobj(a):
        raise TypeError("This estimator requires a real-valued matrix")
    return a


def spectral_radius(w):
    a = as_square_matrix(w)
    vals = np.linalg.eigvals(a)
    return float(np.max(np.abs(vals))) if vals.size else 0.0


def henrici(w):
    a = as_square_matrix(w)
    denom = float(np.linalg.norm(a, "fro") ** 2)
    if denom == 0.0:
        return 0.0
    adj = a.conj().T
    return float(np.linalg.norm(adj @ a - a @ adj, "fro") / denom)


def participation_rank(w):
    s = np.linalg.svd(as_square_matrix(w), compute_uv=False)
    q = s * s
    den = float(q @ q)
    return float(q.sum() ** 2 / den) if den > 0 else 0.0


def entropy_rank(w):
    s = np.linalg.svd(as_square_matrix(w), compute_uv=False)
    total = float(s.sum())
    if total <= 0:
        return 0.0
    p = s[s > 0] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def resolvent(w, delta=0.05, points=64, reduce="peak", radius=None):
    """Circular-grid resolvent diagnostic using sigma_min(zI-W).

    reduce='peak' returns max ||R(z)||_2 (not its logarithm).
    reduce='mean_log' returns mean log ||R(z)||_2. Use resolvent_log_peak() for the log peak.
    The zero-radius default contour is singular and returns +inf.
    """
    a = as_square_matrix(w)
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")
    if not isinstance(points, (int, np.integer)) or points < 8:
        raise ValueError("points must be an integer >= 8")
    if reduce not in ("peak", "mean_log"):
        raise ValueError("reduce must be 'peak' or 'mean_log'")
    rho = spectral_radius(a)
    if radius is None:
        if rho == 0.0:
            return float("inf")
        rad = (1.0 + delta) * rho
    else:
        rad = float(radius)
        if not np.isfinite(rad) or rad <= 0:
            raise ValueError("radius must be finite and positive")
    eye = np.eye(a.shape[0], dtype=complex)
    logs = []
    for theta in np.linspace(0.0, 2.0*np.pi, points, endpoint=False):
        z = rad * np.exp(1j * theta)
        sigma_min = float(np.linalg.svd(z * eye - a, compute_uv=False)[-1])
        if sigma_min <= np.finfo(float).tiny:
            return float("inf")
        logs.append(-math.log(sigma_min))
    if reduce == "mean_log":
        return float(np.mean(logs))
    log_peak = float(max(logs))
    try:
        return float(math.exp(log_peak))
    except OverflowError:
        return float("inf")


def resolvent_peak(w, points=64, radius=None, margin=0.05):
    return resolvent(w, delta=margin, points=points, reduce="peak", radius=radius)


def resolvent_mean_log(w, points=64, radius=None, margin=0.05):
    return resolvent(w, delta=margin, points=points, reduce="mean_log", radius=radius)


def resolvent_log_peak(w, points=64, radius=None, margin=0.05):
    """Return log(max ||(zI-W)^-1||_2) on the configured circular grid."""
    value = resolvent(w, delta=margin, points=points, reduce="peak", radius=radius)
    return float(math.log(value)) if np.isfinite(value) and value > 0 else float("inf")


def transient_gain(a, horizon=30):
    w = as_square_matrix(a)
    if not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    p = np.eye(w.shape[0], dtype=np.result_type(w, float))
    best, best_k = 1.0, 0
    for k in range(1, horizon + 1):
        p = w @ p
        gain = float(np.linalg.svd(p, compute_uv=False)[0])
        if not np.isfinite(gain):
            raise FloatingPointError("Non-finite transient gain")
        if gain > best:
            best, best_k = gain, k
    return best, best_k


def classify_lyapunov(lam, se, k=3.0):
    if not np.isfinite(lam) or not np.isfinite(se) or se < 0 or k <= 0:
        return "DEGENERATE"
    if lam > k * se:
        return "CHAOS"
    if lam < -k * se:
        return "STABLE"
    return "INDETERMINATE"


def benettin(w, gain, seed=0, steps=2000, burn=500, x_scale=0.05, blocks=8):
    """Largest Lyapunov exponent for real tanh RNN; block-based standard error."""
    a = as_square_matrix(w, real_only=True).astype(float, copy=False)
    if not np.isfinite(gain) or not np.isfinite(x_scale) or x_scale <= 0:
        raise ValueError("gain must be finite and x_scale finite and positive")
    if not isinstance(steps, (int, np.integer)) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    if not isinstance(burn, (int, np.integer)) or burn < 0 or burn >= steps:
        raise ValueError("burn must satisfy 0 <= burn < steps")
    if not isinstance(blocks, (int, np.integer)) or blocks < 2:
        raise ValueError("blocks must be an integer >= 2")
    count = steps - burn
    if count < blocks:
        raise ValueError("post-burn observations must be >= blocks")
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    x = rng.normal(0.0, x_scale, n)
    v = rng.normal(size=n)
    vnorm = float(np.linalg.norm(v))
    if vnorm == 0:
        raise FloatingPointError("Initial tangent vector has zero norm")
    v /= vnorm
    gw = float(gain) * a
    logs = []
    for t in range(steps):
        x_next = np.tanh(gw @ x)
        jv = (1.0 - x_next*x_next) * (gw @ v)
        norm = float(np.linalg.norm(jv))
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            return {"lam": float("-inf"), "se": float("inf"), "label": "DEGENERATE",
                    "blocks": 0, "observations": max(0, t-burn)}
        v = jv / norm
        x = x_next
        if t >= burn:
            logs.append(math.log(norm))
    values = np.asarray(logs, dtype=float)
    chunks = np.array_split(values, blocks)
    block_means = np.asarray([c.mean() for c in chunks if len(c)], dtype=float)
    if len(block_means) < 2:
        return {"lam": float(values.mean()), "se": float("inf"), "label": "DEGENERATE",
                "blocks": len(block_means), "observations": len(values)}
    se = float(block_means.std(ddof=1) / math.sqrt(len(block_means)))
    lam = float(values.mean())
    return {"lam": lam, "se": se, "label": classify_lyapunov(lam, se),
            "blocks": len(block_means), "observations": len(values)}


def prevalence_report(y_true, y_pred):
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("y_true and y_pred must be non-empty aligned 1-D arrays")
    if not np.all(np.isin(y, [0, 1])) or not np.all(np.isin(p, [0, 1])):
        raise ValueError("labels must contain only 0 and 1")
    prevalence = float(y.mean())
    accuracy = float(np.mean(y == p))
    recalls = [float(np.mean(p[y == cls] == cls)) for cls in (0, 1) if np.any(y == cls)]
    ba = float(np.mean(recalls)) if len(recalls) == 2 else float("nan")
    trivial = max(prevalence, 1.0-prevalence)
    return {"prevalence": prevalence, "accuracy": accuracy,
            "balanced_accuracy": ba, "trivial_majority_accuracy": trivial,
            "beats_trivial": bool(accuracy > trivial)}
