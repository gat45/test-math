#!/usr/bin/env python3
"""Consolidated spectral descriptors and falsification experiments.

This module defines measurements. It does not assert a universal law.
Dependencies: Python >=3.10, NumPy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


def spectral_radius(w: np.ndarray) -> float:
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("W must be a square matrix")
    vals = np.linalg.eigvals(w)
    return float(np.max(np.abs(vals))) if vals.size else 0.0


def henrici_nonnormality(w: np.ndarray) -> float:
    """Scale-invariant Henrici departure proxy ||W*W-WW*||_F / ||W||_F^2."""
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("W must be a square matrix")
    denom = float(np.linalg.norm(w, "fro") ** 2)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(w.conj().T @ w - w @ w.conj().T, "fro") / denom)


def participation_rank(w: np.ndarray) -> float:
    """Effective rank (participation ratio) of squared singular values."""
    s = np.linalg.svd(np.asarray(w), compute_uv=False)
    q = s * s
    denom = float(q @ q)
    return float((q.sum() ** 2) / denom) if denom > 0 else 0.0


def entropy_rank(w: np.ndarray) -> float:
    """Alternative effective rank from Shannon entropy of singular values."""
    s = np.linalg.svd(np.asarray(w), compute_uv=False)
    total = float(s.sum())
    if total <= 0:
        return 0.0
    p = s[s > 0] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def spectral_state(w: np.ndarray) -> dict[str, float]:
    rho = spectral_radius(w)
    h = henrici_nonnormality(w)
    r_eff = participation_rank(w)
    return {"rho": rho, "H": h, "r_eff": r_eff,
            "r_entropy": entropy_rank(w)}


def unified_metric(w: np.ndarray, A: float, gamma1: float,
                   gamma2: float, gamma3: float,
                   epsilon: float = 0.0) -> float:
    """Evaluate A*rho^g1*(H+eps)^g2*r_eff^-g3 on its declared domain."""
    if A <= 0 or epsilon < 0:
        raise ValueError("A must be positive and epsilon non-negative")
    d = spectral_state(w)
    rho, h, r_eff = d["rho"], d["H"], d["r_eff"]
    if rho <= 0 or r_eff <= 0 or h + epsilon <= 0:
        raise ValueError("Metric domain requires rho>0, r_eff>0, H+epsilon>0")
    return float(A * rho**gamma1 * (h + epsilon)**gamma2 * r_eff**(-gamma3))


def log_unified_metric(w: np.ndarray, A: float, gamma1: float,
                       gamma2: float, gamma3: float,
                       epsilon: float = 0.0) -> float:
    if A <= 0 or epsilon < 0:
        raise ValueError("A must be positive and epsilon non-negative")
    d = spectral_state(w)
    rho, h, r_eff = d["rho"], d["H"], d["r_eff"]
    if rho <= 0 or r_eff <= 0 or h + epsilon <= 0:
        raise ValueError("Log metric domain requires rho>0, r_eff>0, H+epsilon>0")
    return float(math.log(A) + gamma1*math.log(rho)
                 + gamma2*math.log(h + epsilon)
                 - gamma3*math.log(r_eff))


def descriptor_matrix(matrices: Iterable[np.ndarray]) -> np.ndarray:
    """Rows are [rho, H, log(r_eff)]; no standardization is hidden here."""
    rows = []
    for w in matrices:
        d = spectral_state(w)
        if d["r_eff"] <= 0:
            raise ValueError("Cannot take log(r_eff) for a zero matrix")
        rows.append([d["rho"], d["H"], math.log(d["r_eff"])])
    return np.asarray(rows, dtype=float)


def descriptor_rank(x: np.ndarray, relative_tolerance: float = 1e-8) -> dict:
    """Numerical rank after column standardization; constant columns become zero."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("X must be a finite 2-D matrix")
    if relative_tolerance <= 0:
        raise ValueError("relative_tolerance must be positive")
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    z = np.zeros_like(x)
    varying = sd > 1e-14
    z[:, varying] = (x[:, varying] - mu[varying]) / sd[varying]
    singular = np.linalg.svd(z, compute_uv=False)
    rank = int(np.sum(singular > (singular[0] * relative_tolerance))) if singular.size and singular[0] > 0 else 0
    ratios = (singular / singular[0]).tolist() if singular.size and singular[0] > 0 else []
    return {"rank": rank, "singular_values": singular.tolist(),
            "relative_singular_values": ratios,
            "relative_tolerance": relative_tolerance,
            "standardized_matrix_shape": list(z.shape)}


def resolvent_peak(w: np.ndarray, points: int = 128,
                   radius: float | None = None, margin: float = 0.05) -> float:
    """max ||(zI-W)^-1||_2 on |z|=(1+margin)*rho(W); grid diagnostic."""
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("W must be square")
    if points < 8:
        raise ValueError("points must be >= 8")
    if margin <= 0:
        raise ValueError("margin must be positive")
    rho = spectral_radius(w)
    if radius is None and rho <= 0:
        # The zero-radius contour passes through z=0 in the spectrum.
        return float("inf")
    r = ((1.0 + margin) * rho) if radius is None else float(radius)
    if r <= 0:
        raise ValueError("Contour radius must be positive")
    eye = np.eye(w.shape[0], dtype=complex)
    peak = 0.0
    for theta in np.linspace(0, 2*np.pi, points, endpoint=False):
        z = r * np.exp(1j*theta)
        smallest = float(np.linalg.svd(z*eye-w, compute_uv=False)[-1])
        if smallest <= np.finfo(float).eps:
            return float("inf")
        peak = max(peak, 1.0/smallest)
    return peak


def transient_gain(w: np.ndarray, horizon: int = 30) -> tuple[float, int]:
    if horizon < 0:
        raise ValueError("horizon must be non-negative")
    p = np.eye(w.shape[0])
    best, best_k = 1.0, 0
    for k in range(1, horizon + 1):
        p = w @ p
        gain = float(np.linalg.svd(p, compute_uv=False)[0])
        if gain > best:
            best, best_k = gain, k
    return best, best_k


def make_test_matrix(kind: str, n: int, seed: int,
                     rho_target: float = 0.9,
                     strength: float = 0.4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if n < 2 or rho_target <= 0:
        raise ValueError("n>=2 and rho_target>0 required")
    if kind == "normal":
        vals = np.linspace(-0.5*rho_target, rho_target, n)
        return np.diag(vals)
    if kind == "jordan":
        w = np.eye(n)*rho_target
        w += np.diag(np.full(n-1, strength), 1)
        return w
    if kind == "gaussian":
        w = rng.normal(size=(n, n))/np.sqrt(n)
        rho = spectral_radius(w)
        return w*(rho_target/rho)
    raise ValueError(f"Unknown matrix family: {kind}")


def run_experiment(out: Path, dimensions: list[int], seeds: list[int],
                   strengths: list[float], points: int) -> dict:
    rows = []
    for n in dimensions:
        for seed in seeds:
            for family in ("normal", "jordan", "gaussian"):
                sweep = strengths if family == "jordan" else [0.0]
                for strength in sweep:
                    w = make_test_matrix(family, n, seed, strength=strength)
                    d = spectral_state(w)
                    gmax, gmax_k = transient_gain(w, min(30, n))
                    rows.append({"matrix_id": f"{family}|N{n}|seed{seed}|s{strength:g}",
                                 "family": family, "n": n, "seed": seed,
                                 "strength": strength, **d,
                                 "Gmax": gmax, "Gmax_argmax_k": gmax_k,
                                 "resolvent_peak_grid": resolvent_peak(w, points=points)})
    x = np.asarray([[r["rho"], r["H"], math.log(r["r_eff"])] for r in rows])
    rank = descriptor_rank(x)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "spectral_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "purpose": "synthetic descriptor and falsification experiment; not empirical validation",
        "row_count": len(rows), "unique_matrices": len({r["matrix_id"] for r in rows}),
        "dimensions": dimensions, "seeds": seeds, "jordan_strengths": strengths,
        "descriptor_rank": rank,
        "interpretation": "Rank is a descriptive diagnostic on this generated sample, not proof of predictive collapse.",
        "limitations": [
            "H is a Henrici departure-from-normality measure, not a direct transient-gain value.",
            "The resolvent is a finite circular-grid diagnostic, not an exact pseudospectral boundary.",
            "Synthetic families do not establish universality.",
            "BBP and Phi claims require independently specified observables and original data."
        ]
    }
    (out / "spectral_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/spectral_framework")
    p.add_argument("--n", nargs="+", type=int, default=[16, 32])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--strengths", nargs="+", type=float, default=[0.1, 0.3, 0.6, 1.0])
    p.add_argument("--resolvent-points", type=int, default=128)
    a = p.parse_args()
    summary = run_experiment(Path(a.out), a.n, a.seeds, a.strengths, a.resolvent_points)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
