#!/usr/bin/env python3
"""Controlled criticality / non-normality experiments for tanh RNNs.

Separates local stability, linear transient gain, nonlinear tangent Lyapunov
exponents and resolvent diagnostics. Synthetic results are not empirical proof.
Dependencies: Python >=3.10, NumPy.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from typing import Iterable
import numpy as np


def _square(w):
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("W must be a square matrix")
    if not np.all(np.isfinite(w)):
        raise ValueError("W must contain finite values")
    return w


def spectral_radius(w):
    w = _square(w)
    vals = np.linalg.eigvals(w)
    return float(np.max(np.abs(vals))) if vals.size else 0.0


def local_origin_threshold(w):
    rho = spectral_radius(w)
    return math.inf if rho == 0.0 else 1.0 / rho


def henrici_measure(w):
    w = _square(w)
    adj = w.conj().T
    denom = float(np.linalg.norm(w, "fro") ** 2)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(adj @ w - w @ adj, "fro") / denom)


def participation_rank(w):
    s = np.linalg.svd(_square(w), compute_uv=False)
    q = s * s
    den = float(q @ q)
    return float((q.sum() ** 2) / den) if den > 0 else 0.0


def transient_gain(w, gain=1.0, horizon=50):
    """max_{0<=k<=horizon} ||(gain W)^k||_2; includes k=0."""
    w = _square(w)
    if horizon < 0 or not np.isfinite(gain):
        raise ValueError("Invalid horizon or gain")
    a = gain * w
    p = np.eye(w.shape[0], dtype=np.result_type(w, float))
    best, best_k = 1.0, 0
    for k in range(1, horizon + 1):
        p = a @ p
        value = float(np.linalg.svd(p, compute_uv=False)[0])
        if value > best:
            best, best_k = value, k
    return best, best_k


def resolvent_contour(w, margin=0.05, points=64):
    """Max 2-norm resolvent on |z|=(1+margin)*rho; circular-grid diagnostic."""
    w = _square(w)
    if margin <= 0 or points < 8:
        raise ValueError("margin must be positive and points >= 8")
    rho = spectral_radius(w)
    if rho == 0.0:
        # The zero-radius contour passes through z=0 in the spectrum.
        return float("inf"), 0.0
    radius = (1.0 + margin) * rho
    eye = np.eye(w.shape[0], dtype=complex)
    peak = 0.0
    for theta in np.linspace(0.0, 2.0*np.pi, points, endpoint=False):
        z = radius * np.exp(1j*theta)
        smallest = float(np.linalg.svd(z*eye-w, compute_uv=False)[-1])
        if smallest <= np.finfo(float).tiny:
            return float("inf"), float(radius)
        peak = max(peak, 1.0/smallest)
    return float(peak), float(radius)


def tangent_lyapunov(w, gain, seed=0, steps=2000, burn=500, x_scale=0.05):
    """Benettin exponent using J_t=diag(1-x[t+1]^2) @ (gain W)."""
    w = _square(w)
    if steps < 2 or burn < 0 or burn >= steps:
        raise ValueError("Require steps>=2 and 0<=burn<steps")
    if x_scale <= 0 or not np.isfinite(gain):
        raise ValueError("x_scale must be positive and gain finite")
    rng = np.random.default_rng(seed)
    n = w.shape[0]
    x = rng.normal(0.0, x_scale, size=n)
    v = rng.normal(size=n)
    v /= max(float(np.linalg.norm(v)), np.finfo(float).tiny)
    total, count = 0.0, 0
    for t in range(steps):
        x_next = np.tanh(gain * (w @ x))
        jv = (1.0 - x_next*x_next) * (gain * (w @ v))
        norm = float(np.linalg.norm(jv))
        if not np.isfinite(norm) or norm <= np.finfo(float).tiny:
            return float("-inf")
        v = jv / norm
        x = x_next
        if t >= burn:
            total += math.log(norm)
            count += 1
    return total / count if count else float("nan")


def make_matrix_pair(n, rho_target, seed, shear):
    """Normal and triangular matrices with identical diagonal eigenvalues."""
    if n < 2 or rho_target <= 0 or shear < 0:
        raise ValueError("Require n>=2, rho_target>0 and shear>=0")
    vals = np.linspace(-0.5*rho_target, rho_target, n)
    normal = np.diag(vals)
    triangular = normal + np.diag(np.full(n-1, shear), 1)
    return normal, triangular


def make_gaussian(n, rho_target, seed):
    if n < 2 or rho_target <= 0:
        raise ValueError("Require n>=2 and rho_target>0")
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n,n)) / math.sqrt(n)
    return w * (rho_target / spectral_radius(w))


def estimate_zero_crossing(gains: Iterable[float], exponents: Iterable[float]):
    gs, ls = np.asarray(list(gains), float), np.asarray(list(exponents), float)
    if gs.ndim != 1 or ls.shape != gs.shape or len(gs) < 2:
        raise ValueError("gains and exponents must be equal 1-D arrays, len>=2")
    order = np.argsort(gs)
    gs, ls = gs[order], ls[order]
    for i in range(len(gs)-1):
        if not (np.isfinite(ls[i]) and np.isfinite(ls[i+1])):
            continue
        if ls[i] == 0:
            return float(gs[i])
        if ls[i] * ls[i+1] < 0:
            return float(gs[i] - ls[i]*(gs[i+1]-gs[i])/(ls[i+1]-ls[i]))
    return float("nan")


def run_experiments(out, dimensions, seeds, rho_targets, shears, gains,
                    steps, burn, horizon, contour_points, lyapunov_repeats):
    rows, matrix_rows = [], []
    for n in dimensions:
      for rho_target in rho_targets:
       for seed in seeds:
        normal, _ = make_matrix_pair(n, rho_target, seed, 0.0)
        families = [("normal", normal, 0.0)]
        for shear in shears:
            _, tri = make_matrix_pair(n, rho_target, seed, shear)
            families.append(("triangular", tri, shear))
        families.append(("gaussian", make_gaussian(n, rho_target, seed), 0.0))
        for family, w, shear in families:
            matrix_id = f"{family}|n={n}|rho_target={rho_target:g}|seed={seed}|shear={shear:g}"
            rho, h, r_eff = spectral_radius(w), henrici_measure(w), participation_rank(w)
            gmax_w, gmax_k = transient_gain(w, 1.0, horizon)
            pmean, contour_radius = resolvent_contour(w, points=contour_points)
            exponents = []
            for g in gains:
                repeats = []
                for rep in range(lyapunov_repeats):
                    le = tangent_lyapunov(w, g, seed+1000003*rep, steps, burn)
                    repeats.append(le)
                    gmax_gw, _ = transient_gain(w, g, horizon)
                    rows.append({
                        "obs_id": f"{matrix_id}|g={g:g}|rep={rep}",
                        "matrix_id": matrix_id, "family": family, "n": n,
                        "seed": seed, "rho_target": rho_target, "rho": rho,
                        "g": g, "g_rho": g*rho,
                        "g_local_threshold": 1.0/rho if rho > 0 else math.inf,
                        "H": h, "r_eff": r_eff, "Gmax_gW": gmax_gw,
                        "lyapunov": le, "lyapunov_rep": rep,
                        "chaos_label": -1,
                        "lyapunov_se": float("nan"),
                        "resolvent_peak_grid": pmean,
                    })
                finite = [v for v in repeats if np.isfinite(v)]
                mean_le = float(np.mean(finite)) if finite else float("nan")
                se_le = (float(np.std(finite, ddof=1)/math.sqrt(len(finite)))
                         if len(finite) > 1 else float("nan"))
                label = (1 if mean_le > 3.0*se_le else
                         0 if mean_le < -3.0*se_le else -1) if np.isfinite(se_le) else -1
                for row in rows[-len(repeats):]:
                    row["chaos_label"] = label
                    row["lyapunov_se"] = se_le
                    row["lyapunov_mean_repeats"] = mean_le
                exponents.append(mean_le)
            gc_lyap = estimate_zero_crossing(gains, exponents)
            matrix_rows.append({
                "matrix_id": matrix_id, "family": family, "n": n,
                "seed": seed, "rho_target": rho_target, "rho": rho,
                "H": h, "r_eff": r_eff, "Gmax_W": gmax_w,
                "Gmax_W_argmax_k": gmax_k, "resolvent_peak_grid": pmean,
                "resolvent_contour_radius": contour_radius,
                "g_lyapunov_zero_crossing": gc_lyap,
                "delta_g_lyapunov_minus_local": gc_lyap-1.0/rho if np.isfinite(gc_lyap) else float("nan"),
            })
    out.mkdir(parents=True, exist_ok=True)
    def write_csv(name, data):
        if data:
            with (out/name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    write_csv("criticality_observations.csv", rows)
    write_csv("criticality_matrix_summary.csv", matrix_rows)
    paired = []
    for n in dimensions:
     for rt in rho_targets:
      for seed in seeds:
       base = next((r for r in matrix_rows if r["family"]=="normal" and r["n"]==n and r["rho_target"]==rt and r["seed"]==seed), None)
       if base is None: continue
       for tri in [r for r in matrix_rows if r["family"]=="triangular" and r["n"]==n and r["rho_target"]==rt and r["seed"]==seed]:
        paired.append({
          "n":n, "rho_target":rt, "seed":seed, "triangular_shear_H":tri["H"],
          "rho_difference":tri["rho"]-base["rho"],
          "Gmax_difference":tri["Gmax_W"]-base["Gmax_W"],
          "resolvent_peak_difference":tri["resolvent_peak_grid"]-base["resolvent_peak_grid"],
          "delta_g_difference":tri["delta_g_lyapunov_minus_local"]-base["delta_g_lyapunov_minus_local"],
        })
    write_csv("criticality_paired_comparisons.csv", paired)
    summary = {
      "purpose":"synthetic controlled hypothesis tests; not empirical validation",
      "model":"x[t+1] = tanh(g W x[t])",
      "local_origin_threshold":"exactly 1/rho(W) from J(0)=gW",
      "nonlinear_transition":"finite-time tangent Lyapunov zero crossing; may be absent or unresolved",
      "dimensions":dimensions, "seeds":seeds, "rho_targets":rho_targets,
      "shears":shears, "gains":gains, "rows":len(rows),
      "unique_matrices":len(matrix_rows), "paired_comparisons":len(paired),
      "hypotheses":{
        "H1":"Origin stability changes at g*rho(W)=1.",
        "H2":"Triangular shear changes H but not the local-origin threshold at fixed eigenvalues.",
        "H3":"At matched spectrum, shear can change finite-horizon transient gain and resolvent geometry.",
        "H4":"H may or may not explain a shift in the nonlinear tangent-Lyapunov zero crossing after controlling rho.",
        "H5":"H/resolvent features may add held-out predictive value for transient gain beyond rho and effective rank.",
        "H6":"Effect sizes and estimator uncertainty may vary with matrix dimension.",
        "H7":"Findings may transfer across normal, triangular and Gaussian matrix families.",
        "H8":"Lyapunov crossing estimates may depend on initial-condition seeds and repeats."
      },
      "interpretation_rules":[
        "H1 is a mathematical local-stability identity, not a numerical discovery.",
        "H2 uses paired matrices with identical diagonal eigenvalues.",
        "H3 requires reproducible differences across seeds, shears and dimensions.",
        "H4 is unresolved when no finite Lyapunov sign crossing is observed.",
        "H5 requires grouped held-out prediction; correlation is not causation.",
        "No p-value or causal claim is emitted.",
        "A missing crossing is NaN, never replaced with 1/rho."
      ],
      "limitations":[
        "Finite-time tangent exponents depend on initialization, burn-in, horizon and gain grid.",
        "Local origin stability is not automatically the nonlinear edge-of-chaos threshold.",
        "The circular resolvent grid is not an exact pseudospectral boundary or Kreiss constant.",
        "Gaussian controls match spectral radius, not the complete eigenvalue distribution.",
        "No claimed 5-10% growth, factor-five separation, p-value or Delta-g is reproduced."
      ]
    }
    (out/"criticality_hypotheses.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/criticality")
    p.add_argument("--n", nargs="+", type=int, default=[32,64,128])
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2,3])
    p.add_argument("--rho-targets", nargs="+", type=float, default=[0.7,0.9,1.1])
    p.add_argument("--shears", nargs="+", type=float, default=[0.1,0.3,0.6])
    p.add_argument("--gains", nargs="+", type=float, default=[0.6,0.8,1.0,1.2,1.4])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--burn", type=int, default=300)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--contour-points", type=int, default=48)
    p.add_argument("--lyapunov-repeats", type=int, default=2)
    a=p.parse_args()
    if a.burn >= a.steps: p.error("--burn must be smaller than --steps")
    result=run_experiments(Path(a.out),a.n,a.seeds,a.rho_targets,a.shears,a.gains,
                           a.steps,a.burn,a.horizon,a.contour_points,a.lyapunov_repeats)
    print(json.dumps(result, indent=2))


if __name__=="__main__":
    main()
