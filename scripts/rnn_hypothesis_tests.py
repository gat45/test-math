#!/usr/bin/env python3
"""Synthetic falsification harness for RNN / non-normality hypotheses.

Dependencies: Python >=3.10, NumPy.
This script generates synthetic matrices. It does NOT validate any user-reported
fit or classification score. Outputs are diagnostic measurements, not proof.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import numpy as np

def spectral_radius(w: np.ndarray) -> float:
    vals = np.linalg.eigvals(w)
    return float(np.max(np.abs(vals))) if vals.size else 0.0

def nonnormality_h(w: np.ndarray) -> float:
    w = np.asarray(w)
    adj = w.conj().T
    denom = float(np.linalg.norm(w, "fro") ** 2)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(adj @ w - w @ adj, "fro") / denom)

def participation_rank(w: np.ndarray) -> float:
    s = np.linalg.svd(w, compute_uv=False)
    q = s * s
    den = float(np.sum(q * q))
    return float((np.sum(q) ** 2) / den) if den > 0 else 0.0

def entropy_rank(w: np.ndarray) -> float:
    s = np.linalg.svd(w, compute_uv=False)
    total = float(np.sum(s))
    if total == 0.0: return 0.0
    p = s / total
    p = p[p > 0]
    return float(np.exp(-np.sum(p * np.log(p))))

def transient_gain(w: np.ndarray, horizon: int = 30) -> Tuple[float, int]:
    p = np.eye(w.shape[0]); best, best_k = 1.0, 0
    for k in range(1, horizon + 1):
        p = w @ p
        gain = float(np.linalg.svd(p, compute_uv=False)[0])
        if gain > best: best, best_k = gain, k
    return best, best_k

def resolvent_peak(w: np.ndarray, points: int = 48, radius: float | None = None,
                   margin: float = 0.05) -> float:
    """max ||(zI-W)^-1||_2 on |z|=(1+margin)*rho(W), using a circular grid.

    The zero-radius case is undefined for this contour and raises ValueError.
    All project modules use this same convention and the spectral 2-norm.
    """
    w = np.asarray(w)
    if w.ndim != 2 or w.shape[0] != w.shape[1]:
        raise ValueError("W must be square")
    if points < 8 or margin <= 0:
        raise ValueError("points must be >=8 and margin must be positive")
    rho = spectral_radius(w)
    if radius is None:
        if rho <= 0:
            # The zero-radius contour passes through the spectrum at z=0.
            return float("inf")
        radius = (1.0 + margin) * rho
    if radius <= 0:
        raise ValueError("Contour radius must be positive")
    eye = np.eye(w.shape[0], dtype=complex)
    peak = 0.0
    for theta in np.linspace(0.0, 2*np.pi, points, endpoint=False):
        z = radius * np.exp(1j*theta)
        smallest = float(np.linalg.svd(z*eye-w, compute_uv=False)[-1])
        if smallest <= np.finfo(float).tiny:
            return float("inf")
        peak = max(peak, 1.0/smallest)
    return float(peak)

def make_matrix(kind: str, n: int, rho_target: float, seed: int,
                strength: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "normal":
        vals = np.linspace(-0.65*rho_target, rho_target, n)
        vals[-1] = rho_target
        return np.diag(vals)
    if kind == "jordan":
        w = np.eye(n)*rho_target
        if n > 1: w += np.diag(np.full(n-1, strength), 1)
        return w
    if kind == "gaussian":
        w = rng.normal(0.0, 1.0/np.sqrt(n), size=(n,n))
    elif kind == "sparse":
        mask = rng.random((n,n)) < 0.12
        w = rng.normal(0.0, 1.0, size=(n,n))*mask
        w /= max(float(np.sqrt(np.mean(mask))), 1e-12)
    elif kind == "lowrank_plus_noise":
        u = rng.normal(size=(n,2)); v = rng.normal(size=(2,n))
        w = (u@v)/np.sqrt(n) + 0.15*rng.normal(size=(n,n))/np.sqrt(n)
    else:
        raise ValueError(f"Unknown matrix family: {kind}")
    r = spectral_radius(w)
    return w*(rho_target/r) if r > 0 else w

def top_lyapunov_rnn(w: np.ndarray, gain: float, seed: int,
                     steps: int = 1400, burn: int = 350) -> float:
    """One-vector Benettin estimate along x[t+1]=tanh(g W x[t])."""
    rng = np.random.default_rng(seed); n = w.shape[0]
    x = rng.normal(0.0, 0.05, size=n)
    v = rng.normal(size=n); v /= np.linalg.norm(v)
    logs = []
    for t in range(steps):
        x = np.tanh(gain*(w@x))
        jv = (1.0-x*x)*(gain*(w@v))
        norm = float(np.linalg.norm(jv))
        if not np.isfinite(norm) or norm <= 1e-300: return float("-inf")
        v = jv/norm
        if t >= burn: logs.append(math.log(norm))
    return float(np.mean(logs)) if logs else float("nan")

def measure(kind: str, n: int, seed: int, strength: float,
            rho_target: float, alpha_w: float, gains: Iterable[float]) -> List[Dict]:
    w = make_matrix(kind,n,rho_target,seed,strength)
    rho = spectral_radius(w); h = nonnormality_h(w)
    rpr = participation_rank(w); rent = entropy_rank(w)
    gmax, gmax_k = transient_gain(w,min(30,max(5,n)))
    rsv = resolvent_peak(w)
    z = alpha_w*rho*h if np.isfinite(h) else float("nan")
    lambda_phi = -0.07
    phi = math.log(z)-lambda_phi*math.log(rpr) if z>0 and rpr>0 else float("nan")
    rows=[]
    for gain in gains:
        le=top_lyapunov_rnn(w,gain,seed+100003)
        rows.append({
            "family":kind,"n":n,"seed":seed,"strength":strength,
            "rho_target":rho_target,"rho_measured":rho,"alpha_w":alpha_w,
            "gain_g":gain,"H":h,"r_participation":rpr,"r_entropy":rent,
            "Z_candidate":z,"lambda_phi_candidate":lambda_phi,"Phi_candidate":phi,
            "Gmax_30":gmax,"Gmax_argmax_k":gmax_k,
            "resolvent_peak_1p05rho_grid":rsv,
            "lyapunov_max_estimate":le,
            "chaos_label_lambda_positive":int(le>1e-3) if np.isfinite(le) and abs(le)>1e-3 else
                (0 if np.isfinite(le) and le < -1e-3 else -1),
            "chaos_status":("CHAOS" if le>1e-3 else "STABLE" if le < -1e-3 else "INDETERMINATE")
                if np.isfinite(le) else "INDETERMINATE",
            "lyapunov_zero_band":1e-3
        })
    return rows

def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="results/run")
    ap.add_argument("--n",nargs="+",type=int,default=[32,64])
    ap.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    ap.add_argument("--rho",type=float,default=0.85)
    ap.add_argument("--alpha-w",type=float,default=1.0)
    ap.add_argument("--gains",nargs="+",type=float,default=[0.6,0.8,1.0,1.2,1.4])
    ap.add_argument("--strengths",nargs="+",type=float,default=[0.0,0.1,0.3,0.6,1.0])
    ap.add_argument("--families",nargs="+",default=["normal","jordan","gaussian","sparse","lowrank_plus_noise"])
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for n in a.n:
        if n<2: raise SystemExit("--n values must be >= 2")
        for family in a.families:
            strengths=a.strengths if family=="jordan" else [0.0]
            for strength in strengths:
                for seed in a.seeds:
                    rows.extend(measure(family,n,seed,strength,a.rho,a.alpha_w,a.gains))
    if rows:
        with (out/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            writer.writeheader(); writer.writerows(rows)
    normal=[r for r in rows if r["family"]=="normal"]
    jordan=[r for r in rows if r["family"]=="jordan"]
    checks={
      "F01_normal_H_zero":{"status":"PASS" if normal and max(abs(r["H"]) for r in normal)<1e-12 else "FAIL",
        "meaning":"H should be numerically zero for diagonal normal matrices."},
      "F02_fixed_rho_nonnormality_sweep":{"status":"DATA_GENERATED" if jordan else "NOT_RUN",
        "meaning":"Compare H, transient gain, resolvent and Lyapunov at fixed eigenvalues."},
      "F03_dimension_sweep":{"status":"DATA_GENERATED" if len(set(a.n))>1 else "PARTIAL",
        "meaning":"Compare scaling across N; one dimension cannot establish invariance."},
      "F04_generator_transfer":{"status":"DATA_GENERATED" if len(a.families)>1 else "PARTIAL",
        "meaning":"Generator families are included; use grouped external validation."},
      "F05_dynamic_threshold_scan":{"status":"DATA_GENERATED",
        "meaning":"Lyapunov estimates across gain grid; refine near zero crossings."},
      "F06_phi_boundary":{"status":"FEATURES_ONLY",
        "meaning":"Phi is exported; the claimed 0.773 threshold is not fitted or validated."},
      "F07_BBP_observable":{"status":"BLOCKED_DEFINITION",
        "meaning":"No BBP statistic computed: original observable, null and spike definition absent."},
      "F08_claimed_scores":{"status":"NOT_REPRODUCED",
        "meaning":"R2=0.997, accuracy=99.2%, A=2.099, gamma=0.650, beta=0.800 require original data and split manifest."}
    }
    summary={
      "purpose":"synthetic falsification harness; not validation of reported empirical claims",
      "dimensions":a.n,"seeds":a.seeds,"families":a.families,"gains":a.gains,
      "rho_target":a.rho,"alpha_w":a.alpha_w,"row_count":len(rows),"checks":checks,
      "limitations":[
        "The autonomous tanh map is not the continuous-time SCS DMFT model.",
        "The one-vector Lyapunov estimate is finite-time and trajectory-dependent.",
        "The resolvent value is a coarse contour-grid diagnostic, not a contour integral.",
        "lambda_phi=-0.07 is an input claim used only for candidate feature generation.",
        "BBP_obs is intentionally not fabricated or inferred.",
        "Synthetic matrices do not validate real-world or industrial performance."
      ]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Wrote {out/'metrics.csv'} ({len(rows)} rows)")
    print(f"Wrote {out/'summary.json'}")

if __name__=="__main__": main()
