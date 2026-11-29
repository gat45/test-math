#!/usr/bin/env python3
"""Ordered Jacobian products and multi-mode singular-subspace coupling.

For J_t=U_t Sigma_t V_t*, define C_t=V_(t+1)* U_t. Then
J_(t+1)J_t=U_(t+1) Sigma_(t+1) C_t Sigma_t V_t*.
The k-mode diagnostic truncates both singular subspaces. It is not a causal proof.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def _validate(jacobians):
    j=np.asarray(jacobians)
    if j.ndim!=3 or j.shape[1]!=j.shape[2] or j.shape[0]<1:
        raise ValueError("jacobians must have shape (T,N,N), T>=1")
    if not np.all(np.isfinite(j)):
        raise ValueError("jacobians must be finite")
    return j


def ordered_log_norm(sequence):
    """Stable log spectral norm of J_last ... J_first."""
    seq=np.asarray(sequence)
    if seq.ndim!=3 or seq.shape[1]!=seq.shape[2] or len(seq)<1:
        raise ValueError("sequence must have shape (L,N,N), L>=1")
    n=seq.shape[1]
    product=np.eye(n,dtype=np.result_type(seq,float))
    log_scale=0.0
    for jac in seq:
        product=jac@product
        scale=float(np.linalg.norm(product,ord=2))
        if not np.isfinite(scale):
            raise FloatingPointError("Non-finite intermediate Jacobian product")
        if scale==0.0:
            return float("-inf")
        product=product/scale
        log_scale+=float(np.log(scale))
    final=float(np.linalg.norm(product,ord=2))
    return float("-inf") if final==0 else log_scale+float(np.log(final))


def pair_mode_diagnostics(jacobians, modes=(1,2,4,8)):
    """Exact adjacent-pair gain and singular-mode truncation diagnostics."""
    j=_validate(jacobians)
    n=j.shape[1]
    ks=sorted({int(k) for k in modes})
    if not ks or any(k<1 or k>n for k in ks):
        raise ValueError("modes must contain integers in [1,N]")
    decompositions=[np.linalg.svd(a,full_matrices=False) for a in j]
    rows=[]
    for t in range(len(j)-1):
        u0,s0,vh0=decompositions[t]
        u1,s1,vh1=decompositions[t+1]
        coupling=vh1@u0
        exact=float(np.linalg.norm(j[t+1]@j[t],ord=2))
        for k in ks:
            truncated=(s1[:k,None]*coupling[:k,:k])*s0[None,:k]
            approx=float(np.linalg.svd(truncated,compute_uv=False)[0])
            rows.append({"pair_start":t,"modes":k,
                "dominant_alignment_sq":float(abs(coupling[0,0])**2),
                "coupling_frobenius_sq":float(np.linalg.norm(coupling[:k,:k],"fro")**2),
                "pair_gain_exact":exact,"pair_gain_truncated":approx,
                "truncated_gain_capture":approx/exact if exact>0 else float("nan")})
    return rows


def window_diagnostics(jacobians, window_length, permutations=200, seed=0):
    j=_validate(jacobians)
    if not 1<=window_length<=len(j):
        raise ValueError("window_length must be in [1,T]")
    if permutations<1:
        raise ValueError("permutations must be >=1")
    rng=np.random.default_rng(seed)
    rows=[]
    for start in range(len(j)-window_length+1):
        window=j[start:start+window_length]
        actual=ordered_log_norm(window)/window_length
        shuffled=np.asarray([ordered_log_norm(window[rng.permutation(window_length)])/window_length for _ in range(permutations)])
        finite=shuffled[np.isfinite(shuffled)]
        mean=float(np.mean(finite)) if len(finite) else float("nan")
        rows.append({"start":start,"window_length":window_length,"h_L_ordered":actual,
            "h_L_permutation_mean":mean,
            "h_L_permutation_std":float(np.std(finite,ddof=1)) if len(finite)>1 else 0.0,
            "ordered_minus_permutation_mean":actual-mean,
            "ordered_percentile":float((np.sum(finite<=actual)+0.5)/(len(finite)+1)) if len(finite) else float("nan"),
            "permutations":permutations})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,help="NPZ containing array 'jacobians' (T,N,N)")
    p.add_argument("--out",default="results/ordered_jacobian")
    p.add_argument("--window-length",type=int,nargs="+",default=[2,4,8,16])
    p.add_argument("--modes",type=int,nargs="+",default=[1,2,4,8])
    p.add_argument("--permutations",type=int,default=200)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    with np.load(a.input) as data:
        if "jacobians" not in data: p.error("NPZ is missing key 'jacobians'")
        j=_validate(data["jacobians"])
    modes=[k for k in a.modes if k<=j.shape[1]]
    if not modes: p.error("No --modes value is <= matrix dimension")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    windows=[]
    for length in a.window_length: windows.extend(window_diagnostics(j,length,a.permutations,a.seed))
    pairs=pair_mode_diagnostics(j,modes)
    for name,rows in (("ordered_jacobian_growth.csv",windows),("pair_mode_coupling.csv",pairs)):
        if rows:
            with (out/name).open("w",newline="",encoding="utf-8") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={"input_shape":list(j.shape),"window_lengths":a.window_length,"modes":modes,
        "permutations":a.permutations,"seed":a.seed,"window_rows":len(windows),"pair_mode_rows":len(pairs),
        "definition":"h_L(t)=log(||J[t+L-1]...J[t]||_2)/L",
        "coupling":"C_t=V[t+1]^* U[t]; pair gain uses Sigma[t+1] C_t Sigma[t]",
        "null":"random permutations of the same Jacobians within each window",
        "warning":"Reordering is a diagnostic intervention on temporal order; it is not a causal proof."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
