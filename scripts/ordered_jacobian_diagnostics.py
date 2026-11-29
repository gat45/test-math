#!/usr/bin/env python3
"""Ordered Jacobian-product diagnostics and within-window reordering controls.

Input NPZ must contain jacobians with shape (time, dimension, dimension).
The diagnostic is h_L(t)=log(||J[t+L-1]...J[t]||_2)/L.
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
        shuffled=np.empty(permutations,dtype=float)
        for k in range(permutations):
            shuffled[k]=ordered_log_norm(window[rng.permutation(window_length)])/window_length
        finite=shuffled[np.isfinite(shuffled)]
        rows.append({
            "start":start,"window_length":window_length,"h_L_ordered":actual,
            "h_L_permutation_mean":float(np.mean(finite)) if len(finite) else float("nan"),
            "h_L_permutation_std":float(np.std(finite,ddof=1)) if len(finite)>1 else 0.0,
            "ordered_minus_permutation_mean":actual-float(np.mean(finite)) if len(finite) else float("nan"),
            "ordered_percentile":float((np.sum(finite<=actual)+0.5)/(len(finite)+1)) if len(finite) else float("nan"),
            "permutations":permutations,
        })
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",required=True,help="NPZ containing array 'jacobians' (T,N,N)")
    p.add_argument("--out",default="results/ordered_jacobian")
    p.add_argument("--window-length",type=int,nargs="+",default=[2,4,8,16])
    p.add_argument("--permutations",type=int,default=200)
    p.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    with np.load(a.input) as data:
        if "jacobians" not in data:
            p.error("NPZ is missing key 'jacobians'")
        j=_validate(data["jacobians"])
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for length in a.window_length:
        rows.extend(window_diagnostics(j,length,a.permutations,a.seed))
    with (out/"ordered_jacobian_growth.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={"input_shape":list(j.shape),"window_lengths":a.window_length,
             "permutations":a.permutations,"seed":a.seed,"rows":len(rows),
             "definition":"h_L(t)=log(||J[t+L-1]...J[t]||_2)/L",
             "null":"random permutations of the same Jacobians within each window",
             "warning":"Reordering is a diagnostic intervention on temporal order; it is not a causal proof."}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
