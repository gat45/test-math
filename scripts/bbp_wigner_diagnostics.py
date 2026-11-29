#!/usr/bin/env python3
"""Finite-size rank-one spiked GOE/Wigner diagnostics; not a Ginibre oracle.

Y=G+theta*u*u.T, G has off-diagonal variance 1/N and asymptotic bulk edge 2.
The observable is the vector (lambda_max, lambda_max-2, |u.T v_max|^2).
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np


def wigner_spike_trial(n,theta,seed=0):
    if not isinstance(n,int) or n<2 or not np.isfinite(theta) or theta<0:
        raise ValueError("require integer n>=2 and finite theta>=0")
    rng=np.random.default_rng(seed);a=rng.normal(size=(n,n))
    goe=(a+a.T)/np.sqrt(2.0*n)
    u=rng.normal(size=n);u/=np.linalg.norm(u)
    y=goe+float(theta)*np.outer(u,u)
    values,vectors=np.linalg.eigh(y);vmax=vectors[:,-1]
    overlap=float(abs(np.vdot(u,vmax))**2);lmax=float(values[-1])
    return {"model":"rank_one_spiked_GOE","n":n,"theta":float(theta),"seed":seed,
        "lambda_max":lmax,"bulk_edge_asymptotic":2.0,"outlier_gap":lmax-2.0,
        "signal_overlap_sq":overlap,
        "theory_lambda_outlier":float(theta+1/theta) if theta>1 else 2.0,
        "theory_signal_overlap_sq":float(1-theta**-2) if theta>1 else 0.0}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",default="results/bbp_wigner")
    p.add_argument("--n",type=int,default=256);p.add_argument("--theta",type=float,nargs="+",default=[0.5,0.8,1.0,1.2,1.5,2.0])
    p.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]);a=p.parse_args()
    rows=[wigner_spike_trial(a.n,th,seed) for th in a.theta for seed in a.seeds]
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/"wigner_spike.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={"model":"GOE rank-one additive spike","n":a.n,"theta":a.theta,"seeds":a.seeds,
        "observable_vector":["lambda_max","outlier_gap","signal_overlap_sq"],"bulk_edge_asymptotic":2.0,
        "theory":"theta<=1: no separated outlier; theta>1: lambda_out=theta+1/theta and overlap_sq=1-theta^-2",
        "not_applicable_to":"non-Hermitian Ginibre matrices"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8");print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
