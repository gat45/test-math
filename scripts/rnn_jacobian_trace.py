#!/usr/bin/env python3
"""Generate tangent Jacobians for x[t+1]=tanh(g W x[t])."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def generate_jacobians(w,gain,*,seed=0,steps=1000,burn=200,x_scale=0.05):
    w=np.asarray(w)
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or w.shape[0]<1:
        raise ValueError("W must be a non-empty square matrix")
    if np.iscomplexobj(w) or not np.all(np.isfinite(w)):
        raise ValueError("W must be finite and real")
    if not np.isfinite(gain) or not np.isfinite(x_scale) or x_scale<=0:
        raise ValueError("gain must be finite and x_scale finite and positive")
    if not isinstance(steps,int) or steps<2 or not isinstance(burn,int) or not 0<=burn<steps:
        raise ValueError("require integer steps>=2 and 0<=burn<steps")
    rng=np.random.default_rng(seed);x=rng.normal(0.0,x_scale,w.shape[0])
    gw=float(gain)*w.astype(float,copy=False);js=[];states=[]
    for t in range(steps):
        x_next=np.tanh(gw@x)
        if t>=burn:
            js.append((1.0-x_next*x_next)[:,None]*gw)
            states.append(x_next.copy())
        x=x_next
    return np.asarray(js),np.asarray(states)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/jacobian_trace")
    p.add_argument("--matrix",help="Optional .npy real square matrix")
    p.add_argument("--n",type=int,default=16)
    p.add_argument("--family",default="gaussian",choices=["normal","jordan","gaussian","sparse","lowrank_plus_noise"])
    p.add_argument("--rho",type=float,default=0.9);p.add_argument("--strength",type=float,default=0.2)
    p.add_argument("--gain",type=float,default=1.5);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=1000);p.add_argument("--burn",type=int,default=200)
    p.add_argument("--x-scale",type=float,default=0.05);a=p.parse_args()
    if a.matrix: w=np.load(a.matrix)
    else:
        from rnn_hypothesis_tests import make_matrix
        w=make_matrix(a.family,a.n,a.rho,a.seed,a.strength)
    js,states=generate_jacobians(w,a.gain,seed=a.seed,steps=a.steps,burn=a.burn,x_scale=a.x_scale)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"jacobians.npz",jacobians=js,states=states)
    manifest={"model":"x[t+1]=tanh(g W x[t])","jacobian":"diag(1-x[t+1]^2) @ (g W)",
        "shape":list(js.shape),"seed":a.seed,"gain":a.gain,"steps":a.steps,"burn":a.burn,"x_scale":a.x_scale,
        "matrix_sha256":hashlib.sha256(np.ascontiguousarray(w).tobytes()).hexdigest(),
        "matrix_family":a.family if not a.matrix else "provided","rho_target":a.rho if not a.matrix else None}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__=="__main__": main()
