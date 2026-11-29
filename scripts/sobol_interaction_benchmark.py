#!/usr/bin/env python3
"""Sobol main, total, pair and triple effects for independent inputs."""
from __future__ import annotations
import argparse,itertools,json
from pathlib import Path
import numpy as np

def response(x,kind="pair_triple"):
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.all(np.isfinite(x)): raise ValueError("x must be a finite 2D array")
    if kind=="pair_triple":
            if x.shape[1]<4: raise ValueError("pair_triple requires at least four factors")
        z=2*x[:,0]-1; a=2*x[:,1]-1; b=2*x[:,2]-1; c=2*x[:,3]-1
        return .8*z+.4*a-.3*b+2.2*z*a+1.5*a*b*c+.1*c
    if kind=="additive": return (x-.5)@np.arange(1,x.shape[1]+1,dtype=float)
    if kind=="null": return np.zeros(len(x))
    raise ValueError(f"unknown response: {kind}")

def sobol_indices(model,dimension,n=4096,seed=123,max_order=3):
    if dimension<2 or not 1<=max_order<=dimension or n<2: raise ValueError("dimension >= 2, max_order in [1, dimension], and n >= 2 are required")
    rng=np.random.default_rng(seed); A=rng.random((n,dimension)); B=rng.random((n,dimension))
    fA=np.asarray(model(A),float); fB=np.asarray(model(B),float)
    if fA.shape!=(n,) or fB.shape!=(n,): raise ValueError("model must return shape (n,)")
    if not np.all(np.isfinite(fA)) or not np.all(np.isfinite(fB)): raise ValueError("model outputs must be finite")
    var=float(np.var(np.concatenate([fA,fB]),ddof=1))
    if var<1e-20: return {"variance":var,"first_order":[0.]*dimension,"total_order":[0.]*dimension,
        "interactions":[],"warning":"zero-variance response; indices are undefined"}
    first=[]; total=[]; pure={}
    for i in range(dimension):
        AB=A.copy(); AB[:,i]=B[:,i]; fAB=np.asarray(model(AB),float)
        if fAB.shape!=(n,) or not np.all(np.isfinite(fAB)): raise ValueError("model outputs must be finite vectors of length n")
        first.append(float(np.mean(fB*(fAB-fA))/var)); pure[(i,)]=first[-1]
        total.append(float(np.mean((fA-fAB)**2)/(2*var)))
    interactions=[]
    for order in range(2,max_order+1):
        for subset in itertools.combinations(range(dimension),order):
            AB=A.copy(); AB[:,subset]=B[:,subset]; fAB=np.asarray(model(AB),float)
            if fAB.shape!=(n,) or not np.all(np.isfinite(fAB)): raise ValueError("model outputs must be finite vectors of length n")
            closed=float(np.mean(fB*(fAB-fA))/var)
            lower=sum(pure[sub] for r in range(1,order) for sub in itertools.combinations(subset,r))
            value=closed-lower; pure[subset]=value
            interactions.append({"subset":list(subset),"order":order,"closed_index":closed,"pure_index":value})
    return {"variance":var,"first_order":first,"total_order":total,"interactions":interactions,
      "estimators":{"closed":"mean(f(B)*(f(A_B_subset)-f(A)))/Var(Y)",
      "total":"mean((f(A)-f(A_Bi))^2)/(2*Var(Y))","pure":"closed_subset - sum(pure_proper_subsets)"},
      "assumption":"independent uniform inputs; deterministic response function",
      "warning":"Sobol decomposition assumes independent factors; correlated empirical columns require a different design"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--kind",choices=["pair_triple","additive","null"],default="pair_triple")
    ap.add_argument("--dimension",type=int,default=4); ap.add_argument("--max-order",type=int,default=3)
    ap.add_argument("--n",type=int,default=4096); ap.add_argument("--seed",type=int,default=123)
    ap.add_argument("--out",default="results/sobol_interactions"); a=ap.parse_args()
    def model(x):
        if a.kind=="pair_triple" and x.shape[1]<4: raise ValueError("pair_triple requires dimension >= 4")
        return response(x,a.kind)
    result=sobol_indices(model,a.dimension,a.n,a.seed,a.max_order)
    result.update({"kind":a.kind,"n":a.n,"seed":a.seed,"dimension":a.dimension})
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); (out/"sobol.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
