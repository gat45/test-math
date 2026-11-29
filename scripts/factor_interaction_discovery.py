#!/usr/bin/env python3
"""Pairwise interaction screening for numeric experiment tables. Screening is not causal discovery."""
from __future__ import annotations
import argparse, csv, itertools, json
from pathlib import Path
import numpy as np

def read_csv(path):
    with open(path,newline="",encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("CSV is empty")
    return rows,list(rows[0].keys())

def numeric_column(rows,key):
    vals=[]
    for i,row in enumerate(rows):
        try: v=float(row[key])
        except (KeyError,TypeError,ValueError): raise ValueError(f"Column {key!r} must be numeric; invalid row {i}")
        if not np.isfinite(v): raise ValueError(f"Column {key!r} has non-finite value at row {i}")
        vals.append(v)
    return np.asarray(vals,float)

def split_indices(n,groups=None,test_fraction=.25,seed=123):
    rng=np.random.default_rng(seed)
    if groups is None:
        order=rng.permutation(n); nt=max(1,min(n-1,int(round(n*test_fraction))))
        return np.sort(order[nt:]),np.sort(order[:nt])
    unique=np.unique(groups)
    if len(unique)<2: raise ValueError("group split requires at least two unique groups")
    order=rng.permutation(unique); ng=max(1,min(len(unique)-1,int(round(len(unique)*test_fraction))))
    testset=set(order[:ng].tolist())
    te=np.array([i for i,g in enumerate(groups) if g in testset],int)
    tr=np.array([i for i,g in enumerate(groups) if g not in testset],int)
    if not len(tr) or not len(te): raise ValueError("empty split")
    return tr,te

def design_matrix(x,pairs=(),means=None,scales=None):
    x=np.asarray(x,float)
    if means is None: means=x.mean(0)
    if scales is None: scales=x.std(0)
    scales=np.where(scales<1e-12,1.,scales); z=(x-means)/scales
    cols=[np.ones((len(x),1))]+[z[:,i:i+1] for i in range(z.shape[1])]
    cols += [(z[:,i]*z[:,j])[:,None] for i,j in pairs]
    return np.column_stack(cols),means,scales

def mse(a,b): return float(np.mean((np.asarray(a)-np.asarray(b))**2))

def rankdata(x):
    x=np.asarray(x,float); order=np.argsort(x,kind="mergesort"); out=np.empty(len(x)); i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        out[order[i:j]]=0.5*((i+1)+j); i=j
    return out

def spearman(x,y):
    a,b=rankdata(x),rankdata(y)
    return None if np.std(a)==0 or np.std(b)==0 else float(np.corrcoef(a,b)[0,1])

def permute_within_groups(values, groups, rng):
    values=np.asarray(values,float)
    groups=np.asarray(groups)
    if values.ndim!=1 or groups.shape!=(len(values),): raise ValueError("values/groups shape mismatch")
    out=values.copy()
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group)
        out[ix]=values[rng.permutation(ix)]
    return out

def discover(x,y,names,groups=None,test_fraction=.25,seed=123,permutations=499,bootstrap=500,max_pairs=None):
    x=np.asarray(x,float); y=np.asarray(y,float)
    if not 0.0 < test_fraction < 1.0: raise ValueError("test_fraction must be between 0 and 1")
    if permutations < 1 or bootstrap < 1: raise ValueError("permutations and bootstrap must be >= 1")
    if max_pairs is not None and max_pairs < 1: raise ValueError("max_pairs must be >= 1")
    if groups is not None and np.asarray(groups).shape != (len(y),): raise ValueError("groups must have shape (n_rows,)")
    if x.ndim!=2 or len(x)!=len(y) or x.shape[1]!=len(names): raise ValueError("invalid X/y dimensions or names")
    if len(x)<20: raise ValueError("at least 20 rows are required")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)): raise ValueError("inputs must be finite")
    tr,te=split_indices(len(y),groups,test_fraction,seed); xt,xv=x[tr],x[te]; yt,yv=y[tr],y[te]
    train_groups=None if groups is None else np.asarray(groups)[tr]
    dmtr,means,scales=design_matrix(xt); dmte,_,_=design_matrix(xv,means=means,scales=scales)
    coef,*_=np.linalg.lstsq(dmtr,yt,rcond=None); predtr=dmtr@coef; predmain=dmte@coef
    pairs=list(itertools.combinations(range(x.shape[1]),2))
    if max_pairs is not None: pairs=pairs[:max_pairs]
    fulltr,_,_=design_matrix(xt,pairs,means,scales); fullte,_,_=design_matrix(xv,pairs,means,scales)
    cfull,*_=np.linalg.lstsq(fulltr,yt,rcond=None); predfull=fullte@cfull
    resid=yt-predtr; rng=np.random.default_rng(seed+991); residualized=[]; observed=[]
    for i,j in pairs:
        raw=((xt[:,i]-means[i])/scales[i])*((xt[:,j]-means[j])/scales[j])
        c,*_=np.linalg.lstsq(dmtr,raw,rcond=None); r=raw-dmtr@c
        residualized.append(r); d=float(r@r)
        observed.append(0. if d<1e-14 else float((r@resid)**2/d))
    null=np.zeros((permutations,len(pairs))); maxnull=np.zeros(permutations)
    for b in range(permutations):
        yp=rng.permutation(resid) if train_groups is None else permute_within_groups(resid,train_groups,rng)
        for k,r in enumerate(residualized):
            d=float(r@r); null[b,k]=0. if d<1e-14 else float((r@yp)**2/d)
        maxnull[b]=float(np.max(null[b])) if len(pairs) else 0.
    pair_rows=[]
    for k,(i,j) in enumerate(pairs):
        ptr,_,_=design_matrix(xt,[(i,j)],means,scales); pte,_,_=design_matrix(xv,[(i,j)],means,scales)
        cp,*_=np.linalg.lstsq(ptr,yt,rcond=None); mp=mse(yv,pte@cp)
        pair_rows.append({"factor_a":names[i],"factor_b":names[j],
          "train_partial_sse_reduction":float(observed[k]),
          "permutation_p_raw":(1+int(np.sum(null[:,k]>=observed[k])))/(permutations+1),
          "permutation_p_maxT":(1+int(np.sum(maxnull>=observed[k])))/(permutations+1),
          "holdout_mse_main":mse(yv,predmain),"holdout_mse_with_pair":mp,
          "holdout_delta_mse":mse(yv,predmain)-mp,"spearman":spearman(x[:,i],x[:,j])})
    improvement=(yv-predmain)**2-(yv-predfull)**2; boots=[]
    if groups is None:
        for _ in range(bootstrap): boots.append(float(np.mean(improvement[rng.integers(0,len(te),len(te))])))
    else:
        tg=np.asarray(groups)[te]; ug=np.unique(tg); members={g:np.flatnonzero(tg==g) for g in ug}
        for _ in range(bootstrap):
            sampled=rng.choice(ug,size=len(ug),replace=True); ix=np.concatenate([members[g] for g in sampled])
            boots.append(float(np.mean(improvement[ix])))
    ci=np.quantile(boots,[.025,.975]).tolist() if boots else [None,None]
    return {"n_rows":len(y),"n_train":len(tr),"n_test":len(te),
      "n_groups":int(len(np.unique(groups))) if groups is not None else None,
      "split":"group_holdout" if groups is not None else "row_holdout","seed":seed,"permutations":permutations,
      "main_effect_holdout_mse":mse(yv,predmain),"all_pairwise_holdout_mse":mse(yv,predfull),
      "all_pairwise_delta_mse":mse(yv,predmain)-mse(yv,predfull),
      "all_pairwise_delta_mse_bootstrap_95ci":ci,
      "pair_results":sorted(pair_rows,key=lambda r:(r["permutation_p_maxT"],-r["holdout_delta_mse"])),
      "permutation_scheme":"global residual permutation" if train_groups is None else "residual permutation restricted within training groups",
      "warning":"screening only; permutation validity requires exchangeability under the null; within-group permutation preserves group blocks but does not establish causality"}

def make_demo(seed=7,n=1200):
    rng=np.random.default_rng(seed); x=rng.uniform(-1,1,(n,5))
    groups=np.repeat(np.arange(max(2,n//20)),20)[:n]; ge=rng.normal(0,.15,len(np.unique(groups)))
    y=1.2*x[:,0]-.7*x[:,1]+.3*x[:,2]+2.5*x[:,0]*x[:,1]+1.8*x[:,1]*x[:,2]*x[:,3]+ge[groups]+rng.normal(0,.2,n)
    return x,y,groups

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input"); ap.add_argument("--target"); ap.add_argument("--factors")
    ap.add_argument("--group-col"); ap.add_argument("--out",default="results/factor_interactions")
    ap.add_argument("--seed",type=int,default=123); ap.add_argument("--permutations",type=int,default=499)
    ap.add_argument("--bootstrap",type=int,default=500); ap.add_argument("--test-fraction",type=float,default=.25)
    ap.add_argument("--max-pairs",type=int); ap.add_argument("--demo",action="store_true"); a=ap.parse_args()
    if a.demo: x,y,g=make_demo(a.seed); names=[f"x{i}" for i in range(x.shape[1])]
    else:
        if not a.input or not a.target or not a.factors: ap.error("provide --input, --target, --factors or --demo")
        rows,cols=read_csv(a.input); names=[s.strip() for s in a.factors.split(",")]
        missing=[c for c in [a.target,*names] if c not in cols]
        if missing: raise ValueError(f"missing columns: {missing}")
        x=np.column_stack([numeric_column(rows,c) for c in names]); y=numeric_column(rows,a.target)
        g=np.array([r[a.group_col] for r in rows]) if a.group_col else None
    result=discover(x,y,names,g,a.test_fraction,a.seed,a.permutations,a.bootstrap,a.max_pairs)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    if result["pair_results"]:
        with (out/"pairs.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(result["pair_results"][0])); w.writeheader(); w.writerows(result["pair_results"])
    print(json.dumps({k:v for k,v in result.items() if k!="pair_results"},indent=2))
if __name__=="__main__": main()
