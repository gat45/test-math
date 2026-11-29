#!/usr/bin/env python3
"""Compare M1-M4 against an independently measured RNN Lyapunov target.

Synthetic-only research harness. Uses generator-family holdout (LOFO).
All feature scaling and model fitting use training families only.
The Phi classification threshold is selected on training families only.
Dependencies: numpy. No BBP statistic is invented.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from rnn_hypothesis_tests import (
    make_matrix, spectral_radius, nonnormality_h, participation_rank,
    entropy_rank, transient_gain, resolvent_peak, top_lyapunov_rnn
)

MODEL_FEATURES = {
    "M1": ["H", "alpha_w", "rho", "r_eff"],
    "M2": ["Z", "r_eff"],
    "M3": ["Z", "H", "alpha_w", "rho", "r_eff"],
    "M4": ["Z", "alpha_rho", "r_eff"],
}

def design(rows, names):
    return np.asarray([[float(r[k]) for k in names] for r in rows], dtype=float)

def fit_ridge(x, y, ridge=1e-6):
    mu=x.mean(axis=0); sd=x.std(axis=0); sd[sd<1e-12]=1.0
    xs=(x-mu)/sd
    xa=np.column_stack([np.ones(len(xs)),xs])
    penalty=np.eye(xa.shape[1])*ridge; penalty[0,0]=0
    beta=np.linalg.solve(xa.T@xa+penalty,xa.T@y)
    return (mu,sd,beta)

def predict_ridge(model,x):
    mu,sd,beta=model
    return np.column_stack([np.ones(len(x)),(x-mu)/sd])@beta

def regression_metrics(y,p):
    mse=float(np.mean((y-p)**2))
    denom=float(np.sum((y-y.mean())**2))
    r2=1.0-float(np.sum((y-p)**2))/denom if denom>1e-15 else float("nan")
    mae=float(np.mean(np.abs(y-p)))
    return {"mse":mse,"mae":mae,"r2":r2}

def balanced_accuracy(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int)
    vals=[]
    for cls in (0,1):
        m=y==cls
        if np.any(m): vals.append(float(np.mean(p[m]==cls)))
    return float(np.mean(vals)) if vals else float("nan")

def select_phi_threshold(phi, labels):
    # Train-only search. Midpoints between unique values; optimize balanced accuracy.
    finite=np.isfinite(phi)
    phi=np.asarray(phi)[finite]; labels=np.asarray(labels)[finite]
    if len(phi)<4 or len(np.unique(labels))<2: return float("nan")
    u=np.unique(phi)
    candidates=np.r_[-np.inf,(u[:-1]+u[1:])/2,np.inf]
    scores=[balanced_accuracy(labels,(phi>t).astype(int)) for t in candidates]
    best=max(range(len(scores)),key=lambda i:(scores[i],-abs(candidates[i]) if np.isfinite(candidates[i]) else -np.inf))
    return float(candidates[best])

def make_dataset(args):
    rows=[]
    for family in args.families:
      for n in args.n:
       strengths=args.strengths if family=="jordan" else [0.0]
       for strength in strengths:
        for seed in args.seeds:
         for rho_target in args.rhos:
          for alpha_value in args.alphas:
           w=make_matrix(family,n,rho_target,seed,strength)
           rho=spectral_radius(w); h=nonnormality_h(w)
           args.alpha_w=alpha_value
         rpr=participation_rank(w); rent=entropy_rank(w)
           z=args.alpha_w*rho*h if np.isfinite(h) else float("nan")
         alpha_rho=args.alpha_w*rho
           phi=(math.log(z)-args.lambda_phi*math.log(rpr)) if z>0 and rpr>0 else float("nan")
           gmax,_=transient_gain(w,min(args.horizon,max(5,n)))
           rsv=resolvent_peak(w,points=args.resolvent_points)
           matrix_id=f"{family}|N{n}|s{seed}|j{strength:g}|rho{rho:.4g}|a{args.alpha_w:.4g}"
           for g in args.gains:
            lyap=top_lyapunov_rnn(w,g,seed+args.lyapunov_seed_offset,
                                  steps=args.steps,burn=args.burn)
            if not np.isfinite(lyap): continue
            rows.append({
            "matrix_id":matrix_id,"family":family,"n":n,"seed":seed,
            "strength":strength,"g":g,"rho":rho,"H":h,
            "alpha_w":args.alpha_w,"r_eff":rpr,"r_entropy":rent,
            "Z":z,"alpha_rho":alpha_rho,"Phi":phi,
            "Gmax":gmax,"resolvent_peak":rsv,"lyapunov":lyap,
            "chaos_label":int(lyap>args.lyapunov_cutoff)
          })
    return rows

def run_models(rows, families):
    results=[]; predictions=[]
    for held in families:
      train=[r for r in rows if r["family"]!=held]
      test=[r for r in rows if r["family"]==held]
      if len(train)<10 or len(test)<3: continue
      ytr=np.array([r["lyapunov"] for r in train])
      yte=np.array([r["lyapunov"] for r in test])
      for model_name,features in MODEL_FEATURES.items():
       xtr=design(train,features); xte=design(test,features)
       # Rows with invalid log-derived features are excluded consistently per model.
       mtr=np.all(np.isfinite(xtr),axis=1); mte=np.all(np.isfinite(xte),axis=1)
       if mtr.sum()<10 or mte.sum()<3: continue
       model=fit_ridge(xtr[mtr],ytr[mtr])
       pred=predict_ridge(model,xte[mte])
       met=regression_metrics(yte[mte],pred)
       results.append({"held_out_family":held,"model":model_name,
                       "train_rows":int(mtr.sum()),"test_rows":int(mte.sum()),**met})
       for r,p in zip(np.asarray(test,dtype=object)[mte],pred):
        predictions.append({"held_out_family":held,"model":model_name,
                            "matrix_id":r["matrix_id"],"family":r["family"],
                            "n":r["n"],"g":r["g"],"y_true":r["lyapunov"],
                            "y_pred":float(p)})
    return results,predictions

def run_phi(rows,families,cutoff):
    out=[]
    for held in families:
      train=[r for r in rows if r["family"]!=held and np.isfinite(r["Phi"])]
      test=[r for r in rows if r["family"]==held and np.isfinite(r["Phi"])]
      if len(train)<4 or len(test)<3: continue
      threshold=select_phi_threshold(
        np.array([r["Phi"] for r in train]),
        np.array([r["chaos_label"] for r in train]))
      if not np.isfinite(threshold): status="TRAIN_SINGLE_CLASS"
      else:
       yt=np.array([r["chaos_label"] for r in test])
       yp=(np.array([r["Phi"] for r in test])>threshold).astype(int)
       status="OK"
      out.append({"held_out_family":held,"phi_threshold_train_only":threshold,
                  "train_rows":len(train),"test_rows":len(test),"status":status,
                  "test_balanced_accuracy":balanced_accuracy(yt,yp) if status=="OK" else None,
                  "claimed_threshold_0.773_balanced_accuracy":
                    balanced_accuracy(yt,(np.array([r["Phi"] for r in test])>0.773).astype(int))
                    if len(np.unique(yt))>1 else None})
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="results/model_selection")
    ap.add_argument("--n",nargs="+",type=int,default=[24,40])
    ap.add_argument("--seeds",nargs="+",type=int,default=list(range(8)))
    ap.add_argument("--families",nargs="+",default=["normal","jordan","gaussian","sparse","lowrank_plus_noise"])
    ap.add_argument("--rhos",nargs="+",type=float,default=[0.55,0.85,1.15])
    ap.add_argument("--alphas",nargs="+",type=float,default=[0.5,1.0,1.5])
    ap.add_argument("--lambda-phi",type=float,default=-0.07)
    ap.add_argument("--gains",nargs="+",type=float,default=[0.6,0.8,1.0,1.2,1.4])
    ap.add_argument("--strengths",nargs="+",type=float,default=[0.0,0.15,0.35,0.7])
    ap.add_argument("--steps",type=int,default=1000)
    ap.add_argument("--burn",type=int,default=250)
    ap.add_argument("--horizon",type=int,default=20)
    ap.add_argument("--resolvent-points",type=int,default=32)
    ap.add_argument("--lyapunov-cutoff",type=float,default=1e-3)
    ap.add_argument("--lyapunov-seed-offset",type=int,default=900001)
    a=ap.parse_args()
    if any(n<2 for n in a.n): raise SystemExit("All dimensions must be >= 2")
    if a.burn>=a.steps: raise SystemExit("--burn must be smaller than --steps")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=make_dataset(a)
    if not rows: raise SystemExit("No finite Lyapunov observations generated.")
    with (out/"dataset.csv").open("w",newline="",encoding="utf-8") as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    model_results,preds=run_models(rows,a.families)
    with (out/"model_comparison.csv").open("w",newline="",encoding="utf-8") as f:
      fields=list(model_results[0]) if model_results else ["held_out_family","model","train_rows","test_rows","mse","mae","r2"]
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(model_results)
    with (out/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
      fields=list(preds[0]) if preds else ["held_out_family","model","matrix_id","family","n","g","y_true","y_pred"]
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(preds)
    phi=run_phi(rows,a.families,a.lyapunov_cutoff)
    with (out/"phi_thresholds.csv").open("w",newline="",encoding="utf-8") as f:
      fields=list(phi[0]) if phi else ["held_out_family","phi_threshold_train_only","status"]
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(phi)
    summary={
      "purpose":"synthetic exploratory model comparison; not validation of user-reported claims",
      "target":"finite-time top Lyapunov exponent of x[t+1]=tanh(g W x[t])",
      "split":"leave-one-generator-family-out; all rows from held-out family excluded from fitting",
      "phi_threshold":"selected on training families only; fixed 0.773 also reported as a locked comparator",
      "models":MODEL_FEATURES,"rows":len(rows),"families":a.families,
      "model_result_rows":len(model_results),"phi_result_rows":len(phi),
      "limitations":[
       "synthetic generators only; not user original data",
       "ridge regression is a baseline, not a claim of optimal model",
       "finite-time Lyapunov estimates may mislabel near-zero cases",
       "same matrix contributes multiple gain rows; matrix_id is retained for grouped bootstrap extensions",
       "the Phi cutoff search is exploratory and needs nested validation for hyperparameter selection",
       "BBP_obs is not computed because its observable and null model remain undefined",
       "no causal interpretation follows from predictive performance"
      ]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Generated {len(rows)} observations")
    print(f"Saved dataset, model comparison, predictions, Phi thresholds and summary to {out}")

if __name__=="__main__": main()
