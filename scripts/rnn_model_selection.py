#!/usr/bin/env python3
"""Compare M1-M4 against a finite-time Lyapunov target on synthetic RNNs.

Leave-one-generator-family-out evaluation. All preprocessing and Phi-threshold
selection use training families only. Synthetic results are not empirical proof.
Dependencies: numpy. BBP_obs is deliberately not fabricated.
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
    "M0_rho_only": ["rho"],
    "M1": ["H", "alpha_w", "rho", "r_eff"],
    "M2": ["Z", "r_eff"],
    "M3": ["Z", "H", "alpha_w", "rho", "r_eff"],
    "M4": ["Z", "alpha_rho", "r_eff"],
}

def design(rows, names):
    return np.asarray([[float(r[k]) for k in names] for r in rows], dtype=float)

def fit_ridge(x, y, ridge=1e-6, sample_weight=None):
    if sample_weight is None:
        sw=np.ones(len(x),dtype=float)
    else:
        sw=np.asarray(sample_weight,dtype=float)
        if sw.shape != (len(x),) or np.any(sw<=0) or not np.all(np.isfinite(sw)):
            raise ValueError("sample_weight must be finite, positive and row-aligned")
    sw=sw/np.sum(sw)
    mu=np.average(x,axis=0,weights=sw)
    variance=np.average((x-mu)**2,axis=0,weights=sw)
    sd=np.sqrt(variance); sd[sd<1e-12]=1.0
    xs=(x-mu)/sd
    xa=np.column_stack([np.ones(len(xs)),xs])
    penalty=np.eye(xa.shape[1])*ridge; penalty[0,0]=0
    beta=np.linalg.solve(xa.T@(sw[:,None]*xa)+penalty,xa.T@(sw*y))
    return mu,sd,beta

def predict_ridge(model,x):
    mu,sd,beta=model
    return np.column_stack([np.ones(len(x)),(x-mu)/sd])@beta

def regression_metrics(y,p,sample_weight=None):
    y=np.asarray(y,dtype=float); p=np.asarray(p,dtype=float)
    w=np.ones(len(y),dtype=float) if sample_weight is None else np.asarray(sample_weight,dtype=float)
    w=w/np.sum(w)
    mse=float(np.sum(w*(y-p)**2))
    mae=float(np.sum(w*np.abs(y-p)))
    mean=float(np.sum(w*y))
    denom=float(np.sum(w*(y-mean)**2))
    return {"mse":mse,"mae":mae,
            "r2":1.0-mse/denom if denom>1e-15 else float("nan")}

def binary_pr_auc(y_true, scores):
    """Average precision (step-wise PR area); returns NaN for single-class data."""
    y=np.asarray(y_true,dtype=int); s=np.asarray(scores,dtype=float)
    if y.shape!=s.shape or len(y)==0 or len(np.unique(y))<2:
        return float("nan")
    order=np.argsort(-s,kind="mergesort")
    y=y[order]
    tp=np.cumsum(y==1); fp=np.cumsum(y==0)
    precision=tp/np.maximum(tp+fp,1)
    recall=tp/max(int(np.sum(y==1)),1)
    return float(np.sum((recall-np.r_[0.0,recall[:-1]])*precision))

def balanced_accuracy(y,p,sample_weight=None):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int)
    w=np.ones(len(y),dtype=float) if sample_weight is None else np.asarray(sample_weight,dtype=float)
    recalls=[]
    for cls in (0,1):
        mask=(y==cls)
        if np.any(mask):
            recalls.append(float(np.sum(w[mask]*(p[mask]==cls))/np.sum(w[mask])))
    return float(np.mean(recalls)) if recalls else float("nan")

def select_phi_threshold(phi, labels, sample_weight=None):
    finite=np.isfinite(phi); phi=np.asarray(phi)[finite]; labels=np.asarray(labels)[finite]
    weights=np.ones(len(phi),dtype=float) if sample_weight is None else np.asarray(sample_weight,dtype=float)[finite]
    if len(phi)<4 or len(np.unique(labels))<2: return float("nan")
    u=np.unique(phi); eps=max(1e-9,float(np.ptp(u))*1e-9)
    candidates=np.r_[u[0]-eps,(u[:-1]+u[1:])/2,u[-1]+eps]
    scores=[balanced_accuracy(labels,(phi>t).astype(int),weights) for t in candidates]
    best=max(range(len(scores)),key=lambda i:scores[i])
    return float(candidates[best])

def make_dataset(a):
    rows=[]
    for family in a.families:
      for n in a.n:
       strengths=a.strengths if family=="jordan" else [0.0]
       for strength in strengths:
        for seed in a.seeds:
         for rho_target in a.rhos:
          w=make_matrix(family,n,rho_target,seed,strength)
          rho=spectral_radius(w); h=nonnormality_h(w)
          rpr=participation_rank(w); rent=entropy_rank(w)
          gmax,_=transient_gain(w,min(a.horizon,max(5,n)))
          rsv=resolvent_peak(w,points=a.resolvent_points)
          matrix_id=f"{family}|N{n}|s{seed}|j{strength:g}|rho_target{rho_target:g}"
          lyapunov_by_gain={}
          for g in a.gains:
            lyapunov_by_gain[g]=top_lyapunov_rnn(
                w,g,seed+a.lyapunov_seed_offset,steps=a.steps,burn=a.burn)
          for alpha_value in a.alphas:
           z=alpha_value*rho*h if np.isfinite(h) else float("nan")
           alpha_rho=alpha_value*rho
           phi=math.log(z)-a.lambda_phi*math.log(rpr) if z>0 and rpr>0 else float("nan")
           for g in a.gains:
            lyap=lyapunov_by_gain[g]
            if not np.isfinite(lyap): continue
            eps=1e-3
            label=("CHAOS" if lyap>eps else "STABLE" if lyap < -eps else "INDETERMINATE")
            rows.append({
              "obs_id":f"{matrix_id}|alpha_w={alpha_value:g}|g={g:g}",
              "matrix_id":matrix_id,"family":family,"n":n,"seed":seed,
              "strength":strength,"g":g,"rho":rho,"H":h,
              "alpha_w":alpha_value,"r_eff":rpr,"r_entropy":rent,
              "Z":z,"alpha_rho":alpha_rho,"Phi":phi,
              "Gmax":gmax,"resolvent_peak":rsv,"lyapunov":lyap,
              "chaos_label":int(lyap>a.lyapunov_cutoff) if abs(lyap)>a.lyapunov_cutoff else -1,
              "chaos_status":label
            })
    return rows

def _matrix_balanced_weights(rows):
    counts={}
    for r in rows:
        counts[r["matrix_id"]]=counts.get(r["matrix_id"],0)+1
    return np.asarray([1.0/counts[r["matrix_id"]] for r in rows],dtype=float)

def _inner_grouped_ridge_score(rows, features, ridge):
    families=sorted({r["family"] for r in rows})
    scores=[]
    for held in families:
        tr=[r for r in rows if r["family"]!=held]
        va=[r for r in rows if r["family"]==held]
        if len(tr)<5 or len(va)<2:
            continue
        xt=design(tr,features); xv=design(va,features)
        mt=np.all(np.isfinite(xt),axis=1); mv=np.all(np.isfinite(xv),axis=1)
        if mt.sum()<5 or mv.sum()<2:
            continue
        yt=np.asarray([r["lyapunov"] for r in tr])[mt]
        yv=np.asarray([r["lyapunov"] for r in va])[mv]
        weights=_matrix_balanced_weights(np.asarray(tr,dtype=object)[mt].tolist())
        validation_rows=np.asarray(va,dtype=object)[mv].tolist()
        validation_weights=_matrix_balanced_weights(validation_rows)
        model=fit_ridge(xt[mt],yt,ridge,weights)
        scores.append(regression_metrics(yv,predict_ridge(model,xv[mv]),validation_weights)["mse"])
    return float(np.mean(scores)) if scores else float("inf")

def run_models(rows,families,ridge_grid=(1e-6,1e-4,1e-2,1.0)):
    """Outer LOFO; ridge is selected only inside outer-training families.

    Rows sharing matrix_id (including alpha/gain variants) receive equal total
    training weight. The held-out family is never used for preprocessing/tuning.
    """
    results=[]; predictions=[]
    for held in families:
      train=[r for r in rows if r["family"]!=held]
      test=[r for r in rows if r["family"]==held]
      if len(train)<10 or len(test)<3: continue
      ytr=np.array([r["lyapunov"] for r in train])
      yte=np.array([r["lyapunov"] for r in test])
      for model_name,features in MODEL_FEATURES.items():
       xtr=design(train,features); xte=design(test,features)
       mtr=np.all(np.isfinite(xtr),axis=1); mte=np.all(np.isfinite(xte),axis=1)
       if mtr.sum()<10 or mte.sum()<3: continue
       tr_valid=np.asarray(train,dtype=object)[mtr].tolist()
       x_train=xtr[mtr]; y_train=ytr[mtr]
       weights=_matrix_balanced_weights(tr_valid)
       tuning=[(float(_inner_grouped_ridge_score(tr_valid,features,ridge)),float(ridge))
               for ridge in ridge_grid]
       finite=[item for item in tuning if np.isfinite(item[0])]
       selected=min(finite,key=lambda item:item[0])[1] if finite else float(ridge_grid[0])
       model=fit_ridge(x_train,y_train,selected,weights)
       pred=predict_ridge(model,xte[mte])
       test_valid=np.asarray(test,dtype=object)[mte].tolist()
       test_weights=_matrix_balanced_weights(test_valid)
       results.append({"held_out_family":held,"model":model_name,
                       "selected_ridge_inner_cv":selected,
                       "inner_cv_mse":min((x[0] for x in finite),default=float("nan")),
                       "train_rows":int(mtr.sum()),"test_rows":int(mte.sum()),
                       "train_matrices":len({r["matrix_id"] for r in tr_valid}),
                       **regression_metrics(yte[mte],pred,test_weights)})
       for r,p in zip(np.asarray(test,dtype=object)[mte],pred):
        predictions.append({"held_out_family":held,"model":model_name,
          "matrix_id":r["matrix_id"],"family":r["family"],"n":r["n"],
          "g":r["g"],"y_true":r["lyapunov"],"y_pred":float(p)})
    return results,predictions

def run_phi(rows,families):
    out=[]
    for held in families:
      train=[r for r in rows if r["family"]!=held and np.isfinite(r["Phi"]) and r["chaos_label"]>=0]
      test=[r for r in rows if r["family"]==held and np.isfinite(r["Phi"]) and r["chaos_label"]>=0]
      if len(train)<4 or len(test)<3: continue
      train_weights=_matrix_balanced_weights(train)
      test_weights=_matrix_balanced_weights(test)
      threshold=select_phi_threshold(np.array([r["Phi"] for r in train]),
                                     np.array([r["chaos_label"] for r in train]),
                                     train_weights)
      yt=np.array([r["chaos_label"] for r in test])
      if not np.isfinite(threshold):
       status="TRAIN_SINGLE_CLASS"; score=None
      else:
       yp=(np.array([r["Phi"] for r in test])>threshold).astype(int)
       status="OK"; score=balanced_accuracy(yt,yp,test_weights)
      fixed=balanced_accuracy(yt,(np.array([r["Phi"] for r in test])>0.773).astype(int),test_weights)
      out.append({"held_out_family":held,"phi_threshold_train_only":threshold,
        "train_rows":len(train),"test_rows":len(test),"status":status,
        "test_balanced_accuracy":score,"locked_threshold_0.773_balanced_accuracy":fixed,
        "test_pr_auc":binary_pr_auc(yt,np.array([r["Phi"] for r in test])) if len(np.unique(yt))==2 else float("nan"),
        "test_prevalence":float(np.mean(yt)) if len(yt) else float("nan"),
        "indeterminate_rows_excluded":"yes"})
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
    ap.add_argument("--lyapunov-cutoff",type=float,default=1e-3,
                    help="Numerical indifference band; labels inside +/- cutoff are indeterminate.")
    ap.add_argument("--ridge-grid",nargs="+",type=float,default=[1e-6,1e-4,1e-2,1.0])
    ap.add_argument("--lyapunov-seed-offset",type=int,default=900001)
    a=ap.parse_args()
    if any(n<2 for n in a.n): raise SystemExit("All dimensions must be >= 2")
    if a.burn>=a.steps: raise SystemExit("--burn must be smaller than --steps")
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=make_dataset(a)
    if not rows: raise SystemExit("No finite Lyapunov observations generated.")
    def write_csv(name,data,empty_fields):
      fields=list(data[0]) if data else empty_fields
      with (out/name).open("w",newline="",encoding="utf-8") as f:
       w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(data)
    write_csv("dataset.csv",rows,list(rows[0]))
    model_results,preds=run_models(rows,a.families,a.ridge_grid)
    write_csv("model_comparison.csv",model_results,
      ["held_out_family","model","train_rows","test_rows","mse","mae","r2"])
    write_csv("predictions.csv",preds,
      ["held_out_family","model","matrix_id","family","n","g","y_true","y_pred"])
    phi=run_phi(rows,a.families)
    write_csv("phi_thresholds.csv",phi,
      ["held_out_family","phi_threshold_train_only","status"])
    summary={
      "purpose":"synthetic exploratory model comparison; not validation of user-reported claims",
      "target":"finite-time top Lyapunov exponent of x[t+1]=tanh(g W x[t])",
      "split":"outer leave-one-family-out; inner leave-one-family-out selects ridge; preprocessing is fit on outer training only",
      "ridge_grid":a.ridge_grid,
      "matrix_weighting":"each matrix_id has equal total training weight despite alpha/gain rows",
      "label_policy":"CHAOS/STABLE only outside +/- lyapunov_cutoff; otherwise INDETERMINATE (-1); this is a numerical band, not 3-SE unless repeated estimates are supplied.",
      "phi_threshold":"selected on training families only; fixed 0.773 also reported as a locked comparator",
      "models":MODEL_FEATURES,"rows":len(rows),"families":a.families,
      "rhos":a.rhos,"alphas":a.alphas,"model_result_rows":len(model_results),
      "phi_result_rows":len(phi),
      "limitations":[
       "synthetic generators only; not user original data",
       "ridge regression is a baseline, not a claim of optimal model",
       "finite-time Lyapunov estimates near zero are explicitly INDETERMINATE",
       "alpha variants share one matrix_id and one Lyapunov target; matrix-balanced weights prevent row-count domination",
       "nested ridge selection uses inner leave-one-family-out; families fewer than two usable groups can make tuning unavailable",
       "multiple gain rows share a matrix_id; use matrix-grouped bootstrap for uncertainty",
       "Phi threshold is tuned on training families and needs nested validation for model selection",
       "BBP_obs is not computed because its observable and null model remain undefined",
       "predictive performance does not establish causality"
      ]}
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Generated {len(rows)} observations")
    print(f"Saved dataset, model comparison, predictions, Phi thresholds and summary to {out}")

if __name__=="__main__": main()
