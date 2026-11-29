#!/usr/bin/env python3
"""Fit and falsify Psi(W)=A Z^gamma exp(-beta/r_eff) on grouped synthetic data.
Input: dataset.csv from rnn_extended_audit.py. Targets are positive proxies,
not a Baik-Ben Arous-Peche outlier statistic. Dependencies: Python 3.10+, NumPy.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

HISTORICAL = {"A": 2.099, "gamma": 0.650, "beta": 0.800}


def psi(z, r_eff, A, gamma, beta):
    z, r = np.asarray(z, float), np.asarray(r_eff, float)
    if np.any(~np.isfinite(z)) or np.any(z < 0):
        raise ValueError("Z must be finite and non-negative")
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        raise ValueError("r_eff must be finite and positive")
    if A <= 0 or gamma < 0 or beta < 0:
        raise ValueError("Require A>0, gamma>=0 and beta>=0")
    return A * np.power(z, gamma) * np.exp(-beta / r)


def _fit_linear_log(x, y):
    coef, *_ = np.linalg.lstsq(x, np.log(y), rcond=None)
    return coef


def fit_psi(rows, target):
    z=np.asarray([float(r["Z"]) for r in rows])
    rank=np.asarray([float(r["r_eff"]) for r in rows])
    y=np.asarray([float(r[target]) for r in rows])
    mask=np.isfinite(z)&np.isfinite(rank)&np.isfinite(y)&(z>0)&(rank>0)&(y>0)
    z,rank,y=z[mask],rank[mask],y[mask]
    if len(y)<4 or len(np.unique(z))<2:
        raise ValueError("Need >=4 positive rows and >=2 distinct Z values")
    x=np.column_stack([np.ones(len(y)),np.log(z),-1.0/rank])
    ly=np.log(y); candidates=[]
    # Enumerate active constraints for gamma and beta (both non-negative).
    for free in ((),(1,),(2,),(1,2)):
        cols=[0,*free]
        coef,*_=np.linalg.lstsq(x[:,cols],ly,rcond=None)
        full=np.zeros(3); full[cols]=coef
        if full[1]>=-1e-10 and full[2]>=-1e-10:
            residual=ly-x@full
            candidates.append((float(residual@residual),full))
    if not candidates: raise ValueError("Constrained fit failed")
    sse,best=min(candidates,key=lambda item:item[0])
    return {"A":float(np.exp(best[0])),"gamma":float(max(0,best[1])),
            "beta":float(max(0,best[2])),"train_log_sse":sse,"n_train":int(len(y))}


def fit_baseline(rows,target,kind):
    y=np.asarray([float(r[target]) for r in rows])
    if kind=="rho_rank":
        x=np.column_stack([np.ones(len(rows)),
            [np.log(float(r["rho"])) for r in rows],
            [-1.0/float(r["r_eff"]) for r in rows]])
    elif kind=="z_only":
        x=np.column_stack([np.ones(len(rows)),[np.log(float(r["Z"])) for r in rows]])
    else: raise ValueError(kind)
    return _fit_linear_log(x,y)


def predict_baseline(rows,coef,kind):
    if kind=="rho_rank":
        x=np.column_stack([np.ones(len(rows)),
            [np.log(float(r["rho"])) for r in rows],
            [-1.0/float(r["r_eff"]) for r in rows]])
    else:
        x=np.column_stack([np.ones(len(rows)),[np.log(float(r["Z"])) for r in rows]])
    return np.exp(x@coef)


def predict(rows,params):
    return np.asarray([psi(float(r["Z"]),float(r["r_eff"]),params["A"],
                           params["gamma"],params["beta"]) for r in rows])


def metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    err=p-y; den=float(np.sum((y-y.mean())**2))
    return {"n":int(len(y)),"rmse":float(np.sqrt(np.mean(err**2))),
            "mae":float(np.mean(np.abs(err))),
            "r2":float(1-np.sum(err**2)/den) if den>1e-15 else None,
            "log_rmse":float(np.sqrt(np.mean((np.log(p)-np.log(y))**2)))
              if np.all((p>0)&(y>0)) else None}


def collapse(rows,target):
    groups={}
    for row in rows:
        try: vals={k:float(row[k]) for k in ("rho","H","r_eff","Z",target,"alpha_w")}
        except (KeyError,TypeError,ValueError): continue
        if not all(np.isfinite(v) for v in vals.values()): continue
        key=(str(row["matrix_id"]),vals["alpha_w"])
        if key not in groups:
            groups[key]={**vals,"matrix_id":key[0],"alpha_w":key[1],
                         "family":str(row["family"]),"n":int(row["n"]),"ys":[]}
        groups[key]["ys"].append(vals[target])
    result=[]
    for row in groups.values():
        row[target]=float(np.mean(row.pop("ys"))); result.append(row)
    return result


def folds(rows,axis):
    vals=sorted({r["family"] for r in rows}) if axis=="family" else sorted({r["n"] for r in rows})
    key="family" if axis=="family" else "n"
    return [(f"LOFO:{v}" if axis=="family" else f"LODO:{v}",
             [r for r in rows if r[key]!=v],[r for r in rows if r[key]==v]) for v in vals]


def evaluate(rows,target,axis):
    out=[]
    for label,train,test in folds(rows,axis):
        tr=[r for r in train if r["Z"]>0 and r["r_eff"]>0 and r["rho"]>0 and r[target]>0]
        te=[r for r in test if r["Z"]>0 and r["r_eff"]>0 and r["rho"]>0 and r[target]>0]
        if len(tr)<4 or not te:
            out.append({"fold":label,"status":"INSUFFICIENT_POSITIVE_ROWS",
                        "train_rows":len(train),"test_rows":len(test),
                        "train_fit_rows":len(tr),"test_fit_rows":len(te)})
            continue
        try:
            fitted=fit_psi(tr,target)
            base_rr=fit_baseline(tr,target,"rho_rank")
            base_z=fit_baseline(tr,target,"z_only")
        except (ValueError,np.linalg.LinAlgError) as exc:
            out.append({"fold":label,"status":"FIT_FAILED","reason":str(exc)}); continue
        y=np.asarray([r[target] for r in te])
        out.append({"fold":label,"status":"OK","train_rows":len(train),"test_rows":len(test),
          "train_fit_rows":len(tr),"test_fit_rows":len(te),
          "unique_train_matrices":len({r["matrix_id"] for r in tr}),
          "unique_test_matrices":len({r["matrix_id"] for r in te}),
          "fitted_parameters":{k:fitted[k] for k in ("A","gamma","beta")},
          "fitted_psi_metrics":metrics(y,predict(te,fitted)),
          "historical_parameters":HISTORICAL,
          "historical_psi_metrics":metrics(y,predict(te,HISTORICAL)),
          "baseline_rho_rank_metrics":metrics(y,predict_baseline(te,base_rr,"rho_rank")),
          "baseline_z_only_metrics":metrics(y,predict_baseline(te,base_z,"z_only"))})
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",required=True)
    ap.add_argument("--out",default="results/psi_model")
    ap.add_argument("--target",default="resolvent_peak_grid",
                    choices=["resolvent_peak_grid","Gmax"])
    a=ap.parse_args()
    with Path(a.dataset).open(newline="",encoding="utf-8") as f: source=list(csv.DictReader(f))
    rows=collapse(source,a.target)
    if not rows: raise SystemExit("No usable matrix/alpha observations")
    result={"target":a.target,
      "target_interpretation":"synthetic positive proxy only; not BBP_obs or a BBP outlier statistic",
      "formula":"Psi=A*(alpha_w*rho*H)^gamma*exp(-beta/r_eff)",
      "Z":"alpha_w*rho(W)*Henrici_H(W)",
      "r_eff":"participation ratio (sum(sigma_i^2))^2/sum(sigma_i^4)",
      "historical_parameters":HISTORICAL,
      "fit_objective":"training-fold ordinary least squares in log target",
      "baselines":{"B0":"log(y)=c+b1*log(rho)-b2/r_eff","B1":"log(y)=c+b*log(Z)"},
      "split_unit":"matrix_id; all alpha/gain/repeat rows from a matrix stay in one fold",
      "zero_domain":"Z=0 rows excluded from log fitting; no pseudocount",
      "source_rows":len(source),"matrix_alpha_rows":len(rows),
      "unique_matrices":len({r['matrix_id'] for r in rows}),
      "lofo":evaluate(rows,a.target,"family"),"lodo":evaluate(rows,a.target,"dimension"),
      "limitations":[
       "Gmax and resolvent_peak_grid are proxy targets, not the undefined BBP_obs",
       "historical coefficients are locked comparators, not verified estimates",
       "parameters are refitted inside each training fold only",
       "log-space fitting does not minimize original-scale squared error",
       "no confidence interval is claimed; matrix-cluster bootstrap is still required",
       "small synthetic LOFO/LODO results are falsification evidence only"]}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/"psi_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
