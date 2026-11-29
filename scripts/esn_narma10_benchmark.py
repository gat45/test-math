#!/usr/bin/env python3
"""ESN/NARMA-10 benchmark with conditional full Lyapunov spectra (Benettin-QR)."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np

HISTORICAL_PSI = (2.099, 0.650, 0.800)
HISTORICAL_PHI_LAMBDA = -0.07


def spectral_radius(w):
    return float(np.max(np.abs(np.linalg.eigvals(w))))


def normalize_radius(w, target):
    rho = spectral_radius(w)
    if not np.isfinite(rho) or rho <= 1e-14:
        raise ValueError("Cannot normalize a zero/non-finite spectral radius")
    return np.asarray(w) * (target / rho)


def make_matrix(family, n, seed, rho):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) / math.sqrt(n)
    if family == "gaussian":
        w = a
    elif family == "orthogonal":
        q, r = np.linalg.qr(rng.normal(size=(n, n)))
        w = q @ np.diag(np.sign(np.diag(r)))
    elif family == "symmetric":
        w = (a + a.T) / 2.0
    elif family == "triangular":
        w = np.triu(a, 1) * 0.35
        d = rng.uniform(0.55, 1.0, size=n)
        d[0] = 1.0
        w += np.diag(d)
    elif family == "jordan":
        w = np.eye(n) * 0.85
        if n > 1:
            w += np.diag(np.full(n - 1, 0.45), 1)
    elif family == "sparse":
        # Random sparse off-diagonal graph plus nonzero self-loops. The
        # diagonal prevents a finite sparse draw from being nilpotent (rho=0).
        w = a * (rng.random((n, n)) < 0.12)
        w += np.diag(rng.uniform(0.1, 0.5, size=n))
    elif family == "lowrank":
        rank = max(1, n // 8)
        w = (rng.normal(size=(n, rank)) @ rng.normal(size=(rank, n))) / n + 0.15 * a
    else:
        raise ValueError(f"Unknown matrix family: {family}")
    return normalize_radius(w, rho)


def henrici(w):
    den = float(np.linalg.norm(w, "fro") ** 2)
    adj = w.conj().T
    return float(np.linalg.norm(adj @ w - w @ adj, "fro") / den) if den > 1e-30 else 0.0


def participation_rank(w):
    s = np.linalg.svd(w, compute_uv=False)
    s2 = s * s
    den = float(np.sum(s2 * s2))
    return float(np.sum(s2) ** 2 / den) if den > 1e-30 else 0.0


def spectral_descriptors(w, input_scale):
    rho, h, r = spectral_radius(w), henrici(w), participation_rank(w)
    z = float(input_scale * rho * h)
    A, gamma, beta = HISTORICAL_PSI
    psi = float(A * z ** gamma * math.exp(-beta / r)) if z > 0 and r > 0 else 0.0
    phi = float(math.log(z) - HISTORICAL_PHI_LAMBDA * math.log(r)) if z > 0 and r > 0 else float("nan")
    return {"rho": rho, "H": h, "r_eff_pr": r, "Z": z, "Psi": psi, "Phi": phi}


def narma10(length, seed):
    """Canonical NARMA-10; u[t] maps to target y[t+1]."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.5, size=length)
    y = np.zeros(length + 1, dtype=float)
    for t in range(length):
        memory = float(np.sum(y[max(0, t - 9):t + 1]))
        u_lag = u[t - 9] if t >= 9 else 0.0
        y[t + 1] = 0.3*y[t] + 0.05*y[t]*memory + 1.5*u[t]*u_lag + 0.1
    return u, y[1:]


def run_reservoir(w, u, win):
    dtype = np.result_type(w, float)
    x = np.zeros(w.shape[0], dtype=dtype)
    states = np.empty((len(u), w.shape[0]), dtype=dtype)
    for t, value in enumerate(u):
        x = np.tanh(w @ x + win[:, 0] * value)
        states[t] = x
    return states


def ridge_readout(states, targets, washout, ridge):
    x = np.column_stack([np.ones(len(states)-washout), states[washout:]])
    gram = x.conj().T @ x
    penalty = np.eye(gram.shape[0], dtype=gram.dtype) * ridge
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, x.conj().T @ targets[washout:])


def predict_readout(states, weights):
    return np.column_stack([np.ones(len(states)), states]) @ weights


def nmse(target, pred):
    den = float(np.var(target))
    return float(np.mean(np.abs(pred-target)**2)/den) if den > 1e-15 else float("nan")


def benettin_qr(states, w, start=0, qr_interval=1):
    """Full conditional spectrum. states[t] is x_(t+1); QR every interval steps."""
    n = w.shape[0]
    q = np.eye(n)
    sums = np.zeros(n)
    count = 0
    product_steps = 0
    for t in range(start, len(states)):
        j = (1.0 - states[t]**2)[:, None] * w
        q = j @ q
        product_steps += 1
        if product_steps == qr_interval or t == len(states)-1:
            q, r = np.linalg.qr(q)
            diag = np.abs(np.diag(r))
            with np.errstate(divide="ignore"):
                sums += np.log(diag)
            count += product_steps
            product_steps = 0
    if count == 0:
        raise ValueError("No Jacobian steps supplied")
    return np.sort(sums / count)[::-1]


def spectrum_summary(exponents, zero_tol=1e-4):
    lam = np.asarray(exponents, float)
    values = lam[lam > zero_tol]
    total = float(np.sum(values))
    participation = float(total**2/np.sum(values**2)) if len(values) and np.sum(values**2)>0 else 0.0
    j, cumulative = 0, 0.0
    for value in lam:
        if cumulative + value >= 0:
            cumulative += float(value)
            j += 1
        else:
            break
    dky = 0.0 if j == 0 else (float(j) if j == len(lam) else float(j+cumulative/abs(lam[j])))
    return {"lambda_max":float(lam[0]), "lambda_min":float(lam[-1]),
            "n_positive":int(len(values)), "fraction_positive":float(len(values)/len(lam)),
            "sum_positive":total, "positive_width":float(values[0]-values[-1]) if len(values) else 0.0,
            "positive_participation":participation, "kaplan_yorke_dimension":dky,
            "lyapunov_zero_tolerance":float(zero_tol)}


def feature(row, model):
    rho=max(float(row["rho"]),1e-15); h=float(row["H"])
    rank=max(float(row["r_eff_pr"]),1e-15); psi=float(row["Psi"]); phi=float(row["Phi"])
    if model=="rho": vals=[math.log(rho)]
    elif model=="descriptors": vals=[math.log(rho),h,math.log(rank)]
    elif model=="psi": vals=[math.log1p(max(0.0,psi))]
    elif model=="phi": vals=[phi]
    elif model=="combined": vals=[math.log(rho),h,math.log(rank),math.log1p(max(0.0,psi)),phi]
    else: raise ValueError(model)
    return np.asarray(vals,float)


def fit_predict(train,test,model):
    tr=[r for r in train if np.isfinite(float(r["nmse"])) and np.all(np.isfinite(feature(r,model)))]
    te=[r for r in test if np.isfinite(float(r["nmse"])) and np.all(np.isfinite(feature(r,model)))]
    if len(tr)<5 or not te:
        return {"status":"INSUFFICIENT_ROWS","n_train":len(tr),"n_test":len(te)}
    x=np.vstack([feature(r,model) for r in tr]); xt=np.vstack([feature(r,model) for r in te])
    y=np.log(np.maximum([float(r["nmse"]) for r in tr],1e-12))
    yt=np.log(np.maximum([float(r["nmse"]) for r in te],1e-12))
    mean=x.mean(axis=0); scale=x.std(axis=0); scale[scale<1e-12]=1.0
    x=(x-mean)/scale; xt=(xt-mean)/scale
    design=np.column_stack([np.ones(len(x)),x]); test_design=np.column_stack([np.ones(len(xt)),xt])
    penalty=np.eye(design.shape[1])*1e-3; penalty[0,0]=0.0
    coef=np.linalg.solve(design.T@design+penalty,design.T@y)
    err=test_design@coef-yt
    return {"status":"OK","n_train":len(y),"n_test":len(yt),
            "log_nmse_mae":float(np.mean(np.abs(err))),
            "log_nmse_rmse":float(np.sqrt(np.mean(err**2)))}


def evaluate_lofo(rows):
    result={}
    for model in ("rho","descriptors","psi","phi","combined"):
        result[model]=[]
        for family in sorted({r["family"] for r in rows}):
            result[model].append({"held_out_family":family,**fit_predict(
                [r for r in rows if r["family"]!=family],
                [r for r in rows if r["family"]==family],model)})
    return result


def fit_predict_target(train, test, model, target):
    tr=[r for r in train if np.isfinite(float(r[target])) and np.all(np.isfinite(feature(r,model)))]
    te=[r for r in test if np.isfinite(float(r[target])) and np.all(np.isfinite(feature(r,model)))]
    if len(tr)<5 or not te:
        return {"status":"INSUFFICIENT_ROWS","n_train":len(tr),"n_test":len(te)}
    x=np.vstack([feature(r,model) for r in tr]); xt=np.vstack([feature(r,model) for r in te])
    y=np.asarray([float(r[target]) for r in tr]); yt=np.asarray([float(r[target]) for r in te])
    mean=x.mean(axis=0); scale=x.std(axis=0); scale[scale<1e-12]=1.0
    x=(x-mean)/scale; xt=(xt-mean)/scale
    design=np.column_stack([np.ones(len(x)),x]); test_design=np.column_stack([np.ones(len(xt)),xt])
    penalty=np.eye(design.shape[1])*1e-3; penalty[0,0]=0.0
    coef=np.linalg.solve(design.T@design+penalty,design.T@y)
    pred=test_design@coef; err=pred-yt
    den=float(np.sum((yt-yt.mean())**2))
    return {"status":"OK","n_train":len(y),"n_test":len(yt),
            "mae":float(np.mean(np.abs(err))),
            "rmse":float(np.sqrt(np.mean(err**2))),
            "r2":float(1.0-np.sum(err**2)/den) if den>1e-15 else None}


def evaluate_spectrum_lofo(rows):
    targets=("fraction_positive","sum_positive","positive_width",
             "positive_participation","kaplan_yorke_dimension","lambda_max")
    result={}
    for target in targets:
        result[target]={}
        for model in ("rho","descriptors","psi","phi","combined"):
            result[target][model]=[]
            for family in sorted({r["family"] for r in rows}):
                result[target][model].append({"held_out_family":family,**fit_predict_target(
                    [r for r in rows if r["family"]!=family],
                    [r for r in rows if r["family"]==family],model,target)})
    return result


def run(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; spectra=[]
    rho_targets=args.rhos if args.rhos else [args.rho]
    for family in args.families:
        for rho_target in rho_targets:
            for seed in args.seeds:
                w=make_matrix(family,args.n,seed,rho_target)
                matrix_id=f"{family}|n={args.n}|rho={rho_target:g}|seed={seed}"
                desc=spectral_descriptors(w,args.input_scale)
                for repeat in range(args.input_repeats):
                    base=seed*100003+repeat*7919
                    rng=np.random.default_rng(base+17)
                    win=rng.normal(0.0,args.input_scale,size=(args.n,1))
                    utr,ytr=narma10(args.washout+args.train_steps,base+31)
                    ute,yte=narma10(args.washout+args.test_steps,base+47)
                    strn=run_reservoir(w,utr,win)
                    weights=ridge_readout(strn,ytr,args.washout,args.ridge)
                    stest=run_reservoir(w,ute,win)
                    pred=predict_readout(stest[args.washout:],weights)
                    error=nmse(yte[args.washout:],pred)
                    exponents=benettin_qr(stest,w,args.washout,1)
                    summary=spectrum_summary(exponents,args.zero_tol)
                    oid=f"{matrix_id}|input_repeat={repeat}"
                    spectra.append({"spectrum_id":oid,"matrix_id":matrix_id,"family":family,
                        "n":args.n,"seed":seed,"rho_target":rho_target,"input_repeat":repeat,**summary,
                        "exponents":json.dumps([float(v) if np.isfinite(v) else None for v in exponents])})
                    rows.append({"obs_id":oid,"matrix_id":matrix_id,"family":family,
                        "n":args.n,"seed":seed,"rho_target":rho_target,"input_repeat":repeat,
                        "nmse":error,**desc,**summary})
    for name,data in (("esn_narma10_observations.csv",rows),("esn_lyapunov_spectra.csv",spectra)):
        if data:
            with (out/name).open("w",newline="",encoding="utf-8") as f:
                wr=csv.DictWriter(f,fieldnames=list(data[0])); wr.writeheader(); wr.writerows(data)
    result={"status":"SYNTHETIC_EXPERIMENT_COMPLETED" if rows else "NO_ROWS",
      "claim_status":"No scientific conclusion until independent runs and grouped validation.",
      "task":"canonical NARMA-10 one-step prediction",
      "reservoir":"x[t+1]=tanh(W x[t]+Win u[t]); fixed W; ridge readout",
      "spectrum":"N conditional Lyapunov exponents; Benettin QR each driven test step",
      "matrix_count":len({r["matrix_id"] for r in rows}),"observation_count":len(rows),
      "n":args.n,"rho_targets":rho_targets,"families":args.families,"seeds":args.seeds,
      "input_repeats":args.input_repeats,
      "narma":{"washout":args.washout,"train_steps":args.train_steps,"test_steps":args.test_steps,
               "input_distribution":"Uniform[0,0.5]"},
      "readout":{"ridge":args.ridge,"bias_unregularized":True},
      "lyapunov":{"qr_interval":1,"zero_tolerance":args.zero_tol,"all_N_exponents_retained":True},
      "lofo_predictive_comparison":evaluate_lofo(rows),
      "lofo_spectrum_prediction":evaluate_spectrum_lofo(rows),
      "models":["rho","descriptors","psi","phi","combined"],
      "locked_coefficients":{"Psi":HISTORICAL_PSI,"Phi_lambda":HISTORICAL_PHI_LAMBDA},
      "limitations":["LOFO regression is exploratory, not nested CV.",
        "One dimension per run; LODO requires multiple runs/dimensions.",
        "Rho sweep is required for a non-degenerate rho-only selector; fixed-rho comparisons isolate matrix-family effects.",
        "No hyperparameter tuning; same input scale and ridge across families.",
        "Exponents are conditional on driven test inputs, not autonomous exponents.",
        "Historical Psi/Phi coefficients are locked comparators, not validated parameters."]}
    (out/"esn_narma10_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/esn_narma10")
    p.add_argument("--n",type=int,default=100); p.add_argument("--rho",type=float,default=0.9)
    p.add_argument("--rhos",nargs="+",type=float,default=None)
    p.add_argument("--families",nargs="+",default=["gaussian","orthogonal","symmetric","triangular","jordan","sparse","lowrank"])
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(10)))
    p.add_argument("--input-repeats",type=int,default=2); p.add_argument("--washout",type=int,default=200)
    p.add_argument("--train-steps",type=int,default=5000); p.add_argument("--test-steps",type=int,default=2500)
    p.add_argument("--input-scale",type=float,default=0.5); p.add_argument("--ridge",type=float,default=1e-6)
    p.add_argument("--zero-tol",type=float,default=1e-4)
    a=p.parse_args()
    if a.n<2 or a.rho<=0 or (a.rhos and any(v<=0 for v in a.rhos)) or a.washout<10 or min(a.train_steps,a.test_steps)<20 or a.input_repeats<1:
        p.error("Invalid dimension, rho, washout, sequence length or repeat count")
    run(a)


if __name__=="__main__": main()
