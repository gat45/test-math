#!/usr/bin/env python3
"""Deterministic synthetic PSI_Q / weight-quantization audit.

Measures weight reconstruction error only. It does not measure activation,
logit, perplexity, or downstream task degradation. The default INT4 code range
preserves the submitted asymmetric convention [-qmax-1, qmax].
Dependencies: Python >=3.10, NumPy.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np

KINDS = {"gauss": 1, "heavy": 2, "lowrank": 3, "orth": 4,
         "spike": 5, "rot_heavy": 6, "diagheavy": 7}
SHAPES = [(192, 192), (192, 768), (768, 192), (256, 256)]
EPS = 1e-8


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def corr(x, y, rank=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if rank:
        x, y = rankdata(x), rankdata(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def quant_group(w, bits, group_size=128, symmetric_codes=False):
    w = np.asarray(w, np.float64)
    shape = w.shape
    r = w.reshape(-1, shape[-1])
    rows, cols = r.shape
    pad = (-cols) % group_size
    if pad:
        r = np.concatenate([r, np.zeros((rows, pad))], axis=1)
    groups = r.reshape(rows, -1, group_size)
    qmax = 2 ** (bits - 1) - 1
    scale = np.maximum(np.abs(groups).max(axis=2, keepdims=True), 1e-12) / qmax
    lower = -qmax if symmetric_codes else -qmax - 1
    q = np.clip(np.round(groups / scale), lower, qmax) * scale
    q = q.reshape(rows, -1)
    if pad:
        q = q[:, :-pad]
    return q.reshape(shape)


def weight_error(w, bits, symmetric_codes=False):
    q = quant_group(w, bits, symmetric_codes=symmetric_codes)
    return float(np.linalg.norm(w-q) / max(np.linalg.norm(w), 1e-300))


def scores(w):
    s = np.linalg.svd(np.asarray(w, np.float64), compute_uv=False)
    s2 = s*s
    den = float(s2@s2)
    reff = float(s2.sum()**2/den) if den > 0 else 0.0
    z = float(s[0]/max(float(np.median(s)), EPS))
    sf = s[s > EPS]
    zf = float(sf[0]/max(float(np.median(sf)), EPS)) if sf.size else 0.0
    factor = math.exp(-1.0/max(reff, EPS))
    return {"psi_q": z*factor, "z": z, "z_filt": zf,
            "r_eff": reff, "psi_q_filt": zf*factor}


def crest(w, bits=4, group_size=128):
    w = np.asarray(w, np.float64)
    r = w.reshape(-1, w.shape[-1])
    pad = (-r.shape[1]) % group_size
    if pad:
        r = np.concatenate([r, np.zeros((r.shape[0], pad))], axis=1)
    g = r.reshape(r.shape[0], -1, group_size)
    qmax = 2**(bits-1)-1
    energy = (g*g).sum(axis=2)
    max_energy = np.abs(g).max(axis=2)**2*group_size
    return float(np.sqrt(max_energy.sum()/max(float(energy.sum()),1e-300))/(qmax*math.sqrt(12)))


def make_matrix(kind, m, n, seed):
    r = np.random.default_rng(seed)
    k = min(m,n)
    if kind == "gauss": return r.normal(size=(m,n))/np.sqrt(n)
    if kind == "heavy": return r.standard_t(2.2,size=(m,n))/np.sqrt(n)
    if kind == "lowrank": return (r.normal(size=(m,4))@r.normal(size=(4,n)))/np.sqrt(n)+0.05*r.normal(size=(m,n))/np.sqrt(n)
    if kind == "orth":
        if m >= n: return np.linalg.qr(r.normal(size=(m,n)),mode="reduced")[0]
        return np.linalg.qr(r.normal(size=(n,m)),mode="reduced")[0].T
    if kind == "spike":
        w=r.normal(size=(m,n))/np.sqrt(n); u=r.normal(size=m); v=r.normal(size=n)
        return w+3*np.outer(u/np.linalg.norm(u),v/np.linalg.norm(v))
    a=np.zeros((m,n))
    a[np.arange(k),np.arange(k)]=1/np.arange(1,k+1)**0.8
    if kind == "diagheavy": return a
    if kind == "rot_heavy":
        q1=np.linalg.qr(r.normal(size=(m,m)))[0]
        q2=np.linalg.qr(r.normal(size=(n,n)))[0]
        return q1@a@q2.T
    raise ValueError(kind)


def run(symmetric_codes=False):
    rows=[]
    for si,(m,n) in enumerate(SHAPES):
        for kind,kid in KINDS.items():
            for rep in range(3):
                seed=10000*si+100*kid+rep
                w=make_matrix(kind,m,n,seed)
                row=scores(w)
                row.update(E4=weight_error(w,4,symmetric_codes=symmetric_codes),
                           E8=weight_error(w,8,symmetric_codes=symmetric_codes),
                           crest4=crest(w),shape=f"{m}x{n}",kind=kind,seed=seed)
                rows.append(row)
    return rows


def summarize(rows, symmetric_codes):
    def c(k): return np.array([r[k] for r in rows],float)
    ratio=c("E8")/np.maximum(c("E4"),1e-300)
    out={"matrix_count":len(rows),"int4_mode":"symmetric" if symmetric_codes else "legacy_asymmetric",
         "spearman_vs_E4":{k:corr(c(k),c("E4"),True) for k in ("psi_q","z","r_eff","crest4")},
         "spearman_psi_q_z":corr(c("psi_q"),c("z"),True),
         "spearman_E4_E8":corr(c("E4"),c("E8"),True),
         "E8_over_E4":{"median":float(np.median(ratio)),"min":float(ratio.min()),"max":float(ratio.max())},
         "exp_minus_inverse_reff":{"min":float(np.exp(-1/c("r_eff")).min()),
             "median":float(np.median(np.exp(-1/c("r_eff")))),"max":float(np.exp(-1/c("r_eff")).max())},
         "r_eff":{"min":float(c("r_eff").min()),"max":float(c("r_eff").max())},
         "crest_pearson_E4":corr(c("crest4"),c("E4")),
         "E4_over_crest":{"median":float(np.median(c("E4")/np.maximum(c("crest4"),1e-300))),
             "p05":float(np.percentile(c("E4")/np.maximum(c("crest4"),1e-300),5)),
             "p95":float(np.percentile(c("E4")/np.maximum(c("crest4"),1e-300),95))},
         "family_spearman_psi_q_z":{}}
    for kind in KINDS:
        sub=[r for r in rows if r["kind"]==kind]
        out["family_spearman_psi_q_z"][kind]=corr([r["psi_q"] for r in sub],[r["z"] for r in sub],True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/psi_quantization_audit")
    p.add_argument("--symmetric-codes",action="store_true")
    a=p.parse_args()
    rows=run(a.symmetric_codes)
    summary=summarize(rows,a.symmetric_codes)
    summary["purpose"]="synthetic weight error audit; not functional LLM validation"
    summary["seed_policy"]="fixed integer family IDs; reproducible across processes"
    summary["orth_control"]="orthonormal columns for m>=n; rows for m<n"
    summary["limitations"]=[
        "84 synthetic matrices; 12 per family; no external validation",
        "weight error is not activation, logit, perplexity or task degradation",
        "correlations are descriptive; no grouped confidence intervals",
        "conditional/OOS ablation is required to establish incremental value of r_eff",
        "submitted code used hash(kind), so repaired deterministic run need not reproduce its exact numbers",
        "INT4 asymmetric and symmetric code ranges are separate experiments"]
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with (out/"matrices.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__": main()
