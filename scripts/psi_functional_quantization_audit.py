#!/usr/bin/env python3
"""Synthetic activation-aware quantization audit for PSI_Q.

Compares weight reconstruction error with relative output error ||XW-XQ(W)||/||XW||.
Synthetic controls only. This is not a Transformer or LLM validation.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
try:
    from psi_quantization_audit import KINDS, SHAPES, make_matrix, scores, quant_group
except ModuleNotFoundError:
    from scripts.psi_quantization_audit import KINDS, SHAPES, make_matrix, scores, quant_group


def activation_batches(m, seed, samples=1024, rank=16):
    rng = np.random.default_rng(seed)
    gaussian = rng.normal(size=(samples, m))
    sparse = (rng.random((samples, m)) < 0.05) * rng.normal(size=(samples, m)) * np.sqrt(20.0)
    r = min(rank, m)
    basis = rng.normal(size=(m, r))
    latent = rng.normal(size=(samples, r))
    correlated = latent @ basis.T / np.sqrt(r) + 0.05 * rng.normal(size=(samples, m))
    return {"gaussian": gaussian, "sparse": sparse, "correlated": correlated}


def relative_output_error(x, w, qw):
    denom = np.linalg.norm(x @ w)
    return float(np.linalg.norm(x @ (w-qw)) / max(float(denom), 1e-300))


def run(samples=1024):
    rows = []
    for si, (m,n) in enumerate(SHAPES):
        for kind_index, (kind, kid) in enumerate(KINDS.items()):
            for rep in range(3):
                seed = 10000*si + 100*kid + rep
                w = make_matrix(kind,m,n,seed)
                qw = quant_group(w,4)
                sc = scores(w)
                acts = activation_batches(m,900000+si*21+kind_index*3+rep,samples=samples)
                row = {"shape":f"{m}x{n}","kind":kind,"seed":seed,
                       "psi_q":sc["psi_q"],"z":sc["z"],"r_eff":sc["r_eff"],
                       "E4":float(np.linalg.norm(w-qw)/max(np.linalg.norm(w),1e-300))}
                for name,x in acts.items():
                    row["E_X_"+name] = relative_output_error(x,w,qw)
                rows.append(row)
    return rows


def rankdata(x):
    x=np.asarray(x,float); order=np.argsort(x,kind="mergesort")
    out=np.empty(len(x),float); i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        out[order[i:j]]=0.5*((i+1)+j); i=j
    return out


def spearman(x,y):
    a,b=rankdata(x),rankdata(y)
    if np.std(a)==0 or np.std(b)==0: return float("nan")
    return float(np.corrcoef(a,b)[0,1])


def summarize(rows):
    keys=("E4","E_X_gaussian","E_X_sparse","E_X_correlated")
    predictors=("psi_q","z","r_eff","E4")
    return {"matrix_count":len(rows),
            "spearman_by_target":{target:{pred:spearman([r[pred] for r in rows],[r[target] for r in rows]) for pred in predictors} for target in keys},
            "pearson_E4_vs_activation_error":{name:float(np.corrcoef([r["E4"] for r in rows],[r["E_X_"+name] for r in rows])[0,1]) for name in ("gaussian","sparse","correlated")},
            "interpretation":"synthetic linear-layer control only; activation errors are not Transformer logits or perplexity"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/psi_functional_audit")
    p.add_argument("--samples",type=int,default=1024)
    a=p.parse_args()
    rows=run(a.samples); summary=summarize(rows)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with (out/"matrices.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__": main()
