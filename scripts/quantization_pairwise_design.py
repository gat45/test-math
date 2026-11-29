#!/usr/bin/env python3
"""Generate and analyse 2x2 factorial quantization interaction experiments."""
from __future__ import annotations
import argparse,csv,itertools,json
from pathlib import Path
import numpy as np

def generate_design(units,baseline_bits=4,altered_bits=2,seeds=(0,1,2),seed=123):
    units=list(units); seeds=tuple(seeds)
    if len(units)<2: raise ValueError("at least two units are required")
    if any(not str(u).strip() for u in units): raise ValueError("unit identifiers must be non-empty")
    if len(set(units))!=len(units): raise ValueError("unit identifiers must be unique")
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError("seeds must be non-empty and unique")
    if baseline_bits<1 or altered_bits<1 or baseline_bits==altered_bits: raise ValueError("bit widths must be positive and different")
    rng=np.random.default_rng(seed); rows=[]
    for a,b in itertools.combinations(units,2):
        for rep,s in enumerate(seeds):
            cells=[(0,0),(1,0),(0,1),(1,1)]
            for run_idx,cell_idx in enumerate(rng.permutation(4)):
                la,lb=cells[int(cell_idx)]
                rows.append({"pair_id":f"{a}__X__{b}","factor_a":a,"factor_b":b,
                  "a_level":la,"b_level":lb,"a_bits":altered_bits if la else baseline_bits,
                  "b_bits":altered_bits if lb else baseline_bits,"replicate":rep,
                  "seed":int(s),"run_order":run_idx,"metric":""})
    return rows

def analyse_design(rows,metric="metric",bootstrap=2000,seed=123):
    if bootstrap<1: raise ValueError("bootstrap must be >= 1")
    required={"pair_id","factor_a","factor_b","a_level","b_level","replicate",metric}
    if not rows: raise ValueError("empty design")
    missing=required-set(rows[0])
    if missing: raise ValueError(f"missing columns: {sorted(missing)}")
    buckets={}
    for row in rows:
        try: y=float(row[metric])
        except (ValueError,TypeError): raise ValueError(f"metric {metric!r} must be numeric")
        if not np.isfinite(y): raise ValueError("metric must be finite")
        key=(row["pair_id"],str(row["replicate"])); cell=(int(row["a_level"]),int(row["b_level"]))
        if cell not in {(0,0),(1,0),(0,1),(1,1)}: raise ValueError("factor levels must be 0 or 1")
        buckets.setdefault(key,{})
        if cell in buckets[key]: raise ValueError(f"duplicate cell {cell} for {key}")
        buckets[key][cell]=y
    by_pair={}
    for (pair,rep),cells in buckets.items():
        if set(cells)!={(0,0),(1,0),(0,1),(1,1)}: raise ValueError(f"incomplete 2x2 block for {pair}, replicate {rep}")
        by_pair.setdefault(pair,[]).append(cells[(1,1)]-cells[(1,0)]-cells[(0,1)]+cells[(0,0)])
    rng=np.random.default_rng(seed); results=[]
    for pair,values in by_pair.items():
        v=np.asarray(values,float)
        boots=[float(np.mean(v[rng.integers(0,len(v),len(v))])) for _ in range(bootstrap)] if len(v)>1 else []
        lo,med,hi=np.quantile(boots,[.025,.5,.975]) if boots else (None,float(v[0]),None)
        results.append({"pair_id":pair,"replicates":len(v),"interaction_mean":float(np.mean(v)),
          "interaction_median":float(np.median(v)),"bootstrap_ci95":None if lo is None else [float(lo),float(hi)],"replicate_values":v.tolist()})
    return {"metric":metric,"pair_count":len(results),"results":results,
      "definition":"Y(1,1)-Y(1,0)-Y(0,1)+Y(0,0)",
      "warning":"interpretation depends on metric direction and all non-pair settings being held fixed"}

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="command",required=True)
    g=sub.add_parser("design"); g.add_argument("--units",required=True); g.add_argument("--baseline-bits",type=int,default=4)
    g.add_argument("--altered-bits",type=int,default=2); g.add_argument("--seeds",default="0,1,2")
    g.add_argument("--seed",type=int,default=123); g.add_argument("--out",default="results/quant_pair_design.csv")
    a=sub.add_parser("analyse"); a.add_argument("--input",required=True); a.add_argument("--metric",default="metric")
    a.add_argument("--bootstrap",type=int,default=2000); a.add_argument("--seed",type=int,default=123)
    a.add_argument("--out",default="results/quant_pair_analysis.json"); args=ap.parse_args()
    if args.command=="design":
        rows=generate_design([s.strip() for s in args.units.split(",") if s.strip()],args.baseline_bits,args.altered_bits,
          [int(s) for s in args.seeds.split(",")],args.seed)
        out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"wrote {len(rows)} plans to {out}")
    else:
        with open(args.input,newline="",encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
        result=analyse_design(rows,args.metric,args.bootstrap,args.seed)
        out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result,indent=2))
if __name__=="__main__": main()
