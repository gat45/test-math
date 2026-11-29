#!/usr/bin/env python3
"""Extended synthetic audit: M0-M4, LOFO/LODO, and matrix-cluster bootstrap.

This is a falsification/diagnostic harness. It does not validate any claimed
empirical BBP fit or Phi threshold without the original observations.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
from rnn_hypothesis_tests import (
    make_matrix, spectral_radius, nonnormality_h, participation_rank,
    entropy_rank, transient_gain, resolvent_peak
)

FEATURES = {
    # Minimal linear-scale baseline: gain-weighted spectral and operator norms.
    "M0": ["g_rho", "g_sigma_max"],
    "M1": ["g", "H", "alpha_w", "rho", "r_eff"],
    "M2": ["g", "Z", "r_eff"],
    "M3": ["g", "Z", "H", "alpha_w", "rho", "r_eff"],
    "M4": ["g", "Z", "alpha_rho", "r_eff"],
}

def lyapunov_benettin(w, gain, seed, steps=1200, burn=300, x_scale=0.05):
    """Top tangent Lyapunov exponent for x[t+1]=tanh(g W x[t])."""
    rng = np.random.default_rng(seed)
    n = w.shape[0]
    x = rng.normal(0.0, x_scale, size=n)
    v = rng.normal(size=n)
    v /= max(np.linalg.norm(v), 1e-300)
    total = 0.0
    count = 0
    for t in range(steps):
        x_next = np.tanh(gain * (w @ x))
        # J_t = diag(1 - x_next**2) @ (gain W)
        jv = (1.0 - x_next * x_next) * (gain * (w @ v))
        norm = float(np.linalg.norm(jv))
        if not np.isfinite(norm) or norm <= 1e-300:
            return float("-inf")
        v = jv / norm
        x = x_next
        if t >= burn:
            total += math.log(norm)
            count += 1
    return total / count if count else float("nan")

def ridge_fit(x, y, alpha=1e-3):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-12] = 1.0
    xs = (x - mu) / sd
    xa = np.column_stack((np.ones(len(xs)), xs))
    penalty = np.eye(xa.shape[1]) * alpha
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(xa.T @ xa + penalty, xa.T @ y)
    return mu, sd, beta

def ridge_predict(model, x):
    mu, sd, beta = model
    return np.column_stack((np.ones(len(x)), (x - mu) / sd)) @ beta

def metrics(y, pred):
    err = y - pred
    denom = float(np.sum((y - y.mean()) ** 2))
    return {"mse": float(np.mean(err ** 2)),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.sum(err ** 2) / denom) if denom > 1e-15 else None}

def balanced_accuracy(y, pred):
    recalls = [float(np.mean(pred[y == c] == c)) for c in (0, 1) if np.any(y == c)]
    return float(np.mean(recalls)) if recalls else float("nan")

def select_threshold(phi, labels):
    mask = np.isfinite(phi)
    phi, labels = np.asarray(phi)[mask], np.asarray(labels)[mask]
    if len(phi) < 4 or len(np.unique(labels)) < 2:
        return float("nan")
    u = np.unique(phi)
    eps = max(1e-9, float(np.ptp(u)) * 1e-9)
    candidates = np.r_[u[0] - eps, (u[:-1] + u[1:]) / 2, u[-1] + eps]
    scores = [balanced_accuracy(labels, (phi > t).astype(int)) for t in candidates]
    return float(candidates[int(np.nanargmax(scores))])

def build_dataset(a):
    rows = []
    # Matrix generation and SVD/eigenvalue calculations occur once per W.
    for family in a.families:
      strengths = a.strengths if family == "jordan" else [0.0]
      for n in a.n:
       for seed in a.seeds:
        for strength in strengths:
         for rho_target in a.rhos:
          w = make_matrix(family, n, rho_target, seed, strength)
          rho = spectral_radius(w)
          sigma = float(np.linalg.norm(w, 2))
          h = nonnormality_h(w)
          r_eff = participation_rank(w)
          r_entropy = entropy_rank(w)
          gmax, gmax_k = transient_gain(w, min(a.horizon, max(5, n)))
          resolvent = resolvent_peak(w, points=a.resolvent_points)
          # matrix_id identifies W only; alpha and gain are repeated measures.
          matrix_id = f"{family}|N{n}|seed{seed}|strength{strength:g}|rho_target{rho_target:g}"
          for alpha_w in a.alphas:
           z = alpha_w * rho * h if np.isfinite(h) else float("nan")
           phi = (math.log(z) - a.lambda_phi * math.log(r_eff)
                  if z > 0 and r_eff > 0 else float("nan"))
           for g in a.gains:
            for rep in range(a.lyapunov_repeats):
             lyap = lyapunov_benettin(
                 w, g, seed + a.lyapunov_seed_offset + rep * 1000003,
                 steps=a.steps, burn=a.burn)
             if not np.isfinite(lyap):
                 continue
             rows.append({
              "obs_id": f"{matrix_id}|alpha{alpha_w:g}|g{g:g}|rep{rep}",
              "matrix_id": matrix_id, "family": family, "n": n,
              "seed": seed, "strength": strength, "rho_target": rho_target,
              "rho": rho, "sigma_max": sigma, "H": h, "alpha_w": alpha_w,
              "r_eff": r_eff, "r_entropy": r_entropy, "Z": z,
              "alpha_rho": alpha_w * rho, "Phi": phi, "g": g,
              "g_rho": g * rho, "g_sigma_max": g * sigma,
              "Gmax": gmax, "Gmax_argmax_k": gmax_k,
              "resolvent_peak_grid": resolvent, "lyapunov": lyap,
              "chaos_label": int(lyap > a.lyapunov_cutoff),
              "lyapunov_rep": rep
             })
    return rows

def split_groups(rows, axis, held):
    if axis == "family":
        is_test = lambda r: r["family"] == held
    else:
        is_test = lambda r: r["n"] == held
    return [r for r in rows if not is_test(r)], [r for r in rows if is_test(r)]

def run_cv(rows, groups, axis, ridge):
    predictions, fold_metrics, thresholds = [], [], []
    for held in groups:
      train, test = split_groups(rows, axis, held)
      if len(train) < 10 or len(test) < 3:
          continue
      # Keep a shared test set across models for paired comparisons.
      for name, features in FEATURES.items():
       xtr = np.asarray([[r[k] for k in features] for r in train], float)
       xte = np.asarray([[r[k] for k in features] for r in test], float)
       ytr = np.asarray([r["lyapunov"] for r in train], float)
       yte = np.asarray([r["lyapunov"] for r in test], float)
       tr_mask = np.all(np.isfinite(xtr), axis=1) & np.isfinite(ytr)
       te_mask = np.all(np.isfinite(xte), axis=1) & np.isfinite(yte)
       if tr_mask.sum() < 10 or te_mask.sum() < 3:
           continue
       model = ridge_fit(xtr[tr_mask], ytr[tr_mask], ridge)
       pred = ridge_predict(model, xte[te_mask])
       selected = [r for r, keep in zip(test, te_mask) if keep]
       fold_metrics.append({"axis": axis, "held_out": held, "model": name,
                            "train_rows": int(tr_mask.sum()), "test_rows": int(te_mask.sum()),
                            **metrics(yte[te_mask], pred)})
       for r, p in zip(selected, pred):
           predictions.append({"axis": axis, "held_out": held, "model": name,
                                "obs_id": r["obs_id"], "matrix_id": r["matrix_id"],
                                "family": r["family"], "n": r["n"], "g": r["g"],
                                "y_true": r["lyapunov"], "y_pred": float(p)})
      # Phi threshold is fitted on training only. Normal matrices have Phi undefined
      # when H=0 and are explicitly excluded from this particular test.
      tr_phi = [r for r in train if np.isfinite(r["Phi"])]
      te_phi = [r for r in test if np.isfinite(r["Phi"])]
      threshold = select_threshold([r["Phi"] for r in tr_phi],
                                   [r["chaos_label"] for r in tr_phi])
      if len(te_phi) >= 3:
          y = np.asarray([r["chaos_label"] for r in te_phi], int)
          phi = np.asarray([r["Phi"] for r in te_phi], float)
          tuned = balanced_accuracy(y, (phi > threshold).astype(int)) if np.isfinite(threshold) else float("nan")
          fixed = balanced_accuracy(y, (phi > 0.773).astype(int))
          thresholds.append({"axis": axis, "held_out": held, "threshold_train_only": threshold,
                             "train_phi_rows": len(tr_phi), "test_phi_rows": len(te_phi),
                             "test_balanced_accuracy_tuned": tuned,
                             "test_balanced_accuracy_fixed_0_773": fixed})
    return fold_metrics, predictions, thresholds

def grouped_bootstrap(predictions, reps, seed):
    """Paired bootstrap over the same matrix_id clusters for every model."""
    output = []
    rng = np.random.default_rng(seed)
    for axis in sorted({p["axis"] for p in predictions}):
        axis_rows = [p for p in predictions if p["axis"] == axis]
        models = sorted({p["model"] for p in axis_rows})
        # Use the intersection of observation IDs. This makes model deltas paired.
        maps = {m: {p["obs_id"]: p for p in axis_rows if p["model"] == m}
                for m in models}
        common = set.intersection(*(set(maps[m]) for m in models)) if models else set()
        if len(common) < 3:
            continue
        clusters = {}
        for obs_id in common:
            row = maps["M0"][obs_id]
            clusters.setdefault(row["matrix_id"], []).append(obs_id)
        ids = sorted(clusters)
        if len(ids) < 2:
            continue
        samples = {m: [] for m in models}
        deltas = {m: [] for m in models if m != "M0"}
        for _ in range(reps):
            chosen = rng.choice(ids, size=len(ids), replace=True)
            selected = [obs_id for cid in chosen for obs_id in clusters[cid]]
            mse = {}
            for model in models:
                mse[model] = float(np.mean([
                    (maps[model][oid]["y_true"] - maps[model][oid]["y_pred"]) ** 2
                    for oid in selected
                ]))
                samples[model].append(mse[model])
            for model in deltas:
                deltas[model].append(mse[model] - mse["M0"])
        for model in models:
            values = np.asarray(samples[model])
            delta_values = np.asarray(deltas[model]) if model != "M0" else None
            output.append({
                "axis": axis, "model": model, "common_observations": len(common),
                "bootstrap_clusters": len(ids),
                "bootstrap_mse": float(values.mean()),
                "ci95_low": float(np.quantile(values, .025)),
                "ci95_high": float(np.quantile(values, .975)),
                "delta_mse_vs_M0": float(delta_values.mean()) if delta_values is not None else 0.0,
                "delta_ci95_low": float(np.quantile(delta_values, .025)) if delta_values is not None else 0.0,
                "delta_ci95_high": float(np.quantile(delta_values, .975)) if delta_values is not None else 0.0
            })
    return output

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/extended_audit")
    p.add_argument("--n", nargs="+", type=int, default=[24, 40])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    p.add_argument("--families", nargs="+", default=["normal", "jordan", "gaussian", "sparse", "lowrank_plus_noise"])
    p.add_argument("--rhos", nargs="+", type=float, default=[0.55, 0.85, 1.15])
    p.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0, 1.5])
    p.add_argument("--gains", nargs="+", type=float, default=[0.6, 0.8, 1.0, 1.2, 1.4])
    p.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.15, 0.35, 0.7])
    p.add_argument("--lambda-phi", type=float, default=-0.07)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--burn", type=int, default=300)
    p.add_argument("--lyapunov-repeats", type=int, default=2)
    p.add_argument("--lyapunov-cutoff", type=float, default=1e-3)
    p.add_argument("--lyapunov-seed-offset", type=int, default=900001)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--resolvent-points", type=int, default=32)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--bootstrap-reps", type=int, default=500)
    p.add_argument("--bootstrap-seed", type=int, default=20261129)
    a = p.parse_args()
    if any(n < 2 for n in a.n) or a.steps <= a.burn or a.lyapunov_repeats < 1:
        raise SystemExit("Require n>=2, steps>burn, and lyapunov-repeats>=1")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = build_dataset(a)
    if not rows:
        raise SystemExit("No finite Lyapunov observations generated.")
    family_scores, family_preds, family_phi = run_cv(rows, a.families, "family", a.ridge)
    dims = sorted(set(a.n))
    dim_scores, dim_preds, dim_phi = run_cv(rows, dims, "dimension", a.ridge)
    predictions = family_preds + dim_preds
    bootstrap = grouped_bootstrap(predictions, a.bootstrap_reps, a.bootstrap_seed)
    def write(name, data, fallback):
        fields = list(data[0]) if data else fallback
        with (out/name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(data)
    write("dataset.csv", rows, list(rows[0]))
    write("fold_metrics.csv", family_scores + dim_scores, ["axis","held_out","model","mse","mae","r2"])
    write("predictions.csv", predictions, ["axis","held_out","model","obs_id","matrix_id","y_true","y_pred"])
    write("phi_thresholds.csv", family_phi + dim_phi, ["axis","held_out","threshold_train_only"])
    write("grouped_bootstrap.csv", bootstrap, ["axis","model","bootstrap_mse","ci95_low","ci95_high","delta_mse_vs_M0"])
    summary = {
      "purpose": "synthetic falsification audit; not validation of user-reported empirical claims",
      "target": "finite-time top tangent Lyapunov exponent of x[t+1]=tanh(g W x[t])",
      "lyapunov": {"method":"Benettin tangent Jacobian", "jacobian":"diag(1-x_next**2) @ (g W)",
                   "steps":a.steps,"burn":a.burn,"repeats":a.lyapunov_repeats,
                   "chaos_cutoff":a.lyapunov_cutoff},
      "models": FEATURES,
      "validation": {"LOFO":"leave one matrix-generator family out",
                     "LODO":"leave one matrix dimension out",
                     "preprocessing":"mean/std and ridge fit use training fold only",
                     "phi_threshold":"optimized on training fold only; fixed 0.773 reported separately"},
      "matrix_cluster_bootstrap": {"reps":a.bootstrap_reps,"group_key":"matrix_id",
                                   "paired_delta_reference":"M0"},
      "dataset_rows":len(rows),"unique_matrices":len(set(r["matrix_id"] for r in rows)),
      "families":a.families,"dimensions":a.n,"seeds":a.seeds,
      "rhos":a.rhos,"alphas":a.alphas,"gains":a.gains,
      "fold_metric_rows":len(family_scores)+len(dim_scores),
      "phi_fold_rows":len(family_phi)+len(dim_phi),
      "limitations":[
       "synthetic matrices only; original user data and split manifest are absent",
       "finite-time exponents and basin selection remain trajectory-dependent",
       "M0 is a transparent baseline, not a universal optimal null model",
       "LODO with only two dimensions is a coarse transfer check",
       "bootstrap intervals quantify sampled matrix-cluster variability, not generator universality",
       "Phi is undefined for H=0 (normal matrices), so Phi evaluation excludes them",
       "Phi cutoff 0.773 is a locked comparator, not validated by this synthetic test",
       "BBP_obs is not computed because its statistic, null distribution and spike definition are unspecified",
       "predictive association does not establish causal mechanism"
      ]
    }
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"rows={len(rows)} unique_matrices={summary['unique_matrices']}")
    print(f"LOFO folds={len(family_scores)} LODO folds={len(dim_scores)}")
    print(f"bootstrap rows={len(bootstrap)}")
    print(f"outputs={out}")

if __name__ == "__main__":
    main()
