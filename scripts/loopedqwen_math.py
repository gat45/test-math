"""Pure NumPy mathematical contracts for LoopedQwen Q09-Q14.

Reference helpers for synthetic tests only. This is not a port of the external
vLLM/MLX plugin and does not claim model-level validation.
"""
from __future__ import annotations
import itertools
import numpy as np


def gauge_column_scales(weights, *, group_size=64, alpha=0.5, max_scale=4.0, eps=1e-6):
    arrays = [np.asarray(w, dtype=np.float64) for w in weights]
    if not arrays or any(w.ndim != 2 for w in arrays):
        raise ValueError("weights must be a non-empty sequence of 2-D matrices")
    width = arrays[0].shape[1]
    if width == 0 or any(w.shape[1] != width for w in arrays):
        raise ValueError("all matrices must share a non-zero input width")
    if any(not np.all(np.isfinite(w)) for w in arrays):
        raise ValueError("weights must be finite")
    if group_size < 1 or alpha < 0 or max_scale < 1 or eps <= 0:
        raise ValueError("invalid gauge parameters")
    row_count = sum(w.shape[0] for w in arrays)
    energy = sum(np.sum(w * w, axis=0) for w in arrays)
    sigma = np.sqrt(energy / row_count + eps)
    scales = np.ones(width, dtype=np.float64)
    for start in range(0, width, group_size):
        stop = min(start + group_size, width)
        sg = np.maximum(sigma[start:stop], eps)
        mu = np.exp(np.mean(np.log(sg)))
        scales[start:stop] = np.clip((mu / sg) ** alpha, 1/max_scale, max_scale)
    return scales


def apply_gauge(norm_weight, weights, scales):
    norm, s = np.asarray(norm_weight), np.asarray(scales)
    mats = [np.asarray(w) for w in weights]
    if norm.ndim != 1 or s.shape != norm.shape:
        raise ValueError("norm_weight and scales must be aligned vectors")
    if any(w.ndim != 2 or w.shape[1] != len(s) for w in mats):
        raise ValueError("weight matrices must have scales.size columns")
    if not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("scales must be finite and positive")
    return norm / s, [w * s[None, :] for w in mats]


def _softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim < 2 or not np.all(np.isfinite(x)):
        raise ValueError("logits must be finite with a vocabulary axis")
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def retention_metrics(reference_logits, candidate_logits, *, top_k=5):
    ref, cand = np.asarray(reference_logits, dtype=np.float64), np.asarray(candidate_logits, dtype=np.float64)
    if ref.shape != cand.shape or ref.ndim < 2 or ref.size == 0:
        raise ValueError("logits must have equal non-empty [..., vocab] shapes")
    vocab = ref.shape[-1]
    if not 1 <= top_k <= vocab:
        raise ValueError("top_k must be in [1, vocab_size]")
    p, q = _softmax(ref), _softmax(cand)
    tiny = np.finfo(np.float64).tiny
    kl = np.sum(p * (np.log(np.maximum(p, tiny))-np.log(np.maximum(q, tiny))), axis=-1)
    top1 = float(np.mean(np.argmax(ref, axis=-1) == np.argmax(cand, axis=-1)))
    ri = np.argpartition(ref, -top_k, axis=-1)[..., -top_k:]
    ci = np.argpartition(cand, -top_k, axis=-1)[..., -top_k:]
    overlap = np.empty(ri.shape[:-1], dtype=np.float64)
    for idx in np.ndindex(overlap.shape):
        overlap[idx] = len(set(ri[idx].tolist()) & set(ci[idx].tolist())) / top_k
    return {"kl_tokenwise": kl, "top1_agreement": top1,
            "topk_overlap": float(np.mean(overlap)),
            "kl_p50": float(np.quantile(kl, .50)),
            "kl_p95": float(np.quantile(kl, .95)),
            "kl_p99": float(np.quantile(kl, .99)),
            "kl_max": float(np.max(kl))}


def solve_precision_budget(candidates, budget_bytes):
    """Exact multiple-choice knapsack oracle for small synthetic instances."""
    if budget_bytes < 0 or not candidates:
        raise ValueError("budget must be non-negative and candidates non-empty")
    option_lists = []
    for item in candidates:
        opts = item.get("options", [])
        if not opts:
            raise ValueError("every tensor needs at least one option")
        for bits, size, loss in opts:
            if bits <= 0 or size < 0 or not np.isfinite(loss) or loss < 0:
                raise ValueError("invalid precision option")
        option_lists.append(opts)
    best = None
    for combo in itertools.product(*option_lists):
        size = sum(int(o[1]) for o in combo)
        if size > budget_bytes:
            continue
        loss = float(sum(float(o[2]) for o in combo))
        key = (loss, size)
        if best is None or key < best[0]:
            best = (key, combo)
    if best is None:
        raise ValueError("no feasible allocation under budget")
    return {"total_loss": best[0][0], "total_bytes": best[0][1],
            "choices": [{"name": item["name"], "bits": int(o[0]),
                         "bytes": int(o[1]), "loss": float(o[2])}
                        for item, o in zip(candidates, best[1])]}


def validate_orthogonal_rotation(rotation, *, atol=1e-12):
    r = np.asarray(rotation, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != r.shape[1] or not np.all(np.isfinite(r)):
        raise ValueError("rotation must be a finite square matrix")
    eye = np.eye(r.shape[0])
    return bool(np.allclose(r.T @ r, eye, atol=atol, rtol=0) and
                np.allclose(r @ r.T, eye, atol=atol, rtol=0))


def rotate_blocks(values, rotation):
    x, r = np.asarray(values, dtype=np.float64), np.asarray(rotation, dtype=np.float64)
    if not validate_orthogonal_rotation(r):
        raise ValueError("rotation must be orthogonal")
    width = r.shape[0]
    if x.shape[-1] % width:
        raise ValueError("last dimension must be a multiple of block width")
    blocks = x.reshape(*x.shape[:-1], -1, width)
    return (blocks @ r.T).reshape(x.shape)


def finite_difference_jacobian(function, point, *, step=1e-6):
    x = np.asarray(point, dtype=np.float64)
    y = np.asarray(function(x), dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or step <= 0:
        raise ValueError("point/output must be vectors and step positive")
    jac = np.empty((y.size, x.size), dtype=np.float64)
    for j in range(x.size):
        d = np.zeros_like(x)
        d[j] = step
        jac[:, j] = (function(x+d)-function(x-d))/(2*step)
    return jac


def propagate_linearized_error(jacobians, initial_error, local_errors):
    e = np.asarray(initial_error, dtype=np.float64)
    history = [e.copy()]
    if len(jacobians) != len(local_errors):
        raise ValueError("one local error is required per Jacobian")
    for jac, delta in zip(jacobians, local_errors):
        j, d = np.asarray(jac, dtype=np.float64), np.asarray(delta, dtype=np.float64)
        if j.ndim != 2 or j.shape[1] != e.size or j.shape[0] != d.size:
            raise ValueError("incompatible Jacobian/error dimensions")
        e = j @ e + d
        history.append(e.copy())
    return np.asarray(history)


def loopcd_state(final_state, reference_state, omega, *, normalize=False, eps=1e-12):
    h, ref = np.asarray(final_state, dtype=np.float64), np.asarray(reference_state, dtype=np.float64)
    if h.shape != ref.shape or not np.all(np.isfinite(h)) or not np.all(np.isfinite(ref)):
        raise ValueError("states must be finite and shape-aligned")
    out = h + float(omega)*(h-ref)
    if normalize:
        rms = float(np.sqrt(np.mean(out*out)))
        if rms > eps:
            out = out/rms
    return out
