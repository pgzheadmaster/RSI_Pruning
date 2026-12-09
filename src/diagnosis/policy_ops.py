"""Low-barrier, shape-safe mathematical primitives for pruning policies."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch


def scale_cols(matrix: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Scale each column j of 2D matrix [out, in] by vec[j]."""
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
        raise ValueError("scale_cols expects a 2D weight/score matrix [out_features, in_features].")
    if not isinstance(vec, torch.Tensor) or vec.ndim != 1:
        raise ValueError("scale_cols expects a 1D vector of length in_features.")
    if vec.numel() != matrix.shape[1]:
        raise ValueError(
            f"scale_cols dimension mismatch: matrix has {matrix.shape[1]} columns (in_features), "
            f"but vector has length {vec.numel()}."
        )
    return matrix.float() * vec.to(device=matrix.device, dtype=torch.float32).unsqueeze(0)


def scale_rows(matrix: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Scale each row i of 2D matrix [out, in] by vec[i]."""
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
        raise ValueError("scale_rows expects a 2D weight/score matrix [out_features, in_features].")
    if not isinstance(vec, torch.Tensor) or vec.ndim != 1:
        raise ValueError("scale_rows expects a 1D vector of length out_features.")
    if vec.numel() != matrix.shape[0]:
        raise ValueError(
            f"scale_rows dimension mismatch: matrix has {matrix.shape[0]} rows (out_features), "
            f"but vector has length {vec.numel()}."
        )
    return matrix.float() * vec.to(device=matrix.device, dtype=torch.float32).unsqueeze(1)


def row_normalize(matrix: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Divide each row by its L1 sum plus eps."""
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
        raise ValueError("row_normalize expects a 2D tensor.")
    x = matrix.float()
    return x / (x.abs().sum(dim=1, keepdim=True) + float(eps))


def col_normalize(matrix: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Divide each column by its L1 sum plus eps."""
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2:
        raise ValueError("col_normalize expects a 2D tensor.")
    x = matrix.float()
    return x / (x.abs().sum(dim=0, keepdim=True) + float(eps))


def zscore_dict(values: Mapping[str, float], clip: float = 2.5) -> dict[str, float]:
    """Standardize a module->scalar mapping to clipped z-scores."""
    if not values:
        return {}
    clean = {}
    for k, v in values.items():
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"zscore_dict received non-finite value for {k}: {v}")
        clean[k] = fv
    n = len(clean)
    mean = sum(clean.values()) / n
    var = sum((v - mean) ** 2 for v in clean.values()) / n
    std = math.sqrt(var)
    if std < 1e-12:
        return {k: 0.0 for k in clean}
    c = float(clip)
    return {k: max(-c, min(c, (v - mean) / std)) for k, v in clean.items()}


def rank_dict(values: Mapping[str, float]) -> dict[str, float]:
    """Map a module->scalar mapping to [-1.0, 1.0] percentile ranks (robust to outliers)."""
    if not values:
        return {}
    clean = {}
    for k, v in values.items():
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"rank_dict received non-finite value for {k}: {v}")
        clean[k] = fv
    n = len(clean)
    if n == 1:
        return {next(iter(clean)): 0.0}
    ordered = sorted(clean.items(), key=lambda kv: (kv[1], kv[0]))
    return {k: 2.0 * idx / (n - 1) - 1.0 for idx, (k, _) in enumerate(ordered)}


def allocate_from_sensitivity(
    modules: Sequence[str],
    sensitivity: Mapping[str, float],
    target_sparsity: float,
    strength: float = 0.06,
    lower: float | None = None,
    upper: float | None = None,
    use_rank: bool = False,
) -> dict[str, float]:
    """Map sensitivity scores to proposed cumulative sparsities.

    Higher sensitivity means a module is MORE important / fragile and receives
    LOWER sparsity (more protection). Lower sensitivity receives HIGHER sparsity.
    """
    names = tuple(modules)
    missing = [m for m in names if m not in sensitivity]
    if missing:
        raise ValueError(f"allocate_from_sensitivity missing modules: {missing[:3]}")
    subset = {m: float(sensitivity[m]) for m in names}
    norm = rank_dict(subset) if use_rank else zscore_dict(subset, clip=2.0)
    target = float(target_sparsity)
    amp = float(strength)
    lo = max(0.0, target - 0.15) if lower is None else float(lower)
    hi = min(0.95, target + 0.15) if upper is None else float(upper)
    return {m: max(lo, min(hi, target - amp * norm[m])) for m in names}




def safe_solve_right(B: torch.Tensor, A: torch.Tensor, damping: float = 1e-2) -> torch.Tensor:
    """Solve X @ (A + damping * diag_mean * I) = B in float32 with automatic ridge conditioning."""
    A_f = A.float()
    B_f = B.float()
    n = A_f.shape[0]
    diag_mean = A_f.diagonal().mean().abs().clamp_min(1e-12)
    reg = float(damping) * diag_mean
    A_reg = A_f.clone()
    idx = torch.arange(n, device=A_f.device)
    A_reg[idx, idx] = A_reg[idx, idx] + reg
    try:
        X = torch.linalg.solve(A_reg, B_f.T).T
        if torch.isfinite(X).all():
            return X
    except Exception:
        pass
    # Fallback with stronger ridge if A is severely ill-conditioned
    A_reg[idx, idx] = A_reg[idx, idx] + 10.0 * diag_mean
    return torch.linalg.solve(A_reg, B_f.T).T


def line_search_step(E: torch.Tensor, D: torch.Tensor, H: torch.Tensor, per_row: bool = False) -> torch.Tensor:
    """Exact 1D quadratic line search: alpha* = argmin_alpha tr((E + alpha*D) H (E + alpha*D)^T).

    Works for ANY update direction D of shape [out, in] (returns scalar tensor, or [out, 1] if per_row=True).
    Guards near-zero denominator rows relative to average curvature so dead rows return alpha=0 safely.
    """
    E_f, D_f, H_f = E.float(), D.float(), H.float()
    DH = D_f @ H_f
    if per_row:
        num = -(E_f * DH).sum(dim=1, keepdim=True)
        raw_den = (D_f * DH).sum(dim=1, keepdim=True)
        floor = raw_den.mean().abs().clamp_min(1e-12) * 1e-6
        alpha = torch.where(raw_den > floor, num / raw_den.clamp_min(floor), torch.zeros_like(num))
    else:
        num = -(E_f * DH).sum()
        raw_den = (D_f * DH).sum()
        alpha = num / raw_den.clamp_min(1e-12) if float(raw_den.item()) > 1e-12 else torch.zeros_like(num)
    return torch.nan_to_num(alpha, nan=0.0, posinf=0.0, neginf=0.0)


_OPS = {
    "scale_cols": scale_cols,
    "scale_rows": scale_rows,
    "row_normalize": row_normalize,
    "col_normalize": col_normalize,
    "zscore_dict": zscore_dict,
    "rank_dict": rank_dict,
    "allocate_from_sensitivity": allocate_from_sensitivity,
    "safe_solve_right": safe_solve_right,
    "line_search_step": line_search_step,
}
