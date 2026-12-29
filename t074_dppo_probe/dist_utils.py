"""Cross-rank reductions that keep every training rank in lockstep.

A rank that raises on its own leaves its peers blocked in the next collective, so every local
verdict is reduced first and all ranks then raise the same reason together.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .verification_probes import NonFiniteOrSkippedUpdateError, ProbeStopError

# Fixed table so that a reason can travel through an integer all_reduce(MAX). Order is identical on all ranks.
REASON_CODES = (
    "",
    "unexpected_local_exception",
    "peer_reason_not_in_table",
    "forbidden_lora_detected",
    "nonfinite_advantages",
    "minibatch_geometry_mismatch",
    "nonfinite_grad",
    "nonfinite_grad_before_clip",
    "nonfinite_grad_norm_skipped_update",
    "optimizer_step_silently_skipped",
    "nonfinite_grad_norm",
    "nonpositive_grad_norm",
    "clip_norm_mismatch",
    "missing_adamw_moments",
    "adamw_moment_not_on_cpu",
    "nonfinite_adamw_moments",
    "skipped_update_no_optimizer_state",
    "all_zero_adamw_moments",
    "unexpected_optimizer_step_count",
    "nonfinite_weights",
    "zero_fp32_weight_change",
)


def dist_ready() -> bool:
    import torch

    return bool(torch.distributed.is_available() and torch.distributed.is_initialized())


def world_size() -> int:
    import torch

    return int(torch.distributed.get_world_size()) if dist_ready() else 1


def reduce_vector(values: Sequence[float], *, op: str) -> list[float]:
    """Return the element-wise SUM or MAX across ranks (identity when torch.distributed is not initialised)."""
    import torch

    if op not in ("sum", "max"):
        raise ValueError(f"unsupported reduction {op!r}")
    vals = [float(v) for v in values]
    if not vals or not dist_ready():
        return vals
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    t = torch.tensor(vals, dtype=torch.float64, device=device)
    reduce_op = torch.distributed.ReduceOp.SUM if op == "sum" else torch.distributed.ReduceOp.MAX
    torch.distributed.all_reduce(t, op=reduce_op)
    return [float(x) for x in t.cpu().tolist()]


def raise_together(local_exc: Optional[BaseException], *, stage: str) -> None:
    """All ranks raise the same reason if any rank holds a local failure; otherwise return on every rank."""
    code = 0
    if local_exc is not None:
        reason = getattr(local_exc, "reason_code", None)
        if reason is None:
            code = REASON_CODES.index("unexpected_local_exception")
        elif reason in REASON_CODES:
            code = REASON_CODES.index(reason)
        else:
            code = REASON_CODES.index("peer_reason_not_in_table")
    agreed = int(reduce_vector([code], op="max")[0])
    if agreed == 0:
        return
    if local_exc is not None and code == agreed:
        raise local_exc
    reason = REASON_CODES[agreed]
    message = f"[{stage}] a peer rank reported {reason!r}; all ranks stop together"
    if reason.startswith("nonfinite") or "skipped" in reason:
        raise NonFiniteOrSkippedUpdateError(reason, message, details={"stage": stage, "peer_reported": True})
    raise ProbeStopError(reason, message, details={"stage": stage, "peer_reported": True})


def local_shard(t: Any) -> Any:
    """Local shard of a DTensor, or the tensor itself."""
    return t.to_local() if hasattr(t, "to_local") else t


__all__ = ["REASON_CODES", "dist_ready", "local_shard", "raise_together", "reduce_vector", "world_size"]
