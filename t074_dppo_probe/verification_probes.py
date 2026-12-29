"""Requirement 5 & 7: True-update verification, independent grad-norm check before first clip,
CPU AdamW moment checks,
and exact pinned-memory / sync-peak recomputation helpers.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

from .constants import (
    CLIP_NORM_ATOL,
    CLIP_NORM_RTOL,
    GIB,
)


class ProbeStopError(RuntimeError):
    """Base error for mandatory probe auto-stop triggers."""

    def __init__(self, reason_code: str, message: str, *, framework_failed: bool = True, details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.reason_code = reason_code
        self.framework_failed = framework_failed
        self.details = details or {}

    def __reduce__(self):
        # The default rebuilds with cls(*self.args) and fails for these signatures once Ray pickles the error.
        return (
            _rebuild_probe_error,
            (type(self), str(self), self.reason_code, self.framework_failed, dict(self.details)),
        )


def _rebuild_probe_error(cls, message, reason_code, framework_failed, details):
    exc = cls.__new__(cls)
    RuntimeError.__init__(exc, message)
    exc.reason_code = reason_code
    exc.framework_failed = framework_failed
    exc.details = details
    return exc


class ZeroAdvantageStop(ProbeStopError):
    """Raised when a minibatch has all-zero advantages: record '没验到' and stop (NOT a framework failure)."""

    def __init__(self, minibatch_idx: int, step: int):
        super().__init__(
            reason_code="not_verified_zero_advantage",
            message=f"没验到（step={step} minibatch={minibatch_idx} 优势全零，停止核验，不据此判框架失败）",
            framework_failed=False,
            details={"step": step, "minibatch_idx": minibatch_idx},
        )


class GradClipVerificationError(ProbeStopError):
    """Raised when independent FP64 grad-norm disagrees with framework norm or norm is non-finite/non-positive."""


class NonFiniteOrSkippedUpdateError(ProbeStopError):
    """Raised on NaN/Inf gradients, non-finite weights/moments, or skipped optimizer update."""


class WeightSyncVerificationError(ProbeStopError):
    """Raised when rollout loaded weights mismatch training weights or exhibit zero changed elements."""


def _is_vision_param(name: str) -> bool:
    low = name.lower()
    return ("visual" in low) or ("vision" in low)


def _is_lora_param(name: str) -> bool:
    low = name.lower()
    return ("lora_" in low) or (".lora." in low) or ("adapter" in low and "lora" in low)


def inspect_model_parameters(named_parameters: Sequence[tuple[str, Any]]) -> dict[str, int]:
    """Count total, trainable and grad-bearing parameters, vision tower separated, zero LoRA asserted.

    Per-tensor "has a nonzero / non-finite gradient" flags come from local shards and are reduced with MAX, so
    every rank sees the same global verdict and all ranks raise together.
    """
    import torch

    from .dist_utils import local_shard, reduce_vector

    rows = list(named_parameters)
    nonzero, nonfinite = [], []
    for _name, p in rows:
        grad = getattr(p, "grad", None)
        local = None if grad is None else local_shard(grad.detach())
        if local is None or local.numel() == 0:
            nonzero.append(0.0)
            nonfinite.append(0.0)
            continue
        finite = bool(torch.isfinite(local).all().item())
        nonfinite.append(0.0 if finite else 1.0)
        nonzero.append(1.0 if bool(torch.count_nonzero(local).item()) else 0.0)
    flags = reduce_vector([*nonzero, *nonfinite], op="max")
    nonzero, nonfinite = flags[: len(rows)], flags[len(rows):]

    out = dict.fromkeys(
        ("total_params", "trainable_params", "trainable_lang_params", "trainable_vision_params",
         "grad_bearing_params", "grad_bearing_lang_params", "grad_bearing_vision_params", "lora_params"), 0)
    for (name, p), has_grad in zip(rows, nonzero):
        n = int(p.numel())
        side = "vision" if _is_vision_param(name) else "lang"
        out["total_params"] += n
        out["lora_params"] += n if _is_lora_param(name) else 0
        if getattr(p, "requires_grad", False):
            out["trainable_params"] += n
            out[f"trainable_{side}_params"] += n
        if has_grad:
            out["grad_bearing_params"] += n
            out[f"grad_bearing_{side}_params"] += n

    if out["lora_params"] > 0:
        raise ProbeStopError(
            "forbidden_lora_detected",
            f"Full-parameter probe detected {out['lora_params']} LoRA parameters (strictly forbidden).",
            details={"lora_params": out["lora_params"]},
        )
    bad = int(sum(nonfinite))
    if bad > 0:
        raise NonFiniteOrSkippedUpdateError(
            "nonfinite_grad",
            f"Detected {bad} parameter tensors with non-finite gradients.",
            details={"nonfinite_grad_tensors": bad},
        )
    return out


def check_minibatch_advantages(
    advantages: Any,
    *,
    step: int,
    rank_minibatch_size: int,
    expected_lessons: int,
) -> list[dict[str, Any]]:
    """Check every minibatch BEFORE any backward, on counts summed over all ranks.

    One rank may legitimately hold only lessons of a problem whose 16 rewards are identical, so a local
    all-zero shard proves nothing. Only a minibatch that is zero on every rank raises ``ZeroAdvantageStop``.
    """
    import torch

    from .dist_utils import reduce_vector

    adv = advantages.detach() if isinstance(advantages, torch.Tensor) else torch.as_tensor(advantages)
    chunks = list(adv.split(int(rank_minibatch_size)))
    local: list[float] = []
    for chunk in chunks:
        local += [
            float(torch.count_nonzero(chunk).item()),
            float(chunk.shape[0]),
            float((~torch.isfinite(chunk)).sum().item()),
        ]
    # The reduction itself needs equal vector lengths, so agree on the minibatch count first.
    n_max = int(reduce_vector([len(chunks)], op="max")[0])
    n_min = -int(reduce_vector([-len(chunks)], op="max")[0])
    if n_max != n_min or n_max == 0:
        raise ProbeStopError("minibatch_geometry_mismatch", f"Ranks disagree on minibatch count: {n_min}..{n_max}")
    total = reduce_vector(local, op="sum")

    out = []
    for i in range(n_max):
        nonzero, lessons, nonfinite = (int(x) for x in total[3 * i: 3 * i + 3])
        if nonfinite:
            raise NonFiniteOrSkippedUpdateError(
                "nonfinite_advantages", f"{nonfinite} non-finite advantages at step={step} mb={i}")
        if lessons != int(expected_lessons):
            raise ProbeStopError(
                "minibatch_geometry_mismatch",
                f"step={step} mb={i} holds {lessons} lessons over all ranks, expected {expected_lessons}")
        out.append({"step": step, "minibatch_idx": i, "lessons": lessons, "nonzero_advantage_elements": nonzero})
    for rec in out:
        if rec["nonzero_advantage_elements"] == 0:
            raise ZeroAdvantageStop(minibatch_idx=rec["minibatch_idx"], step=step)
    return out


def independent_grad_l2_norm_fp64(parameters: Sequence[Any]) -> float:
    """Independent FP64 global L2 gradient norm (run BEFORE the first clipping).

    Sums squared local shards and reduces with SUM. NaN survives the sum, so a non-finite shard on one rank
    yields NaN on every rank.
    """
    import torch

    from .dist_utils import local_shard, reduce_vector

    sq_sum = 0.0
    for p in parameters:
        g = getattr(p, "grad", None)
        if g is None:
            continue
        if any(pl.is_replicate() for pl in getattr(g, "placements", ())):
            raise ProbeStopError("replicated_grad_placement", "FSDP2 gradients are expected to be sharded")
        local = local_shard(g.detach()).to(dtype=torch.float64)
        sq_sum += float((local * local).sum().item())
    if not math.isfinite(sq_sum):
        sq_sum = float("nan")
    total = reduce_vector([sq_sum], op="sum")[0]
    return math.sqrt(total) if math.isfinite(total) else float("nan")


def verify_first_clip_grad_norm(
    *,
    framework_norm: float,
    independent_norm: float,
    rtol: float = CLIP_NORM_RTOL,
    atol: float = CLIP_NORM_ATOL,
) -> dict[str, Any]:
    """Compare framework grad norm vs independent FP64 norm against locked tolerance."""
    fw = float(framework_norm)
    ind = float(independent_norm)
    if not (math.isfinite(fw) and math.isfinite(ind)):
        raise GradClipVerificationError(
            "nonfinite_grad_norm",
            f"Non-finite gradient norm detected: framework={fw}, independent={ind}",
            details={"framework_norm": fw, "independent_norm": ind},
        )
    if fw <= 0.0 or ind <= 0.0:
        raise GradClipVerificationError(
            "nonpositive_grad_norm",
            f"Gradient norm must be strictly positive: framework={fw}, independent={ind}",
            details={"framework_norm": fw, "independent_norm": ind},
        )
    abs_diff = abs(fw - ind)
    scale = max(abs(fw), abs(ind))
    allowed = atol + rtol * scale
    rel_diff = abs_diff / scale if scale > 0.0 else 0.0
    if abs_diff > allowed:
        raise GradClipVerificationError(
            "clip_norm_mismatch",
            f"First-clip independent grad-norm mismatch: framework={fw:.8g}, independent={ind:.8g}, "
            f"abs_diff={abs_diff:.8g} > allowed={allowed:.8g} (rtol={rtol}, atol={atol})",
            details={
                "framework_norm": fw,
                "independent_norm": ind,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "rtol": rtol,
                "atol": atol,
            },
        )
    return {
        "framework_norm": fw,
        "independent_norm": ind,
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "rtol": rtol,
        "atol": atol,
        "passed": True,
    }


def snapshot_fp32_param_samples(
    named_parameters: Sequence[tuple[str, Any]],
    *,
    max_elems_per_tensor: int = 256,
) -> dict[str, Any]:
    """Capture private in-memory FP32 clones of sampled slices (kept strictly in-process, NEVER serialized)."""
    import torch

    snap: dict[str, Any] = {}
    for name, p in named_parameters:
        local = p.detach()
        if hasattr(local, "to_local"):
            local = local.to_local()
        flat = local.reshape(-1)
        k = min(int(max_elems_per_tensor), int(flat.numel()))
        if k <= 0:
            continue
        snap[name] = flat[:k].to(device="cpu", dtype=torch.float32).clone()
    return snap


def verify_cpu_adamw_update(
    *,
    optimizer: Any,
    named_parameters: Sequence[tuple[str, Any]],
    pre_snapshot: Mapping[str, Any],
    expected_step_count: int,
    max_elems_per_tensor: int = 256,
) -> dict[str, Any]:
    """Verify after optimizer.step():
    1. Both AdamW moments (exp_avg, exp_avg_sq) reside on CPU, are finite, and are non-zero.
    2. Optimizer step counter matches expected_step_count (catches skipped updates).
    3. Sampled FP32 weights across layers truly changed (counts only; notes lr=1e-6 BF16 invariance).
    """
    import torch

    checked_state_tensors = 0
    nonzero_exp_avg_tensors = 0
    nonzero_exp_avg_sq_tensors = 0
    step_counts_seen: set[int] = set()

    for name, p in named_parameters:
        st = optimizer.state.get(p)
        if not st:
            continue
        if "exp_avg" not in st or "exp_avg_sq" not in st:
            raise NonFiniteOrSkippedUpdateError(
                "missing_adamw_moments", f"Parameter {name} missing exp_avg or exp_avg_sq in optimizer state"
            )
        m = st["exp_avg"]
        v = st["exp_avg_sq"]
        m_loc = m.to_local() if hasattr(m, "to_local") else m
        v_loc = v.to_local() if hasattr(v, "to_local") else v
        if m_loc.device.type != "cpu" or v_loc.device.type != "cpu":
            raise ProbeStopError(
                "adamw_moment_not_on_cpu",
                f"AdamW moments for {name} are not on CPU: exp_avg={m_loc.device}, exp_avg_sq={v_loc.device}",
                details={"param": name, "exp_avg_device": str(m_loc.device), "exp_avg_sq_device": str(v_loc.device)},
            )
        if not (bool(torch.isfinite(m_loc).all().item()) and bool(torch.isfinite(v_loc).all().item())):
            raise NonFiniteOrSkippedUpdateError(
                "nonfinite_adamw_moments", f"Non-finite AdamW moment detected for {name}"
            )
        if bool((m_loc.abs() > 0).any().item()):
            nonzero_exp_avg_tensors += 1
        if bool((v_loc.abs() > 0).any().item()):
            nonzero_exp_avg_sq_tensors += 1
        raw_step = st.get("step", 0)
        step_int = int(raw_step.item()) if hasattr(raw_step, "item") else int(raw_step)
        step_counts_seen.add(step_int)
        checked_state_tensors += 1

    if checked_state_tensors == 0:
        raise NonFiniteOrSkippedUpdateError(
            "skipped_update_no_optimizer_state",
            "Optimizer state is empty after step() (update was skipped or no gradients existed).",
        )
    if nonzero_exp_avg_tensors == 0 or nonzero_exp_avg_sq_tensors == 0:
        raise NonFiniteOrSkippedUpdateError(
            "all_zero_adamw_moments",
            f"AdamW moments are all zero (nonzero exp_avg={nonzero_exp_avg_tensors}, exp_avg_sq={nonzero_exp_avg_sq_tensors}).",
        )
    if expected_step_count not in step_counts_seen or any(s != expected_step_count for s in step_counts_seen):
        raise NonFiniteOrSkippedUpdateError(
            "unexpected_optimizer_step_count",
            f"Expected optimizer step count {expected_step_count}, observed {sorted(step_counts_seen)}",
            details={"expected": expected_step_count, "observed": sorted(step_counts_seen)},
        )

    post_snap = snapshot_fp32_param_samples(named_parameters, max_elems_per_tensor=max_elems_per_tensor)
    checked_tensors = 0
    changed_fp32_tensors = 0
    checked_elements = 0
    changed_fp32_elements = 0
    changed_bf16_elements = 0

    for name, before in pre_snapshot.items():
        if name not in post_snap:
            continue
        after = post_snap[name]
        if not bool(torch.isfinite(after).all().item()):
            raise NonFiniteOrSkippedUpdateError("nonfinite_weights", f"Non-finite FP32 weights after step in {name}")
        checked_tensors += 1
        checked_elements += int(after.numel())
        diff_mask = after != before
        c_fp32 = int(diff_mask.sum().item())
        if c_fp32 > 0:
            changed_fp32_tensors += 1
            changed_fp32_elements += c_fp32
        bf16_diff = (after.to(torch.bfloat16) != before.to(torch.bfloat16)).sum().item()
        changed_bf16_elements += int(bf16_diff)

    if changed_fp32_elements <= 0:
        raise NonFiniteOrSkippedUpdateError(
            "zero_fp32_weight_change",
            f"Zero sampled FP32 elements changed across {checked_tensors} tensors after optimizer.step().",
        )

    return {
        "moments_on_cpu": True,
        "moments_finite": True,
        "checked_state_tensors": checked_state_tensors,
        "nonzero_exp_avg_tensors": nonzero_exp_avg_tensors,
        "nonzero_exp_avg_sq_tensors": nonzero_exp_avg_sq_tensors,
        "optimizer_step_count": expected_step_count,
        "checked_fp32_tensors": checked_tensors,
        "changed_fp32_tensors": changed_fp32_tensors,
        "checked_fp32_elements": checked_elements,
        "changed_fp32_elements": changed_fp32_elements,
        "changed_bf16_elements": changed_bf16_elements,
        "bf16_note": "At lr=1e-6, most BF16-cast weights remain unchanged (normal; FP32 delta is authoritative).",
    }


# ---------------------------------------------------------------------------
# Audit item 7: Pinned-memory power-of-2 & receiver-clone sync-peak calculators
# ---------------------------------------------------------------------------

def caching_host_allocator_round_bytes(nbytes: int) -> int:
    """PyTorch ``CachingHostAllocator.h:250`` power-of-two allocation size rounding."""
    n = int(nbytes)
    if n <= 0:
        return 0
    if n <= 512:
        return 512
    return 1 << (n - 1).bit_length()


def estimate_fsdp2_cpu_offload_ram_gib(
    tensor_shapes_and_is_vision: Sequence[tuple[Sequence[int], bool]],
    *,
    fsdp_size: int = 4,
    all_params_have_grad: bool = True,
) -> dict[str, float]:
    """Exact per-tensor FSDP2 CPUOffloadPolicy(pin_memory=True) host RAM budget with pow2 rounding.

    - Sharded FP32 params and sharded FP32 grads use pinned host memory (``CachingHostAllocator`` pow2).
    - AdamW ``exp_avg`` and ``exp_avg_sq`` use pageable CPU heap (raw FP32 size).
    """
    raw_param_b = 0
    pow2_param_b = 0
    raw_grad_b = 0
    pow2_grad_b = 0
    raw_adam_b = 0

    for shape, is_vis in tensor_shapes_and_is_vision:
        numel = 1
        for d in shape:
            numel *= int(d)
        shard_dim = 0
        for i, d in enumerate(shape):
            if int(d) % fsdp_size == 0:
                shard_dim = i
                break
        d0 = int(shape[shard_dim]) if shape else 1
        rest = numel // d0 if shape else 1
        q, r = divmod(d0, fsdp_size)
        rank_bytes = [(q + (1 if rk < r else 0)) * rest * 4 for rk in range(fsdp_size)]
        rb = sum(rank_bytes)
        pb = sum(caching_host_allocator_round_bytes(b) for b in rank_bytes)
        raw_param_b += rb
        pow2_param_b += pb
        if all_params_have_grad or not is_vis:
            raw_grad_b += rb
            pow2_grad_b += pb
            raw_adam_b += 2 * rb

    total_raw = raw_param_b + raw_grad_b + raw_adam_b
    total_pow2 = pow2_param_b + pow2_grad_b + raw_adam_b
    return {
        "param_raw_gib": round(raw_param_b / GIB, 4),
        "param_pow2_gib": round(pow2_param_b / GIB, 4),
        "grad_raw_gib": round(raw_grad_b / GIB, 4),
        "grad_pow2_gib": round(pow2_grad_b / GIB, 4),
        "adamw_moments_raw_gib": round(raw_adam_b / GIB, 4),
        "total_raw_gib": round(total_raw / GIB, 2),
        "total_pow2_gib": round(total_pow2 / GIB, 2),
        "pow2_overhead_gib": round((total_pow2 - total_raw) / GIB, 2),
        "pinned_round_ratio": round((pow2_param_b / raw_param_b) if raw_param_b else 1.0, 4),
    }


def estimate_weight_sync_peak_gib(
    *,
    vllm_bf16_weights_gib: float = 12.74,
    vllm_runtime_gib_range: tuple[float, float] = (3.0, 5.0),
    sender_ipc_bucket_gib: float = 6.0,
    max_single_fp32_tensor_gib: float = 4.74,
    receiver_clone_bucket_gib_range: tuple[float, float] = (4.74, 6.0),
    conversion_frag_gib_range: tuple[float, float] = (1.0, 4.0),
) -> dict[str, float]:
    """Revised per-GPU weight-sync peak accounting for receiver-side `.clone()` (`bucketed_weight_transfer.py:249-254`)."""
    low = (
        vllm_bf16_weights_gib
        + vllm_runtime_gib_range[0]
        + sender_ipc_bucket_gib
        + max_single_fp32_tensor_gib
        + receiver_clone_bucket_gib_range[0]
        + conversion_frag_gib_range[0]
    )
    high = (
        vllm_bf16_weights_gib
        + vllm_runtime_gib_range[1]
        + sender_ipc_bucket_gib
        + max_single_fp32_tensor_gib
        + receiver_clone_bucket_gib_range[1]
        + conversion_frag_gib_range[1]
    )
    return {
        "sync_peak_low_gib": round(low, 2),
        "sync_peak_high_gib": round(high, 2),
        "receiver_clone_added_low_gib": receiver_clone_bucket_gib_range[0],
        "receiver_clone_added_high_gib": receiver_clone_bucket_gib_range[1],
    }
