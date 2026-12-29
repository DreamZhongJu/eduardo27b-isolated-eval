"""Requirement 5 & 7: True-update verification, independent grad-norm check before first clip,
CPU AdamW moment checks, post-sync rollout loaded-weight verification (counts only, ZERO weight values),
and exact pinned-memory / sync-peak recomputation helpers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .constants import (
    CLIP_NORM_ATOL,
    CLIP_NORM_RTOL,
    GIB,
    MAX_SYNC_PROBE_COORDS_PER_TENSOR,
    MAX_SYNC_PROBE_LAYERS,
)


class ProbeStopError(RuntimeError):
    """Base error for mandatory probe auto-stop triggers."""

    def __init__(self, reason_code: str, message: str, *, framework_failed: bool = True, details: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.reason_code = reason_code
        self.framework_failed = framework_failed
        self.details = details or {}

    @staticmethod
    def _rebuild(cls: type["ProbeStopError"], reason_code: str, message: str, framework_failed: bool, details: dict[str, Any]):
        # Ray serializes worker exceptions before they reach the driver.  Do
        # not invoke subclass constructors because their signatures differ.
        obj = cls.__new__(cls)
        RuntimeError.__init__(obj, message)
        obj.reason_code = reason_code
        obj.framework_failed = framework_failed
        obj.details = dict(details or {})
        return obj

    def __reduce__(self):
        return (
            ProbeStopError._rebuild,
            (type(self), self.reason_code, str(self), bool(self.framework_failed), dict(self.details)),
        )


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


def map_rollout_parameter_name(name: str, *, direction: str = "either") -> str:
    """Map the vLLM 0.19.1/Qwen checkpoint prefix to the HF/veRL prefix.

    TP workers expose ``language_model.model.*`` while the FSDP actor exposes
    ``model.language_model.*``.  Keeping this conversion explicit prevents a
    silent 0/8 sampled-probe match.  ``direction='to_rollout'`` performs the
    inverse mapping and all other values normalize to the HF spelling.
    """
    value = str(name)
    hf = "model.language_model."
    rollout = "language_model.model."
    if direction == "to_rollout" and value.startswith(hf):
        return rollout + value[len(hf):]
    if direction != "to_rollout" and value.startswith(rollout):
        return hf + value[len(rollout):]
    return value


def resolve_parameter_name_mapping(
    rollout_names: Sequence[str], training_names: Sequence[str], *, minimum_hits: int = 1
) -> dict[str, str]:
    """Return rollout-name -> training-name matches and fail closed on no hits."""
    train = {str(n) for n in training_names}
    mapping: dict[str, str] = {}
    for raw in rollout_names:
        r = str(raw)
        candidates = (r, map_rollout_parameter_name(r))
        for candidate in candidates:
            if candidate in train:
                mapping[r] = candidate
                break
    if len(mapping) < int(minimum_hits):
        raise WeightSyncVerificationError(
            "missing_sync_probe_tensor",
            f"Parameter-name mapping matched {len(mapping)} tensors, required at least {minimum_hits}.",
            details={"rollout_count": len(tuple(rollout_names)), "training_count": len(train)},
        )
    return mapping


def _is_vision_param(name: str) -> bool:
    low = name.lower()
    return ("visual" in low) or ("vision" in low)


def _is_lora_param(name: str) -> bool:
    low = name.lower()
    return ("lora_" in low) or (".lora." in low) or ("adapter" in low and "lora" in low)


def inspect_model_parameters(named_parameters: Sequence[tuple[str, Any]]) -> dict[str, int]:
    """Count total, trainable, and grad-bearing parameters, separating vision tower and asserting zero LoRA."""
    total_params = 0
    trainable_params = 0
    trainable_lang_params = 0
    trainable_vision_params = 0
    grad_bearing_params = 0
    grad_bearing_lang_params = 0
    grad_bearing_vision_params = 0
    lora_params = 0
    nonfinite_grad_tensors = 0

    for name, p in named_parameters:
        n = int(p.numel())
        total_params += n
        if _is_lora_param(name):
            lora_params += n
        is_vis = _is_vision_param(name)
        if getattr(p, "requires_grad", False):
            trainable_params += n
            if is_vis:
                trainable_vision_params += n
            else:
                trainable_lang_params += n
        grad = getattr(p, "grad", None)
        if grad is not None:
            import torch
            if not bool(torch.isfinite(grad).all().item()):
                nonfinite_grad_tensors += 1
            elif bool((grad.abs() > 0).any().item()):
                grad_bearing_params += n
                if is_vis:
                    grad_bearing_vision_params += n
                else:
                    grad_bearing_lang_params += n

    if lora_params > 0:
        raise ProbeStopError(
            "forbidden_lora_detected",
            f"Full-parameter probe detected {lora_params} LoRA parameters (strictly forbidden).",
            details={"lora_params": lora_params},
        )
    if nonfinite_grad_tensors > 0:
        raise NonFiniteOrSkippedUpdateError(
            "nonfinite_grad",
            f"Detected {nonfinite_grad_tensors} parameter tensors with non-finite gradients.",
            details={"nonfinite_grad_tensors": nonfinite_grad_tensors},
        )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_lang_params": trainable_lang_params,
        "trainable_vision_params": trainable_vision_params,
        "grad_bearing_params": grad_bearing_params,
        "grad_bearing_lang_params": grad_bearing_lang_params,
        "grad_bearing_vision_params": grad_bearing_vision_params,
        "lora_params": lora_params,
    }


def check_minibatch_advantages(advantages: Any, *, step: int, minibatch_idx: int) -> dict[str, Any]:
    """Verify minibatch advantages are finite and non-zero; all-zero raises ZeroAdvantageStop ('没验到')."""
    import torch

    adv = advantages if isinstance(advantages, torch.Tensor) else torch.as_tensor(advantages, dtype=torch.float64)
    if adv.numel() == 0:
        raise ProbeStopError("empty_advantages", f"Empty advantage tensor at step={step} mb={minibatch_idx}")
    if not bool(torch.isfinite(adv).all().item()):
        raise NonFiniteOrSkippedUpdateError(
            "nonfinite_advantages", f"Non-finite advantage values at step={step} mb={minibatch_idx}"
        )
    max_abs = float(adv.abs().max().item())
    nonzero_count = int((adv.abs() > 0).sum().item())
    if nonzero_count == 0 or max_abs == 0.0:
        raise ZeroAdvantageStop(minibatch_idx=minibatch_idx, step=step)
    return {
        "step": step,
        "minibatch_idx": minibatch_idx,
        "advantage_elements": int(adv.numel()),
        "nonzero_advantage_elements": nonzero_count,
        "max_abs_advantage": max_abs,
    }


def check_minibatch_advantages_global(
    advantages: Any, *, step: int, minibatch_idx: int, all_reduce_count_fn: Optional[Any] = None
) -> dict[str, Any]:
    """Check a minibatch after aggregating non-zero counts across FSDP ranks.

    A rank may own only identical-reward examples while another rank has the
    non-zero examples.  The old local check incorrectly stopped that valid
    minibatch.  The count reduction is deliberately separate from the tensor
    value check and works with injected collectives in CPU contract tests.
    """
    import torch
    adv = advantages if isinstance(advantages, torch.Tensor) else torch.as_tensor(advantages)
    if adv.numel() == 0:
        raise ProbeStopError("empty_advantages", f"Empty advantage tensor at step={step} mb={minibatch_idx}")
    if not bool(torch.isfinite(adv).all().item()):
        raise NonFiniteOrSkippedUpdateError("nonfinite_advantages", f"Non-finite advantage values at step={step} mb={minibatch_idx}")
    local_count = int((adv.abs() > 0).sum().item())
    global_count = int(all_reduce_count_fn(local_count)) if all_reduce_count_fn is not None else local_count
    if all_reduce_count_fn is None and torch.distributed.is_available() and torch.distributed.is_initialized():
        count = torch.tensor([local_count], dtype=torch.long, device=adv.device)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
        global_count = int(count.item())
    if global_count == 0:
        raise ZeroAdvantageStop(minibatch_idx=minibatch_idx, step=step)
    return {
        "step": step,
        "minibatch_idx": minibatch_idx,
        "advantage_elements": int(adv.numel()),
        "local_nonzero_advantage_elements": local_count,
        "global_nonzero_advantage_elements": global_count,
        "max_abs_advantage": float(adv.abs().max().item()),
    }


def independent_grad_l2_norm_fp64(
    parameters: Sequence[Any],
    *,
    all_reduce_sum_fn: Optional[Any] = None,
    use_dist_all_reduce: bool = True,
    dist_group: Any = None,
) -> float:
    """Independent FP64 global L2 gradient norm recomputation (run BEFORE first clipping).

    Under distributed FSDP2, each rank computes the local FP64 sum of squared gradients across
    its local DTensor shards and sums across ranks via ``torch.distributed.all_reduce(..., SUM)``
    (or injected ``all_reduce_sum_fn``) BEFORE taking ``math.sqrt``.
    """
    import torch

    sq_sum = 0.0
    local_nonfinite = False
    for p in parameters:
        g = getattr(p, "grad", None)
        if g is None:
            continue
        local_g = g.to_local() if hasattr(g, "to_local") else g
        local_f64 = local_g.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(local_f64).all().item()):
            local_nonfinite = True
            sq_sum = float("nan")
            break
        sq_sum += float((local_f64 * local_f64).sum().item())

    if all_reduce_sum_fn is not None:
        sq_sum = float(all_reduce_sum_fn(float("nan") if local_nonfinite else sq_sum))
    elif (
        use_dist_all_reduce
        and hasattr(torch, "distributed")
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        backend = ""
        try:
            backend = str(torch.distributed.get_backend(dist_group)).lower()
        except Exception:
            backend = ""
        dev = torch.device("cuda", torch.cuda.current_device()) if (backend == "nccl" and torch.cuda.is_available()) else torch.device("cpu")
        t = torch.tensor([float("nan") if local_nonfinite else sq_sum], dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM, group=dist_group)
        sq_sum = float(t.item())

    if local_nonfinite or not math.isfinite(sq_sum) or sq_sum < 0.0:
        return float("nan")
    return math.sqrt(sq_sum)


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


def select_probe_layer_names(
    param_names: Sequence[str],
    *,
    max_layers: int = MAX_SYNC_PROBE_LAYERS,
) -> list[str]:
    """Deterministically pick <= max_layers fixed layers for O(1)-memory post-sync verification.

    Prefers non-fused replicated 1D norm layers (e.g. ``input_layernorm``, ``post_attention_layernorm``,
    ``norm``) when available so TP=4 vLLM workers share identical parameter shapes with FSDP2,
    falling back to evenly spaced language-model layers for small/synthetic models.
    """
    names = [n for n in sorted(set(str(x) for x in param_names)) if not _is_vision_param(n)]
    if not names:
        names = sorted(set(str(x) for x in param_names))
    if not names:
        return []
    cap = max(1, int(max_layers))
    norm_like = [
        n for n in names
        if any(tok in n.lower() for tok in ("input_layernorm", "post_attention_layernorm", ".norm.weight", "layernorm"))
    ]
    # Norm layers are useful for exact equality but often do not cross a BF16
    # quantum at lr=1e-6. Prefer ordinary linear layers for the change probe.
    linear_like = [n for n in names if any(tok in n.lower() for tok in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))]
    pool = linear_like or names
    if len(pool) <= cap:
        return list(pool)
    # Deterministic evenly spaced indices including first and last
    picked_idx = sorted({round(i * (len(pool) - 1) / (cap - 1)) for i in range(cap)})
    return [pool[i] for i in picked_idx]


def build_fixed_probe_coords(
    numel_by_name: Mapping[str, int],
    *,
    max_layers: int = MAX_SYNC_PROBE_LAYERS,
    max_coords_per_tensor: int = MAX_SYNC_PROBE_COORDS_PER_TENSOR,
) -> dict[str, list[int]]:
    """Build deterministic fixed <=64 flat indices per selected layer (O(1) memory, zero full-model scan)."""
    cap_coords = max(1, min(int(max_coords_per_tensor), MAX_SYNC_PROBE_COORDS_PER_TENSOR))
    selected_layers = select_probe_layer_names(list(numel_by_name.keys()), max_layers=max_layers)
    coords: dict[str, list[int]] = {}
    for name in selected_layers:
        n = int(numel_by_name[name])
        if n <= 0:
            continue
        if n <= cap_coords:
            coords[name] = list(range(n))
        else:
            step = max(1, n // cap_coords)
            idxs = [i * step for i in range(cap_coords) if i * step < n]
            coords[name] = sorted(set(idxs))[:cap_coords]
    return coords


def read_sampled_tensor_slices(
    weights_by_name: Mapping[str, Any],
    probe_coords: Mapping[str, Sequence[int]],
    *,
    target_dtype: Any = None,
    max_coords_per_tensor: int = MAX_SYNC_PROBE_COORDS_PER_TENSOR,
) -> dict[str, Any]:
    """Read ONLY <=64 flat coordinates per selected layer onto CPU (NEVER clones full tensors/models)."""
    import torch

    cap = max(1, min(int(max_coords_per_tensor), MAX_SYNC_PROBE_COORDS_PER_TENSOR))
    samples: dict[str, Any] = {}
    for name, idxs in sorted(probe_coords.items()):
        if not idxs or name not in weights_by_name:
            continue
        if len(idxs) > cap:
            raise ValueError(f"Refusing > {cap} probe coords ({len(idxs)}) for {name!r} to prevent bulk cloning")
        t = weights_by_name[name].detach()
        if hasattr(t, "full_tensor"):
            # veRL FSDP2 requires materializing on the owning device first.
            # This stays O(1) because only the bounded probe slice is read.
            if hasattr(t, "to"):
                try:
                    t = t.to(device=getattr(t, "device", None) or "cpu")
                except Exception:
                    pass
            t = t.full_tensor()
        elif hasattr(t, "to_local"):
            t = t.to_local()
        flat = t.reshape(-1)
        valid = [int(i) for i in idxs if 0 <= int(i) < int(flat.numel())]
        if not valid:
            continue
        idx_t = torch.tensor(valid, dtype=torch.long, device=flat.device)
        sliced = flat.index_select(0, idx_t).to(device="cpu")
        if target_dtype is not None:
            sliced = sliced.to(dtype=target_dtype)
        samples[name] = sliced.contiguous()
    return samples


def decode_rpc_sampled_weights(rpc_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Decode in-memory sampled CPU tensors returned by ``T074vLLMColocateWorkerExtension.t074_read_sampled_weights``."""
    import torch

    dtype_map = {
        "torch.bfloat16": torch.bfloat16,
        "torch.float16": torch.float16,
        "torch.float32": torch.float32,
        "torch.float64": torch.float64,
    }
    tensors_in = rpc_payload.get("tensors") or {}
    decoded: dict[str, Any] = {}
    for name, info in tensors_in.items():
        dt_str = str(info["dtype"])
        if dt_str not in dtype_map:
            raise WeightSyncVerificationError("unsupported_sampled_dtype", f"Unsupported rollout weight dtype: {dt_str}")
        dt = dtype_map[dt_str]
        raw_bytes = bytes.fromhex(str(info["raw_bytes_hex"]))
        u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        decoded[str(name)] = u8.view(dt).clone()
    return decoded


def verify_rollout_sampled_slices(
    *,
    training_post_samples: Mapping[str, Any],
    rollout_pre_samples: Mapping[str, Any],
    rollout_post_samples: Mapping[str, Any],
    rollout_probs_diff: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """Elementwise verification on O(1)-memory sampled slices (<=64 elems/layer, zero full-model clone).

    Asserts ``mismatched_elements == 0`` and ``changed_elements > 0``, returning COUNTS ONLY.
    """
    import torch

    checked_tensors = 0
    changed_tensors = 0
    checked_elements = 0
    mismatched_elements = 0
    changed_elements = 0

    for name in sorted(rollout_post_samples.keys()):
        if name not in training_post_samples or name not in rollout_pre_samples:
            raise WeightSyncVerificationError(
                "missing_sync_probe_tensor",
                f"Missing sampled tensor {name!r} during post-sync rollout loaded-weight check.",
                details={"missing_tensor": name},
            )
        r_post = rollout_post_samples[name].detach().reshape(-1).to(device="cpu")
        r_pre = rollout_pre_samples[name].detach().reshape(-1).to(device="cpu")
        t_post = training_post_samples[name].detach().reshape(-1).to(device="cpu", dtype=r_post.dtype)
        if int(r_post.numel()) == 0 or r_post.shape != t_post.shape or r_post.shape != r_pre.shape:
            raise WeightSyncVerificationError(
                "sync_probe_shape_mismatch",
                f"Sampled slice shape mismatch for {name!r}: r_post={tuple(r_post.shape)}, "
                f"r_pre={tuple(r_pre.shape)}, t_post={tuple(t_post.shape)}",
            )
        if not (bool(torch.isfinite(r_post).all().item()) and bool(torch.isfinite(t_post).all().item())):
            raise WeightSyncVerificationError(
                "nonfinite_synced_weights", f"Non-finite synced weight detected in sampled slice {name!r}."
            )
        checked_tensors += 1
        checked_elements += int(r_post.numel())
        mismatches = int((r_post != t_post).sum().item())
        changes = int((r_post != r_pre).sum().item())
        mismatched_elements += mismatches
        changed_elements += changes
        if changes > 0:
            changed_tensors += 1

    if checked_elements == 0:
        raise WeightSyncVerificationError("empty_sync_probe", "Zero elements checked during rollout weight sync probe.")
    if mismatched_elements > 0:
        raise WeightSyncVerificationError(
            "weight_sync_mismatch",
            f"Rollout loaded weights mismatched training weights: {mismatched_elements}/{checked_elements} elements.",
            details={
                "checked_tensors": checked_tensors,
                "checked_elements": checked_elements,
                "mismatched_elements": mismatched_elements,
                "changed_elements": changed_elements,
            },
        )
    if changed_elements == 0:
        raise WeightSyncVerificationError(
            "weight_sync_zero_change",
            f"Rollout loaded weights had 0 changed elements out of {checked_elements} checked elements.",
            details={
                "checked_tensors": checked_tensors,
                "checked_elements": checked_elements,
                "mismatched_elements": mismatched_elements,
                "changed_elements": changed_elements,
            },
        )

    out: dict[str, Any] = {
        "checked_tensors": checked_tensors,
        "changed_tensors": changed_tensors,
        "checked_elements": checked_elements,
        "mismatched_elements": mismatched_elements,
        "changed_elements": changed_elements,
        "loaded_verified": True,
        "sampled_only_no_full_clone": True,
        "raw_weight_values_exported": False,
    }
    if rollout_probs_diff is not None:
        out["rollout_probs_diff_auxiliary"] = {
            k: float(v) for k, v in rollout_probs_diff.items() if math.isfinite(float(v))
        }
    return out


def select_sync_probe_coordinates(
    pre_weights_by_name: Mapping[str, Any],
    post_weights_by_name: Mapping[str, Any],
    *,
    rollout_dtype: Any = None,
    max_coords_per_tensor: int = MAX_SYNC_PROBE_COORDS_PER_TENSOR,
    max_scan_window: int = 4096,
) -> dict[str, list[int]]:
    """Select deterministic flat coordinates (<=64/layer) for post-sync rollout verification.

    Scans at most a bounded prefix window (``max_scan_window``) per tensor — NEVER clones
    or casts full 27B tensors — prioritizing coordinates that crossed a ``rollout_dtype`` ULP.
    """
    import torch

    dtype = rollout_dtype if rollout_dtype is not None else torch.bfloat16
    cap = max(1, min(int(max_coords_per_tensor), MAX_SYNC_PROBE_COORDS_PER_TENSOR))
    coords: dict[str, list[int]] = {}
    for name in sorted(post_weights_by_name.keys()):
        if name not in pre_weights_by_name:
            continue
        b_flat = pre_weights_by_name[name].detach().reshape(-1)
        a_flat = post_weights_by_name[name].detach().reshape(-1)
        n = min(int(b_flat.numel()), int(a_flat.numel()), int(max_scan_window))
        if n == 0:
            continue
        before = b_flat[:n].to(device="cpu", dtype=dtype)
        after = a_flat[:n].to(device="cpu", dtype=dtype)
        changed_idx = torch.nonzero(before != after, as_tuple=False).reshape(-1).tolist()
        picked = list(changed_idx[:cap])
        if len(picked) < min(cap, n):
            picked_set = set(picked)
            for i in range(n):
                if i not in picked_set:
                    picked.append(i)
                    picked_set.add(i)
                    if len(picked) >= min(cap, n):
                        break
        coords[name] = sorted(picked)
    return coords


def verify_rollout_loaded_weights(
    *,
    training_weights_post: Mapping[str, Any],
    rollout_loaded_weights_pre: Mapping[str, Any],
    rollout_loaded_weights_post: Mapping[str, Any],
    probe_coords: Mapping[str, Sequence[int]],
    rollout_probs_diff: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """Compare rollout-side ACTUAL loaded weights vs training weights cast to the exact same dtype.

    Hard acceptance rules (Inbox #34):
      - ``mismatched_elements == 0``
      - ``changed_elements > 0`` (relative to pre-sync rollout loaded weights)
      - Report COUNTS ONLY (strictly ZERO weight values exported!).
      - ``rollout_probs_diff`` is auxiliary only and NEVER substitutes for elementwise verification.
    """
    import torch

    checked_tensors = 0
    changed_tensors = 0
    checked_elements = 0
    mismatched_elements = 0
    changed_elements = 0

    for name, idxs in sorted(probe_coords.items()):
        if not idxs:
            continue
        if name not in training_weights_post or name not in rollout_loaded_weights_post or name not in rollout_loaded_weights_pre:
            raise WeightSyncVerificationError(
                "missing_sync_probe_tensor",
                f"Missing tensor {name!r} during post-sync rollout loaded-weight check.",
                details={"missing_tensor": name},
            )
        r_post_full = rollout_loaded_weights_post[name].detach().reshape(-1).to(device="cpu")
        r_pre_full = rollout_loaded_weights_pre[name].detach().reshape(-1).to(device="cpu")
        t_post_full = training_weights_post[name].detach().reshape(-1).to(device="cpu", dtype=r_post_full.dtype)

        idx_t = torch.tensor(list(idxs), dtype=torch.long)
        r_post = r_post_full[idx_t]
        r_pre = r_pre_full[idx_t]
        t_post = t_post_full[idx_t]

        if not (bool(torch.isfinite(r_post).all().item()) and bool(torch.isfinite(t_post).all().item())):
            raise WeightSyncVerificationError(
                "nonfinite_synced_weights", f"Non-finite synced weight detected in tensor {name!r}."
            )

        checked_tensors += 1
        checked_elements += int(idx_t.numel())
        mismatches = int((r_post != t_post).sum().item())
        changes = int((r_post != r_pre).sum().item())
        mismatched_elements += mismatches
        changed_elements += changes
        if changes > 0:
            changed_tensors += 1

    if checked_elements == 0:
        raise WeightSyncVerificationError("empty_sync_probe", "Zero elements checked during rollout weight sync probe.")
    if mismatched_elements > 0:
        raise WeightSyncVerificationError(
            "weight_sync_mismatch",
            f"Rollout loaded weights mismatched training weights: {mismatched_elements}/{checked_elements} elements.",
            details={
                "checked_tensors": checked_tensors,
                "checked_elements": checked_elements,
                "mismatched_elements": mismatched_elements,
                "changed_elements": changed_elements,
            },
        )
    if changed_elements == 0:
        raise WeightSyncVerificationError(
            "weight_sync_zero_change",
            f"Rollout loaded weights had 0 changed elements out of {checked_elements} checked elements.",
            details={
                "checked_tensors": checked_tensors,
                "checked_elements": checked_elements,
                "mismatched_elements": mismatched_elements,
                "changed_elements": changed_elements,
            },
        )

    out: dict[str, Any] = {
        "checked_tensors": checked_tensors,
        "changed_tensors": changed_tensors,
        "checked_elements": checked_elements,
        "mismatched_elements": mismatched_elements,
        "changed_elements": changed_elements,
        "loaded_verified": True,
        "raw_weight_values_exported": False,
    }
    if rollout_probs_diff is not None:
        out["rollout_probs_diff_auxiliary"] = {
            k: float(v) for k, v in rollout_probs_diff.items() if math.isfinite(float(v))
        }
    return out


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
