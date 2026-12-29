"""Sampled proof that rollout workers hold the weights the optimizer just produced.

Name and layout rules follow upstream vLLM v0.19.1:
  * prefixes: ``Qwen3VLForConditionalGeneration.hf_to_vllm_mapper`` (inherited by Qwen3.5)
  * ``o_proj`` / ``down_proj`` / ``linear_attn.out_proj`` are RowParallelLinear (split on dim 1)
  * ``gate_proj`` + ``up_proj`` are fused into ``gate_up_proj`` (MergedColumnParallelLinear, split on dim 0)

Why two kinds of tensor: at lr=1e-6 a step moves a weight by about 1e-6, and a bf16 tick at |w|~1 is 2**-7.
Norm weights therefore practically never change in bf16 and only prove "no mismatch". Linear weights with
|w| below about 2**-11 do cross ticks, so "something really changed" is proven there and nowhere else.

Only counts ever leave this module's public results. At most 64 values per tensor cross a process boundary.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .constants import (
    MAX_SYNC_PROBE_COORDS_PER_TENSOR,
    SYNC_PROBE_LINEAR_TENSORS,
    SYNC_PROBE_NORM_TENSORS,
    SYNC_PROBE_WINDOW_PER_TENSOR,
)
from .verification_probes import WeightSyncVerificationError

HF_TO_ROLLOUT_PREFIXES = (
    ("model.visual.", "visual."),
    ("lm_head.", "language_model.lm_head."),
    ("model.language_model.", "language_model.model."),
)
# HF leaf -> (rollout leaf, shard position inside the fused rows)
FUSED_ROLLOUT_LEAVES = {
    ".self_attn.q_proj.": (".self_attn.qkv_proj.", 0),
    ".self_attn.k_proj.": (".self_attn.qkv_proj.", 1),
    ".self_attn.v_proj.": (".self_attn.qkv_proj.", 2),
    ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
    ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
    ".linear_attn.in_proj_b.": (".linear_attn.in_proj_ba.", 0),
    ".linear_attn.in_proj_a.": (".linear_attn.in_proj_ba.", 1),
    ".linear_attn.in_proj_qkv.": (".linear_attn.in_proj_qkvz.", 0),
    ".linear_attn.in_proj_z.": (".linear_attn.in_proj_qkvz.", 1),
}
NORM_SUFFIXES = (".input_layernorm.weight", ".post_attention_layernorm.weight")
ROW_PARALLEL_SUFFIXES = (".mlp.down_proj.weight", ".self_attn.o_proj.weight", ".linear_attn.out_proj.weight")
GATE_SUFFIX = ".mlp.gate_proj.weight"
MIN_NAME_HIT_RATE = 0.99


# --------------------------------------------------------------------------- names

def hf_to_rollout_name(hf_name: str, *, fuse: bool = True) -> str:
    """HF / FSDP2 training name -> vLLM parameter name."""
    name = str(hf_name)
    for hf_prefix, vllm_prefix in HF_TO_ROLLOUT_PREFIXES:
        if name.startswith(hf_prefix):
            name = vllm_prefix + name[len(hf_prefix):]
            break
    else:
        raise WeightSyncVerificationError("unmapped_training_name", f"No vLLM prefix rule for {hf_name!r}")
    if fuse and name.startswith("language_model.model."):
        for leaf, (fused, _pos) in FUSED_ROLLOUT_LEAVES.items():
            if leaf in name:
                return name.replace(leaf, fused)
    return name


def rollout_to_hf_names(rollout_name: str) -> list[str]:
    """vLLM parameter name -> every HF name stored in it (more than one for fused projections)."""
    name = str(rollout_name)
    for hf_prefix, vllm_prefix in HF_TO_ROLLOUT_PREFIXES:
        if name.startswith(vllm_prefix):
            hf = hf_prefix + name[len(vllm_prefix):]
            break
    else:
        raise WeightSyncVerificationError("unmapped_rollout_name", f"No HF prefix rule for {rollout_name!r}")
    if hf.startswith("model.language_model."):
        parts = sorted((pos, leaf) for leaf, (fused, pos) in FUSED_ROLLOUT_LEAVES.items() if fused in hf)
        if parts:
            fused = FUSED_ROLLOUT_LEAVES[parts[0][1]][0]
            return [hf.replace(fused, leaf) for _pos, leaf in parts]
    return [hf]


def language_name_hit_rate(hf_names: Sequence[str], rollout_names: Sequence[str]) -> dict[str, Any]:
    """Share of HF language-model names that exist on the rollout side after mapping."""
    present = set(rollout_names)
    lang = [n for n in hf_names if n.startswith(("model.language_model.", "lm_head."))]
    missed = [n for n in lang if hf_to_rollout_name(n) not in present]
    total = len(lang)
    return {
        "language_names": total,
        "hits": total - len(missed),
        "hit_rate": (total - len(missed)) / total if total else 0.0,
        "first_misses": missed[:5],
    }


# --------------------------------------------------------------------------- plan

def _evenly_spaced(items: Sequence[Any], count: int) -> list[Any]:
    n = len(items)
    if n <= count:
        return list(items)
    if count == 1:
        return [items[n // 2]]
    return [items[round(i * (n - 1) / (count - 1))] for i in range(count)]


def _layer_index(name: str) -> int:
    return int(name.split(".layers.", 1)[1].split(".", 1)[0])


def _pick(names: Sequence[str], suffixes: Sequence[str], count: int) -> list[str]:
    hits = sorted((n for n in names if n.startswith("model.language_model.") and n.endswith(tuple(suffixes))),
                  key=lambda n: (_layer_index(n), n))
    return _evenly_spaced(hits, count)


def _window(rows: int, cols: int, tp: int, split: str, size: int) -> list[int]:
    """Flat HF indices, the same number for every TP rank, spread over that rank's whole region."""
    per_rank = max(1, size // tp)
    out: list[int] = []
    for rank in range(tp):
        if split == "row":
            r0, r1, c0, c1 = 0, rows, rank * cols // tp, (rank + 1) * cols // tp
        else:
            r0, r1, c0, c1 = rank * rows // tp, (rank + 1) * rows // tp, 0, cols
        n_r, n_c = r1 - r0, c1 - c0
        region = n_r * n_c
        take = min(per_rank, region)
        for i in range(take):
            pos = (i * region) // take
            # Shift the column with the row so that the picks do not all fall into one column.
            r = pos // n_c
            c = (pos % n_c + 7 * i) % n_c
            out.append((r0 + r) * cols + c0 + c)
    return sorted(set(out))


def build_probe_plan(
    training_shapes: Mapping[str, Sequence[int]],
    rollout_shapes_by_rank: Sequence[Mapping[str, Sequence[int]]],
    *,
    num_norm: int = SYNC_PROBE_NORM_TENSORS,
    num_linear: int = SYNC_PROBE_LINEAR_TENSORS,
    window: int = SYNC_PROBE_WINDOW_PER_TENSOR,
) -> dict[str, Any]:
    """Choose probe tensors and stop at once if training and rollout names or shapes do not line up."""
    tp = len(rollout_shapes_by_rank)
    if tp <= 0:
        raise WeightSyncVerificationError("empty_rollout_metadata", "No rollout TP rank returned metadata")
    names = list(training_shapes)
    coverage = [language_name_hit_rate(names, list(m)) for m in rollout_shapes_by_rank]
    worst = min(coverage, key=lambda c: c["hit_rate"])
    if worst["language_names"] == 0 or worst["hit_rate"] < MIN_NAME_HIT_RATE:
        raise WeightSyncVerificationError(
            "probe_name_mapping_miss",
            f"Only {worst['hits']}/{worst['language_names']} training names exist on the rollout side "
            f"after mapping (need >= {MIN_NAME_HIT_RATE:.0%}); first misses: {worst['first_misses']}",
            details=worst,
        )

    norms = _pick(names, NORM_SUFFIXES, num_norm)
    # One fused column-parallel tensor plus row-parallel ones covers both split directions.
    linears = _pick(names, (GATE_SUFFIX,), 1) + _pick(names, ROW_PARALLEL_SUFFIXES, max(1, num_linear - 1))
    if not norms or len(linears) < 2:
        raise WeightSyncVerificationError(
            "probe_tensor_selection_empty",
            f"Need norm and linear probe tensors, got norm={len(norms)}, linear={len(linears)}",
        )

    tensors: list[dict[str, Any]] = []
    for hf_name in [*norms, *linears]:
        shape = [int(d) for d in training_shapes[hf_name]]
        rollout_name = hf_to_rollout_name(hf_name)
        if hf_name in norms:
            split, expected = "replicated", shape
            coords = _evenly_spaced(list(range(shape[0])), MAX_SYNC_PROBE_COORDS_PER_TENSOR)
            entry_extra: dict[str, Any] = {"kind": "norm"}
        else:
            rows, cols = shape
            if hf_name.endswith(GATE_SUFFIX):
                up = [int(d) for d in training_shapes[hf_name.replace("gate_proj", "up_proj")]]
                split, expected = "col", [(rows + up[0]) // tp, cols]
                divisible = rows % tp == 0 and up[0] % tp == 0
            else:
                split, expected = "row", [rows, cols // tp]
                divisible = cols % tp == 0
            if not divisible:
                raise WeightSyncVerificationError(
                    "probe_shape_not_divisible", f"{hf_name} {shape} cannot be split over TP={tp}")
            coords = _window(rows, cols, tp, split, window)
            entry_extra = {"kind": "linear"}
        for rank, meta in enumerate(rollout_shapes_by_rank):
            got = [int(d) for d in meta.get(rollout_name, ())]
            if got != expected:
                raise WeightSyncVerificationError(
                    "probe_shape_mismatch",
                    f"TP rank {rank}: {rollout_name} has shape {got}, expected {expected} for {hf_name} {shape}",
                )
        tensors.append({"hf_name": hf_name, "rollout_name": rollout_name, "hf_shape": shape,
                        "split": split, "coords": [int(c) for c in coords], **entry_extra})
    return {"tp": tp, "tensors": tensors, "name_coverage": worst}


def owner_and_local_index(entry: Mapping[str, Any], coord: int, tp: int) -> tuple[Optional[int], int]:
    """Global flat HF index -> (owning TP rank or None if replicated, flat index in that rank's tensor)."""
    if entry["split"] == "replicated":
        return None, int(coord)
    rows, cols = entry["hf_shape"]
    r, c = divmod(int(coord), cols)
    if entry["split"] == "row":
        width = cols // tp
        return c // width, r * width + c % width
    height = rows // tp  # gate_proj occupies the first rows of each rank's fused tensor
    return r // height, (r % height) * cols + c


def rank_view(plan: Mapping[str, Any], rank: int) -> dict[str, dict[str, list[int]]]:
    """What one TP rank has to read: ``{rollout_name: {"coords": global, "local": local}}``."""
    tp = int(plan["tp"])
    out: dict[str, dict[str, list[int]]] = {}
    for entry in plan["tensors"]:
        coords, local = [], []
        for coord in entry["coords"]:
            owner, idx = owner_and_local_index(entry, coord, tp)
            if owner is None or owner == rank:
                coords.append(int(coord))
                local.append(int(idx))
        out[entry["rollout_name"]] = {"coords": coords, "local": local}
    return out


def narrow_plan(plan: Mapping[str, Any], selected: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """Same tensors, but only the <=64 selected coordinates per tensor."""
    tensors = []
    for entry in plan["tensors"]:
        coords = [int(c) for c in selected[entry["hf_name"]]]
        if len(coords) > MAX_SYNC_PROBE_COORDS_PER_TENSOR:
            raise ValueError(f"refusing {len(coords)} coordinates for {entry['hf_name']}")
        tensors.append({**entry, "coords": coords})
    return {"tp": plan["tp"], "tensors": tensors}


# --------------------------------------------------------------------------- tensor access

def take_flat(tensor: Any, indices: Sequence[int]) -> Any:
    """Copy only the requested elements to CPU (never clones the whole tensor)."""
    import torch

    flat = tensor.detach().reshape(-1)
    idx = torch.tensor(list(indices), dtype=torch.long, device=flat.device)
    return flat.index_select(0, idx).to("cpu").contiguous()


def full_training_tensor(param: Any) -> Any:
    """Gather one FSDP2 parameter exactly as veRL's weight sync does.

    Under CPUOffloadPolicy the local shard sits on the CPU while the mesh is CUDA, so it must be moved
    before ``full_tensor()`` (veRL ``fsdp_workers.py`` rollout_mode). All ranks must call this together.
    """
    import torch

    p = param.detach()
    if not hasattr(p, "full_tensor"):
        return p
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    return p.to(device, non_blocking=True).full_tensor()


def to_bf16(t: Any) -> Any:
    import torch

    return t.to(device="cpu", dtype=torch.bfloat16)


def encode(t: Any) -> str:
    import torch

    return t.contiguous().view(torch.uint8).numpy().tobytes().hex() if t.numel() else ""


def decode_bf16(raw_hex: str) -> Any:
    import torch

    raw = bytearray.fromhex(raw_hex)
    if not raw:
        return torch.empty(0, dtype=torch.bfloat16)
    return torch.frombuffer(raw, dtype=torch.uint8).view(torch.bfloat16).clone()


def read_training_window(named_parameters: Mapping[str, Any], plan: Mapping[str, Any]) -> dict[str, Any]:
    """bf16 view of the planned coordinates on the training side (one tensor gathered at a time)."""
    out: dict[str, Any] = {}
    for entry in plan["tensors"]:
        param = named_parameters.get(entry["hf_name"])
        if param is None:
            raise WeightSyncVerificationError("missing_training_probe_tensor", f"Missing {entry['hf_name']!r}")
        full = full_training_tensor(param)
        out[entry["hf_name"]] = to_bf16(take_flat(full, entry["coords"]))
        del full
    return out


def select_crossed_coords(
    plan: Mapping[str, Any],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    cap: int = MAX_SYNC_PROBE_COORDS_PER_TENSOR,
) -> dict[str, Any]:
    """Pick <=64 coordinates per tensor: for linear layers those whose bf16 value changed, spread over TP ranks."""
    import torch

    tp = int(plan["tp"])
    selected: dict[str, list[int]] = {}
    values: dict[str, dict[str, str]] = {}
    crossed_in_window = 0
    for entry in plan["tensors"]:
        name, coords = entry["hf_name"], entry["coords"]
        changed = torch.nonzero(before[name] != after[name]).reshape(-1).tolist()
        if entry["kind"] == "norm":
            picks = list(range(len(coords)))[:cap]
        else:
            crossed_in_window += len(changed)
            by_rank: dict[int, list[int]] = {}
            for i in changed:
                by_rank.setdefault(int(owner_and_local_index(entry, coords[i], tp)[0]), []).append(i)
            picks = []
            while len(picks) < cap and any(by_rank.values()):
                for rank in sorted(by_rank):
                    if by_rank[rank] and len(picks) < cap:
                        picks.append(by_rank[rank].pop(0))
            # A few unchanged coordinates still check for mismatches.
            changed_set = set(changed)
            for i in _evenly_spaced([j for j in range(len(coords)) if j not in changed_set], 16):
                if len(picks) < cap:
                    picks.append(i)
        picks = sorted(set(picks))
        idx = torch.tensor(picks, dtype=torch.long)
        selected[name] = [coords[i] for i in picks]
        values[name] = {"before": encode(before[name][idx]), "after": encode(after[name][idx])}
    return {"selected": selected, "values": values, "linear_crossed_in_window": crossed_in_window}


# --------------------------------------------------------------------------- verdict

def compare_with_rollout(
    plan: Mapping[str, Any],
    training_values: Mapping[str, Any],
    rollout_by_rank: Sequence[Mapping[str, Any]],
    *,
    phase: str,
) -> dict[str, dict[str, Any]]:
    """Per tensor ``{coord: rollout value differs from training}`` counts, checking every TP rank."""
    tp = int(plan["tp"])
    if len(rollout_by_rank) != tp:
        raise WeightSyncVerificationError(
            "missing_tp_rank_reply", f"{phase}: got {len(rollout_by_rank)} rank replies, expected {tp}")
    out: dict[str, dict[str, Any]] = {}
    for entry in plan["tensors"]:
        coords = entry["coords"]
        train = training_values[entry["hf_name"]]
        position = {c: i for i, c in enumerate(coords)}
        checked = mismatched = 0
        for rank in range(tp):
            reply = rollout_by_rank[rank]
            if int(reply["rank"]) != rank:
                raise WeightSyncVerificationError("tp_rank_order", f"{phase}: reply {rank} came from {reply['rank']}")
            want = rank_view({"tp": tp, "tensors": [entry]}, rank)[entry["rollout_name"]]["coords"]
            got = decode_bf16(reply["values"].get(entry["rollout_name"], ""))
            if int(got.numel()) != len(want):
                raise WeightSyncVerificationError(
                    "missing_sync_probe_tensor",
                    f"{phase}: rank {rank} returned {int(got.numel())}/{len(want)} values for {entry['rollout_name']}")
            if want:
                expected = train[[position[c] for c in want]]
                mismatched += int((got != expected).sum().item())
                checked += len(want)
        if checked == 0:
            raise WeightSyncVerificationError("empty_sync_probe", f"{phase}: nothing checked for {entry['hf_name']}")
        out[entry["hf_name"]] = {"kind": entry["kind"], "checked": checked, "mismatched": mismatched}
    return out


def verify_weight_sync(
    plan: Mapping[str, Any],
    selection: Mapping[str, Any],
    rollout_pre: Sequence[Mapping[str, Any]],
    rollout_post: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Counts-only verdict for one weight sync.

    ``mismatched != 0`` is a framework failure. If no linear coordinate crossed a bf16 tick there is simply no
    evidence of change: ``loaded_verified`` stays False without blaming the framework.
    """
    before = {k: decode_bf16(v["before"]) for k, v in selection["values"].items()}
    after = {k: decode_bf16(v["after"]) for k, v in selection["values"].items()}
    small = narrow_plan(plan, selection["selected"])
    pre = compare_with_rollout(small, before, rollout_pre, phase="pre_sync")
    post = compare_with_rollout(small, after, rollout_post, phase="post_sync")

    def _sum(res: Mapping[str, Mapping[str, Any]], key: str, kind: Optional[str] = None) -> int:
        return sum(int(v[key]) for v in res.values() if kind is None or v["kind"] == kind)

    changed_linear = 0
    changed_tensors = 0
    for entry in small["tensors"]:
        if entry["kind"] == "linear":
            c = int((before[entry["hf_name"]] != after[entry["hf_name"]]).sum().item())
            changed_linear += c
            changed_tensors += int(c > 0)
    result = {
        "checked_tensors": len(small["tensors"]),
        "checked_elements": _sum(post, "checked"),
        "norm_checked_elements": _sum(post, "checked", "norm"),
        "linear_checked_elements": _sum(post, "checked", "linear"),
        "mismatched_elements": _sum(post, "mismatched"),
        "pre_sync_mismatched_elements": _sum(pre, "mismatched"),
        "changed_elements": changed_linear,
        "changed_linear_tensors": changed_tensors,
        "linear_crossed_in_window": int(selection["linear_crossed_in_window"]),
        "tp_ranks_checked": len(rollout_post),
        "raw_weight_values_exported": False,
    }
    if result["pre_sync_mismatched_elements"]:
        raise WeightSyncVerificationError(
            "pre_sync_mismatch", "Rollout weights already differed from training weights before the update",
            details=result)
    if result["mismatched_elements"]:
        raise WeightSyncVerificationError(
            "weight_sync_mismatch",
            f"{result['mismatched_elements']}/{result['checked_elements']} sampled values differ after sync",
            details=result)
    # Rollout equals training both before and after, so training-side changes are rollout-side changes.
    result["loaded_verified"] = changed_linear > 0
    result["evidence"] = "verified" if changed_linear > 0 else "not_verified_no_bf16_crossing"
    return result
