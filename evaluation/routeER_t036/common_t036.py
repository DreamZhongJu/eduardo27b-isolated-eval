"""T-036 (route E-R, step 1): shared helpers.

Weight-delta spectrum, bf16 rounding diagnostics, LoRA factorization (B = U_r S_r^1/2,
A = S_r^1/2 V_r^T), PEFT-format adapter I/O, merge, KL fidelity, and the T-035
slowdown guard.  Everything here is pure torch/safetensors so it can be unit-tested on
cu04 with random small matrices.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

RANKS: Tuple[int, ...] = (8, 32, 128, 512)

# Qwen/Qwen3.5-4B @ 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a, HF LFS sha256 (hf-mirror public API,
# fetched from cu04 2026-11-29).  T-017 verified /data/models/Qwen3.5-4B against this commit.
BASE_SHARD_SHA256: Dict[str, str] = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
# Value in 组织/结果/T-017_收尾.md; the machine-written export_step100_sha256.txt on Pro 5000 is authoritative.
AGROUP_MODEL_SHA256_REPORTED = "35435951b689199681a59cc9667cda29e75025f575cd8758bb8320e2f11d88e8"

PRO5000_BASE = Path("/data/users/zhujie/bzhang/a_group_pro5000")
BASE_MODEL_DIR = Path("/data/models/Qwen3.5-4B")
AGROUP_RUN_REL = Path("runs/stage3_formal_20261121_144311")
AGROUP_EXPORT_REL = AGROUP_RUN_REL / "exports/step_100"
AGROUP_SHA_REL = AGROUP_RUN_REL / "export_step100_sha256.txt"

LORA_TARGET_LEAVES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    "gate_proj", "up_proj", "down_proj",
)
LINEAR_ATTN_LEAVES: Tuple[str, ...] = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")

_TYPE_PATTERNS = (
    (re.compile(r"^lm\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"), "attn.{0}"),
    (re.compile(r"^lm\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.weight$"), "linear_attn.{0}"),
    (re.compile(r"^lm\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"), "mlp.{0}"),
)
_PREFIXES = (
    ("model.language_model.", "lm."),
    ("language_model.model.", "lm."),
    ("language_model.", "lm."),
    ("model.visual.", "visual."),
    ("visual.", "visual."),
    ("model.mtp.", "mtp."),
    ("mtp.", "mtp."),
    ("model.", "lm."),
)


# ----------------------------------------------------------------------------- naming

def canonical_name(key: str) -> str:
    """Map HF / veRL-export key spellings onto one namespace (lm.*, visual.*, mtp.*, lm_head.weight)."""
    if key.endswith("lm_head.weight"):
        return "lm_head.weight"
    for pre, rep in _PREFIXES:
        if key.startswith(pre):
            return rep + key[len(pre):]
    return key


def module_type(canon: str, ndim: int) -> str:
    if ndim != 2:
        last = canon.rsplit(".", 2)
        if canon.endswith(".bias"):
            return "non_matrix.bias"
        if len(last) >= 2 and "norm" in last[-2]:
            return "non_matrix.norm"
        return "non_matrix.other"
    if canon == "lm.embed_tokens.weight":
        return "embed_tokens"
    if canon == "lm_head.weight":
        return "lm_head"
    for pat, fmt in _TYPE_PATTERNS:
        m = pat.match(canon)
        if m:
            return fmt.format(m.group(1))
    if canon.startswith("visual."):
        return "visual.matrix"
    if canon.startswith("mtp."):
        return "mtp.matrix"
    return "other_matrix"


def is_lora_target(mtype: str) -> bool:
    return mtype.startswith(("attn.", "linear_attn.", "mlp."))


def module_path_of(key: str) -> str:
    """HF module path for a weight key (drops the trailing '.weight')."""
    if not key.endswith(".weight"):
        raise ValueError(f"not a weight key: {key}")
    return key[: -len(".weight")]


# ----------------------------------------------------------------------------- files

def sha256_file(path: Path, bufsize: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_manifest(path: Path) -> Dict[str, str]:
    """`sha256sum`-style manifest -> {basename: digest}.  Same rules as T-033 common.py."""
    out: Dict[str, str] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise RuntimeError(f"invalid sha256 entry in {path}: {raw[:80]}")
        out[Path(parts[-1].lstrip("*")).name] = digest
    if not out:
        raise RuntimeError(f"empty sha256 manifest: {path}")
    return out


def write_sha256_manifest(model_dir: Path, out_file: Path) -> Dict[str, str]:
    files = sorted(p for p in Path(model_dir).iterdir() if p.is_file())
    sums = {p.name: sha256_file(p) for p in files}
    Path(out_file).write_text("".join(f"{d}  {n}\n" for n, d in sums.items()), encoding="utf-8")
    return sums


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def safetensors_key_map(model_dir: Path) -> Dict[str, Path]:
    """key -> shard file for every *.safetensors in model_dir."""
    from safetensors import safe_open

    out: Dict[str, Path] = {}
    shards = sorted(Path(model_dir).glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"no safetensors in {model_dir}")
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for k in f.keys():
                if k in out:
                    raise RuntimeError(f"duplicate key {k} in {shard} and {out[k]}")
                out[k] = shard
    return out


class TensorReader:
    """Lazy tensor access over several shards, keeping file handles open."""

    def __init__(self, key_map: Dict[str, Path]):
        from safetensors import safe_open

        self.key_map = key_map
        self._handles = {p: safe_open(str(p), framework="pt") for p in sorted(set(key_map.values()))}

    def get(self, key: str) -> torch.Tensor:
        return self._handles[self.key_map[key]].get_tensor(key)

    def dtype_of(self, key: str) -> str:
        sl = self._handles[self.key_map[key]].get_slice(key)
        return str(sl.get_dtype())

    def shape_of(self, key: str) -> List[int]:
        return list(self._handles[self.key_map[key]].get_slice(key).get_shape())


_FSDP_WRAPPER_PARTS = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.")


def clean_fsdp_key(key: str) -> str:
    for part in _FSDP_WRAPPER_PARTS:
        key = key.replace(part, "")
    return key


def _local_and_dim(t: Any) -> Tuple[torch.Tensor, Optional[int], Optional[List[int]], Optional[List[int]]]:
    """(local tensor, shard dim or None for replicate, global shape, local offsets) for one rank's value.

    DTensor (FSDP2 / FSDP1 with a device mesh): placements give Shard(dim) or Replicate.
    ShardedTensor (FSDP1 without a mesh): the single local shard carries its offsets.
    Plain tensor: treated like veRL's model_merger does, i.e. concatenated on dim 0.
    """
    if hasattr(t, "placements") and hasattr(t, "_local_tensor"):
        p = t.placements[-1]
        dim = getattr(p, "dim", None)
        if dim is None and "Replicate" not in type(p).__name__:
            raise RuntimeError(f"unsupported placement {p!r}")
        return t._local_tensor, dim, list(t.shape), None
    if hasattr(t, "local_shards"):
        shards = t.local_shards()
        if len(shards) != 1:
            raise RuntimeError(f"{len(shards)} local shards per rank")
        return shards[0].tensor, None, list(t.size()), list(shards[0].metadata.shard_offsets)
    return t, 0, None, None


class FSDPShardReader:
    """Reassembles full fp32 tensors from veRL FSDP `model_world_size_W_rank_R.pt` files without
    casting (veRL's model_merger casts to bf16 on merge; this is the fp32 counterpart)."""

    @staticmethod
    def check_shard_set(actor_dir: Path) -> List[Path]:
        """The model shard files, ranks 0..W-1 of one world size W; raises if any is missing."""
        actor_dir = Path(actor_dir)
        files = sorted(actor_dir.glob("model_world_size_*_rank_*.pt"),
                       key=lambda p: int(re.search(r"_rank_(\d+)\.pt$", p.name).group(1)))
        if not files:
            raise RuntimeError(f"no FSDP model shards in {actor_dir}")
        ws = {int(re.search(r"model_world_size_(\d+)_rank_", p.name).group(1)) for p in files}
        ranks = [int(re.search(r"_rank_(\d+)\.pt$", p.name).group(1)) for p in files]
        if len(ws) != 1 or ranks != list(range(ws.pop())):
            raise RuntimeError(f"incomplete FSDP shard set in {actor_dir}: {[p.name for p in files]}")
        return files

    def __init__(self, actor_dir: Path):
        files = self.check_shard_set(actor_dir)
        self.files = files
        self.states = []
        for p in files:
            try:
                sd = torch.load(str(p), map_location="cpu", weights_only=False, mmap=True)
            except (RuntimeError, TypeError):
                sd = torch.load(str(p), map_location="cpu", weights_only=False)
            self.states.append(sd)
        k0 = set(self.states[0])
        for sd in self.states[1:]:
            if set(sd) != k0:
                raise RuntimeError("ranks disagree on state-dict keys")
        self.key_map = {clean_fsdp_key(k): k for k in self.states[0]}

    def keys(self) -> List[str]:
        return sorted(self.key_map)

    def get(self, key: str) -> torch.Tensor:
        raw = self.key_map[key]
        parts = [_local_and_dim(sd[raw]) for sd in self.states]
        local0, dim, gshape, off0 = parts[0]
        if off0 is not None:  # ShardedTensor: place each shard by offset
            full = torch.empty(gshape, dtype=local0.dtype)
            for loc, _, _, off in parts:
                idx = tuple(slice(o, o + s) for o, s in zip(off, loc.shape))
                full[idx] = loc
            return full
        if dim is None:
            return local0.clone()
        full = torch.cat([p[0] for p in parts], dim=dim)
        if gshape is not None and list(full.shape) != gshape:
            raise RuntimeError(f"{key}: merged shape {list(full.shape)} != global {gshape}")
        return full


# ----------------------------------------------------------------------------- spectrum

def squared_singular_values(delta: torch.Tensor, chunk_rows: int = 16384) -> Tuple[torch.Tensor, float]:
    """sigma_i^2 (descending, float64) via the Gram matrix of the short side, and exact ||delta||_F^2.

    The Gram matrix is accumulated in float64 chunk by chunk, so the 248320 x 2560 embedding
    never needs a full float64 copy.
    """
    d = delta
    if d.dim() != 2:
        raise ValueError("delta must be 2-D")
    if d.shape[0] < d.shape[1]:
        d = d.t()
    n = d.shape[1]
    gram = torch.zeros((n, n), dtype=torch.float64)
    fro2 = 0.0
    for s in range(0, d.shape[0], chunk_rows):
        c = d[s : s + chunk_rows].to(torch.float64)
        gram.addmm_(c.t(), c)
        fro2 += float((c * c).sum())
    ev = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0.0)
    return ev, fro2


def energy_profile(ev: torch.Tensor, ranks: Sequence[int] = RANKS) -> Dict[str, Optional[float]]:
    """Share of sum sigma^2 kept by the top-r singular values, plus ranks for 90% / 99%."""
    total = float(ev.sum())
    out: Dict[str, Optional[float]] = {}
    if total <= 0.0:
        for r in ranks:
            out[f"energy_r{r}"] = None
        out["rank90"] = None
        out["rank99"] = None
        return out
    cs = torch.cumsum(ev, 0) / total
    k = ev.numel()
    for r in ranks:
        out[f"energy_r{r}"] = 1.0 if r >= k else min(1.0, float(cs[r - 1]))
    out["rank90"] = int(torch.searchsorted(cs, torch.tensor(0.9, dtype=cs.dtype)).item()) + 1
    out["rank99"] = int(torch.searchsorted(cs, torch.tensor(0.99, dtype=cs.dtype)).item()) + 1
    return out


def bf16_ulp(w: torch.Tensor) -> torch.Tensor:
    """Spacing to the next larger-magnitude bf16 value at |w| (float32)."""
    a = w.detach().abs().to(torch.bfloat16).contiguous()
    bits = a.view(torch.int16).to(torch.int32)
    nxt = (bits + 1).to(torch.int16).view(torch.bfloat16)
    return nxt.float() - a.float()


def rounding_diagnostics(w_base: torch.Tensor, delta: torch.Tensor) -> Tuple[Dict[str, float], torch.Tensor]:
    """How much of delta sits at or below one bf16 step of the base weight (and that mask)."""
    ulp = bf16_ulp(w_base)
    ad = delta.abs()
    n = float(ad.numel())
    lt = ad < ulp
    le = ad <= ulp * (1.0 + 1e-6)
    total = float((delta.double() ** 2).sum())
    e_le = float((delta.double()[le] ** 2).sum()) if total > 0 else 0.0
    return {
        "frac_lt_1ulp": float(lt.sum()) / n,
        "frac_le_1ulp": float(le.sum()) / n,
        "frac_changed_gt_1ulp": float((~le).sum()) / n,
        "energy_share_le_1ulp": (e_le / total) if total > 0 else 0.0,
    }, le


# ----------------------------------------------------------------------------- LoRA

def lora_factors(delta: torch.Tensor, rank: int, pad: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """B (out x r) = U_r S_r^1/2, A (r x in) = S_r^1/2 V_r^T from an exact fp32 SVD.

    If rank exceeds min(out, in) and pad=True, zero rows/columns pad A/B to the requested
    rank so the adapter has one uniform r (PEFT / vLLM need that).
    """
    d = delta.float()
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    r = min(rank, s.numel())
    sq = s[:r].sqrt()
    b = u[:, :r] * sq
    a = sq[:, None] * vh[:r]
    if pad and r < rank:
        b = torch.cat([b, b.new_zeros(b.shape[0], rank - r)], dim=1)
        a = torch.cat([a, a.new_zeros(rank - r, a.shape[1])], dim=0)
    return b.contiguous(), a.contiguous()


def lora_factors_from_svd(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    r = min(rank, s.numel())
    sq = s[:r].sqrt()
    b = u[:, :r] * sq
    a = sq[:, None] * vh[:r]
    if r < rank:
        b = torch.cat([b, b.new_zeros(b.shape[0], rank - r)], dim=1)
        a = torch.cat([a, a.new_zeros(rank - r, a.shape[1])], dim=0)
    return b.contiguous(), a.contiguous()


def merge_weight(w_base: torch.Tensor, b: torch.Tensor, a: torch.Tensor, scaling: float = 1.0) -> torch.Tensor:
    """base + scaling * B A, computed in fp32 and cast back to the base dtype."""
    return (w_base.float() + scaling * (b.float() @ a.float())).to(w_base.dtype)


def save_peft_adapter(
    out_dir: Path,
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    rank: int,
    *,
    base_model_path: str,
    target_leaves: Sequence[str] = LORA_TARGET_LEAVES,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Write adapter_config.json + adapter_model.safetensors in PEFT LoRA layout.

    factors: {hf_module_path: (B, A)}.  lora_alpha == r, so PEFT scaling is 1 and the
    adapter delta is exactly B @ A.
    """
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for path, (b, a) in sorted(factors.items()):
        if b.shape[1] != rank or a.shape[0] != rank:
            raise ValueError(f"{path}: factor rank {b.shape[1]}/{a.shape[0]} != {rank}")
        tensors[f"base_model.model.{path}.lora_A.weight"] = a.to(dtype).contiguous()
        tensors[f"base_model.model.{path}.lora_B.weight"] = b.to(dtype).contiguous()
    leaves = sorted({p.rsplit(".", 1)[-1] for p in factors} & set(target_leaves))
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_path,
        "r": int(rank),
        "lora_alpha": int(rank),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "modules_to_save": None,
        "target_modules": leaves,
        "inference_mode": True,
    }
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_peft_adapter(adapter_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    from safetensors.torch import load_file

    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    raw = load_file(str(adapter_dir / "adapter_model.safetensors"))
    pat = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")
    parts: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        m = pat.match(k)
        if not m:
            raise RuntimeError(f"unexpected adapter key: {k}")
        parts.setdefault(m.group(1), {})[m.group(2)] = v
    factors = {}
    for path, d in parts.items():
        if set(d) != {"A", "B"}:
            raise RuntimeError(f"incomplete LoRA pair for {path}")
        factors[path] = (d["B"], d["A"])
    return config, factors


def peft_scaling(config: Dict[str, Any]) -> float:
    r = float(config["r"])
    alpha = float(config.get("lora_alpha", r))
    return alpha / math.sqrt(r) if config.get("use_rslora") else alpha / r


def materialize_merged_model(
    base_dir: Path,
    factors: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    out_dir: Path,
    scaling: float = 1.0,
) -> Dict[str, int]:
    """Write base + B A as a full HF model dir: every non-weight file copied from base, every
    shard rewritten with the same name; tensors without a factor stay byte-identical base."""
    import shutil

    from safetensors.torch import load_file, save_file

    base_dir, out_dir = Path(base_dir), Path(out_dir)
    if out_dir.exists():
        raise RuntimeError(f"refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and p.suffix != ".safetensors" and not p.name.startswith("."):  # skip hub metadata such as .msc
            shutil.copy2(p, out_dir / p.name)
    merged, seen = 0, set()
    for shard in sorted(base_dir.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for k in list(tensors):
            if k.endswith(".weight") and module_path_of(k) in factors:
                b, a = factors[module_path_of(k)]
                tensors[k] = merge_weight(tensors[k], b, a, scaling)
                merged += 1
                seen.add(module_path_of(k))
        save_file(tensors, str(out_dir / shard.name), metadata={"format": "pt"})
        del tensors
    missing = sorted(set(factors) - seen)
    if missing:
        raise RuntimeError(f"{len(missing)} adapter modules not found in base, e.g. {missing[:3]}")
    return {"merged_tensors": merged}


# ----------------------------------------------------------------------------- fidelity

@torch.no_grad()
def kl_top1_chunk(logits_ref: torch.Tensor, logits_m: torch.Tensor) -> Tuple[float, int, int]:
    """Sum over positions of KL(ref || m), number of positions, number of top-1 matches."""
    lp = torch.log_softmax(logits_ref.float(), dim=-1)
    lq = torch.log_softmax(logits_m.float(), dim=-1)
    kl = (lp.exp() * (lp - lq)).sum(-1).clamp_min(0.0)
    agree = (logits_ref.argmax(-1) == logits_m.argmax(-1)).sum()
    return float(kl.sum()), int(kl.numel()), int(agree)


def fidelity(kl_lora: float, kl_base: float) -> Optional[float]:
    if kl_base <= 0.0:
        return None
    return 1.0 - kl_lora / kl_base


def teacher_turn_tokens(tokenizer: Any, messages: List[Dict[str, str]], *, enable_thinking: bool = True) -> Tuple[List[Tuple[List[int], List[int]]], int]:
    """For every assistant turn: (prompt_ids, target_ids) as the tutor saw/generated it.

    prompt = chat template of messages[:i] with a generation prompt; target = the extra
    tokens the template adds for messages[i] (up to and including the end-of-turn token).
    Falls back to tokenizing the raw content when the prefix does not line up; returns the
    number of fallbacks.
    """

    def ids_of(msgs: List[Dict[str, str]], gen: bool) -> List[int]:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=enable_thinking)
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    out: List[Tuple[List[int], List[int]]] = []
    fallbacks = 0
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        prefix = ids_of(messages[:i], True)
        full = ids_of(messages[: i + 1], False)
        if full[: len(prefix)] == prefix and len(full) > len(prefix):
            target = full[len(prefix):]
            if eot in target:
                target = target[: target.index(eot) + 1]
        else:
            fallbacks += 1
            content = m.get("content") or ""
            prefix_text = tokenizer.decode(prefix[-4:])
            if prefix_text.rstrip().endswith("<think>") and content.lstrip().startswith("<think>"):
                content = content.lstrip()[len("<think>"):].lstrip("\n")
            target = list(tokenizer(content, add_special_tokens=False)["input_ids"]) + [eot]
        if target:
            out.append((prefix, target))
    return out, fallbacks


# ----------------------------------------------------------------------------- T-035 guard

def slowdown_reason(timings: Dict[int, float], new_steps: Iterable[int], threshold: float = 1.10) -> Optional[str]:
    """First new step whose time exceeds threshold x the previous step's time."""
    for s in sorted(new_steps):
        prev = timings.get(s - 1)
        cur = timings.get(s)
        if prev and cur and prev > 0 and cur > threshold * prev:
            return f"T-035 step {s} took {cur:.1f}s > {threshold:.2f} x step {s - 1} ({prev:.1f}s)"
    return None


def read_step_timings(steps_dir: Path) -> Dict[int, Tuple[float, float]]:
    """{step: (timing_s/step, file mtime)} from veRL step-statistics/<N>.json."""
    out: Dict[int, Tuple[float, float]] = {}
    for p in Path(steps_dir).glob("*.json"):
        if not p.stem.isdigit():
            continue
        try:
            sec = json.loads(p.read_text(encoding="utf-8")).get("metrics", {}).get("timing_s/step")
        except (OSError, ValueError):
            continue
        if isinstance(sec, (int, float)):
            out[int(p.stem)] = (float(sec), p.stat().st_mtime)
    return out


class T035Guard:
    """Polls the newest T-035 step-statistics dir; trips when a step that was not there when we
    started is more than `threshold` x slower than the step before it.  "New" is decided by
    step number, not file mtime, so clock skew cannot hide or invent a step."""

    def __init__(self, base: Path, threshold: float = 1.10, poll_s: float = 60.0, steps_dir: Optional[Path] = None,
                 run_glob: str = "t035_*"):
        self.base = Path(base)
        self.run_glob = run_glob  # e.g. "t034_*" to watch T-034 instead
        self.threshold = threshold
        self.poll_s = poll_s
        self._last_poll = 0.0
        self.steps_dir = steps_dir or self.find_steps_dir()
        self.baseline = set(read_step_timings(self.steps_dir)) if self.steps_dir is not None else set()
        self.reason: Optional[str] = None

    def find_steps_dir(self) -> Optional[Path]:
        runs = self.base / "runs"
        cands = [p for p in runs.glob(f"{self.run_glob}/**/step-statistics") if p.is_dir()] if runs.is_dir() else []
        if not cands:
            return None
        return max(cands, key=lambda p: max([q.stat().st_mtime for q in p.glob("*.json")] or [p.stat().st_mtime]))

    def describe(self) -> str:
        if self.steps_dir is None:
            return f"watch={self.run_glob} steps_dir=none"
        rows = read_step_timings(self.steps_dir)
        last = max(rows) if rows else None
        age = (time.time() - rows[last][1]) / 60 if last is not None else None
        return f"watch={self.run_glob} steps_dir={self.steps_dir} last_step={last} last_step_age_min={age if age is None else round(age, 1)}"

    def check(self, force: bool = False) -> Optional[str]:
        now = time.time()
        if not force and now - self._last_poll < self.poll_s:
            return self.reason
        self._last_poll = now
        if self.steps_dir is None:
            self.steps_dir = self.find_steps_dir()
            if self.steps_dir is None:
                return None
        rows = read_step_timings(self.steps_dir)
        timings = {k: v[0] for k, v in rows.items()}
        new = [k for k in rows if k not in self.baseline]
        self.reason = slowdown_reason(timings, new, self.threshold) or self.reason
        return self.reason


# ----------------------------------------------------------------------------- stats

def median(xs: Sequence[float]) -> Optional[float]:
    v = sorted(x for x in xs if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def paired_bootstrap(diffs: Sequence[float], n_boot: int = 10000, seed: int = 20261129, alpha: float = 0.05) -> Dict[str, float]:
    import random

    d = list(diffs)
    if not d:
        raise ValueError("no paired diffs")
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(math.floor(alpha / 2 * n_boot))]
    hi = means[min(n_boot - 1, int(math.ceil((1 - alpha / 2) * n_boot)) - 1)]
    return {"mean": sum(d) / n, "lo": lo, "hi": hi, "n": n, "p_gt0": sum(m > 0 for m in means) / n_boot}


def retention_bootstrap(lora: Dict[str, float], agroup: Dict[str, float], base: Dict[str, float],
                        n_boot: int = 10000, seed: int = 20261129, alpha: float = 0.05) -> Dict[str, Any]:
    """retention = mean(LoRA - base) / mean(A - base) over common items, with a paired bootstrap interval."""
    import random

    ids = sorted(set(lora) & set(agroup) & set(base))
    if not ids:
        raise ValueError("no common items")
    dl = [lora[i] - base[i] for i in ids]
    da = [agroup[i] - base[i] for i in ids]
    num, den = sum(dl) / len(ids), sum(da) / len(ids)
    point = num / den if den != 0 else None
    rng = random.Random(seed)
    n = len(ids)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        dd = sum(da[j] for j in idx)
        if dd != 0:
            vals.append(sum(dl[j] for j in idx) / dd)
    vals.sort()
    lo = vals[int(math.floor(alpha / 2 * len(vals)))] if vals else None
    hi = vals[min(len(vals) - 1, int(math.ceil((1 - alpha / 2) * len(vals))) - 1)] if vals else None
    return {"n": n, "retention": point, "lo": lo, "hi": hi, "lora_minus_base": num, "agroup_minus_base": den}


def stage3_decision(retention: Optional[float], agroup_ci: Tuple[float, float], empty_lora: float, empty_agroup: float) -> str:
    """Card stage 3 item 4, fixed before results."""
    if agroup_ci[0] <= 0.0 <= agroup_ci[1]:
        return "AGROUP_CI_CONTAINS_0_USE_STAGE2_FIDELITY"
    if retention is not None and retention >= 0.8 and (empty_lora - empty_agroup) <= 0.05:
        return "TEACHER_LORA"
    return "FALLBACK_E1_LORA_RL"


def stage2_select(fidelities: Dict[int, Optional[float]], threshold: float = 0.8, max_keep: int = 2) -> List[int]:
    """Card stage 2 item 3: ranks with fidelity >= 0.8, smallest first, at most two."""
    return [r for r in sorted(fidelities) if fidelities[r] is not None and fidelities[r] >= threshold][:max_keep]
