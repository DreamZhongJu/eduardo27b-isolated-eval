"""T-090 Stage 0 configuration, guards, verdict config, and budget estimator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

PRO5000_BASE = "/data/users/zhujie/bzhang/a_group_pro5000"
PRO5000_SHM = "/dev/shm/zhujie_a_group"

DEFAULT_SYNTH_JSONL = f"{PRO5000_BASE}/runs/t052_cs_bsp_4b_v1/transcripts/train_synth_b1.jsonl"
DEFAULT_T023_JSONL = f"{PRO5000_BASE}/runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"
DEFAULT_SOURCE_PRETEST_JSONL = (
    f"{PRO5000_BASE}/runs/t031_stage2_20261128_095549/source_pretest_measured.jsonl"
)
DEFAULT_T041_JSON = f"{PRO5000_BASE}/runs/t041_overlap_20261205_v1/matched_ids_private.json"
DEFAULT_STUDENT_DIR = f"{PRO5000_BASE}/weights/Meta-Llama-3.1-8B-Instruct"
DEFAULT_RUN_DIR = f"{PRO5000_BASE}/runs/t090_closed_book_v1"
DEFAULT_CACHE_DIR = f"{PRO5000_SHM}/t090_work/cache"

# Locked dependencies per Worker Rules #9 & #10 and Stage 0 audit sign-off
LOCKED_DTYPE = "bfloat16"
LOCKED_MATH_VERIFY_VERSION = "0.8.0"
LOCKED_LATEX2SYMPY2_EXTENDED_VERSION = "1.10.2"
LOCKED_LATEX2SYMPY2_VERSION = "1.5.4"
LOCKED_STUDENT_SHARD_COUNT = 4
LOCKED_STUDENT_TOTAL_BYTES = 16069722669
DEFAULT_EXPECTED_CANDIDATE_PROBLEMS = 504
DEFAULT_MAX_TURN_TOKENS_T053 = 3800
DEFAULT_L2S154_SITE_DIR = f"{DEFAULT_RUN_DIR}/deps_l2s154/site"
BONFERRONI_ALPHA_3TIERS = 0.05 / 3.0

# T-090 Card v1 locked experiment parameters
DEFAULT_SEED = 42
DEFAULT_SAMPLE_PROBLEMS = 200
DEFAULT_DIALOGUES_PER_PROBLEM = 2
DEFAULT_EPOCHS_TIERS: Tuple[int, ...] = (1, 4, 16)
DEFAULT_HALVES: Tuple[str, ...] = ("A", "B")
DEFAULT_BATCH_SIZE = 8
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32  # 2 * r; flagged in Stage 0 report for dual-review lock
DEFAULT_LORA_DROPOUT = 0.0
DEFAULT_LR = 1e-4
DEFAULT_MAX_SEQ_LEN = 4096
DEFAULT_EXAM_K = 16
DEFAULT_EXAM_CHUNK_N = 8
DEFAULT_EXAM_TEMP = 0.6
DEFAULT_EXAM_MAX_TOKENS = 800
DEFAULT_STUDENT_MAX_MODEL_LEN = 4096
DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 42
DEFAULT_BOOTSTRAP_ALPHA = 0.05
DEFAULT_HIGH_PRETEST_THRESHOLD = 0.90
TECH_FAIL_ABORT_RATE = 0.01

LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = (
    "t021_bundle",
    "author494",
    "t049_test",
    "self_built_499",
    "test.parquet",
    "val.parquet",
    "dev100",
    "dev500",
)

FORBIDDEN_VISIBLE_PRIVATE_TOKENS: Tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    "<end_of_conversation>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
)

# Supervised loss tokens legitimately include Llama-3.1's turn-end EOS token (<|eot_id|>),
# but must NEVER include private thinking/protocol/control tags or role header tokens.
FORBIDDEN_SUPERVISED_LOSS_TOKENS: Tuple[str, ...] = (
    "<think>",
    "</think>",
    "<cs_bsp_memory>",
    "</cs_bsp_memory>",
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    "<end_of_conversation>",
    "<|start_header_id|>",
    "<|end_header_id|>",
)

# Official verbatim EduRL student prompt fallback (used only in cu04 synthetic tests when
# EduardoRL source repo is absent; live Stage 1 loads verbatim from EduardoRL repo).
STUDENT_OPENING_PREFIX = "This is the problem I am trying to understand:"
CLOSED_BOOK_EXAM_TEMPLATE = (
    "Solve the following math problem independently. "
    "Show your complete step-by-step reasoning and present your final answer in "
    "\\boxed{{final_answer}} format.\n\n"
    "Problem:\n{problem}"
)

BASE_MODEL_NAME = "student-base"


def adapter_name(epochs: int, half: str) -> str:
    if half not in DEFAULT_HALVES:
        raise ValueError(f"Invalid half {half!r}; expected one of {DEFAULT_HALVES}")
    return f"student-ep{int(epochs)}-{half}"


def all_model_names(tiers: Tuple[int, ...] = DEFAULT_EPOCHS_TIERS) -> Tuple[str, ...]:
    names = [BASE_MODEL_NAME]
    for ep in tiers:
        names.append(adapter_name(ep, "A"))
        names.append(adapter_name(ep, "B"))
    return tuple(names)


def assert_not_forbidden_path(path: Any) -> None:
    low = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing forbidden dev/test path token {tok!r}: {path}")


def assert_no_private_tags(
    text: str,
    *,
    context: str = "",
    forbidden_tokens: Tuple[str, ...] = FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
) -> None:
    s = str(text or "")
    for tok in forbidden_tokens:
        if tok in s:
            raise AssertionError(f"Forbidden private token {tok!r} found in {context}")


@dataclass(frozen=True)
class VerdictConfig:
    """Configurable verdict rule per T-090 Inbox #2 item 2.

    Default literally matches Card v1:
      - ``mode='any_tier_ci_low_gt_0'``
      - ``min_passing_tiers=1``
      - ``alpha=0.05`` (no multiple-testing adjustment)
      - ``min_gain_threshold=0.0``
    Other supported modes (for dual-review pre-registration BEFORE seeing results):
      - ``'bonferroni_alpha'``: uses ``alpha / len(tiers)`` two-sided CI lower bound > threshold
      - ``'min_passing_tiers'``: requires >= ``min_passing_tiers`` tiers with CI lower bound > threshold
      - ``'specific_tier_only'``: only inspects ``specific_tier`` (requires CI lower bound > threshold)
    """

    mode: str = "any_tier_ci_low_gt_0"
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA
    min_gain_threshold: float = 0.0
    min_passing_tiers: int = 1
    specific_tier: int = 0
    primary_line: str = "self_built"
    tiers: Tuple[int, ...] = DEFAULT_EPOCHS_TIERS

    def effective_alpha(self) -> float:
        if self.mode == "bonferroni_alpha":
            return float(self.alpha) / float(max(1, len(self.tiers)))
        return float(self.alpha)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "alpha": self.alpha,
            "effective_alpha": self.effective_alpha(),
            "min_gain_threshold": self.min_gain_threshold,
            "min_passing_tiers": self.min_passing_tiers,
            "specific_tier": self.specific_tier,
            "primary_line": self.primary_line,
            "tiers": list(self.tiers),
        }


def estimate_stage1_budget(
    *,
    n_problems: int = 200,
    n_hw_items: int = 371,
    n_orig_items: int = 200,
    k_attempts: int = DEFAULT_EXAM_K,
    tiers: Tuple[int, ...] = DEFAULT_EPOCHS_TIERS,
    n_gpus: int = 6,
    avg_tokens_per_dialogue: int = 1350,
    lora_r: int = DEFAULT_LORA_R,
    save_dtype: str = "bfloat16",
) -> Dict[str, Any]:
    """Conservative unmeasured training + T-085-anchored exam budget for Pro 5000."""
    n_models = 1 + 2 * len(tiers)
    total_items = n_hw_items + n_orig_items
    total_attempts = n_models * total_items * k_attempts

    # Llama-3.1-8B-Instruct exact LoRA linear param count for 32 layers, all 7 projections:
    # (4096+4096)*2 + (4096+1024)*2 + (4096+14336)*3 = 16384 + 10240 + 55296 = 81920 * r * 32
    lora_params = 32 * int(lora_r) * 81920
    bytes_per_param = 2 if save_dtype == "bfloat16" else 4
    adapter_bytes = lora_params * bytes_per_param
    total_adapters = 2 * len(tiers)
    adapters_gib = (adapter_bytes * total_adapters) / (1024 ** 3)
    exam_jsonl_gib = (total_attempts * 1500) / (1024 ** 3)  # ~1.5 KB per attempt worst-case
    other_gib = 0.15

    # Training time estimate (UNMEASURED on Pro 5000; 1 GPU per adapter, 200 dialogues/half):
    # Conservative 8B LoRA bf16 grad-ckpt throughput range: 4,000 - 10,000 tok/s per Pro 5000 GPU
    train_per_adapter: Dict[str, Any] = {}
    total_train_gpu_min_low = 0.0
    total_train_gpu_min_high = 0.0
    for ep in tiers:
        toks = n_problems * int(ep) * int(avg_tokens_per_dialogue)
        low_min = 0.6 + (toks / 10_000.0) / 60.0
        high_min = 1.0 + (toks / 4_000.0) / 60.0
        train_per_adapter[f"ep{ep}"] = {
            "steps_bs8": (n_problems * int(ep)) // DEFAULT_BATCH_SIZE,
            "est_tokens": toks,
            "est_min_low": round(low_min, 2),
            "est_min_high": round(high_min, 2),
        }
        total_train_gpu_min_low += 2 * low_min
        total_train_gpu_min_high += 2 * high_min

    # With 6 GPUs: ep1_A & ep1_B in smoke first, then ep4_A/B + ep16_A/B in parallel
    max_tier = max(tiers)
    smoke_low = train_per_adapter[f"ep{min(tiers)}"]["est_min_low"]
    smoke_high = train_per_adapter[f"ep{min(tiers)}"]["est_min_high"]
    full_train_low = train_per_adapter[f"ep{max_tier}"]["est_min_low"]
    full_train_high = train_per_adapter[f"ep{max_tier}"]["est_min_high"]
    if n_gpus < 4:
        full_train_low *= 4.0 / max(1, n_gpus)
        full_train_high *= 4.0 / max(1, n_gpus)

    # Exam time anchored to T-085 measured Pro 5000 throughput:
    # 106,752 attempts / 5,445 s = 19.605 att/s across 6 Student GPUs = 3.268 att/s/GPU
    # (multi-turn context + Qwen4 judge; T-090 is single-turn short prompt, no judge, +LoRA overhead)
    t085_rate_per_gpu = 106752.0 / 5445.44 / 6.0
    exam_rate_low = t085_rate_per_gpu * 0.90 * n_gpus   # conservative (LoRA overhead)
    exam_rate_high = t085_rate_per_gpu * 1.90 * n_gpus  # short prompt, no judge
    exam_min_low = (total_attempts / exam_rate_high) / 60.0 + 3.0
    exam_min_high = (total_attempts / exam_rate_low) / 60.0 + 6.0

    wall_low = smoke_low + full_train_low + exam_min_low
    wall_high = smoke_high + full_train_high + exam_min_high

    return {
        "n_gpus": n_gpus,
        "n_models": n_models,
        "total_hw_items": n_hw_items,
        "total_orig_items": n_orig_items,
        "total_exam_attempts": total_attempts,
        "lora_params_per_adapter": lora_params,
        "save_dtype": save_dtype,
        "est_adapter_gib_each": round(adapter_bytes / (1024 ** 3), 4),
        "est_total_adapters_gib": round(adapters_gib, 4),
        "est_exam_jsonl_gib": round(exam_jsonl_gib, 4),
        "est_total_disk_gib": round(adapters_gib + exam_jsonl_gib + other_gib, 4),
        "est_shm_cache_gib": 1.5,
        "train_per_adapter": train_per_adapter,
        "train_total_gpu_hours": [round(total_train_gpu_min_low / 60.0, 2), round(total_train_gpu_min_high / 60.0, 2)],
        "wall_smoke_min": [round(smoke_low, 1), round(smoke_high, 1)],
        "wall_full_train_min": [round(full_train_low, 1), round(full_train_high, 1)],
        "wall_exam_min": [round(exam_min_low, 1), round(exam_min_high, 1)],
        "wall_total_min": [round(wall_low, 1), round(wall_high, 1)],
        "note": "Training throughput is UNMEASURED on Pro 5000 (calibrate on ep1 smoke); exam anchored to T-085 3.27 att/s/GPU.",
    }
