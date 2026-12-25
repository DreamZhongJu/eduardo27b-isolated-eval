"""T-084 v4 configuration, strict control-variable checks, and T-017 -> v4 lineage.

Protocol: "Eduardo 单题协议，Qwen4 裁判"
- Teacher: native Qwen/Qwen3.8-27B (BF16, /dev/shm/zhujie_a_group/weights/Qwen3.8-27B), thinking ON
- Student: frozen Meta-Llama-3.1-8B-Instruct (BF16), native template, omit_teacher_turns=True
- Judge: local Qwen/Qwen4-35B-A3B ($BASE/weights/Qwen4-35B-A3B, served as qwen4-35b-a3b), thinking OFF
- Upstream: unmodified EduardoRL@e8c89b7293e65e632149571b16a1c2d4e33c77fe + veRL v0.7.1 (bec9ef7)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

PROTOCOL_LABEL = "Eduardo 单题协议，Qwen4 裁判"

DEFAULT_BASE_DIR = "/data/users/zhujie/bzhang/a_group_pro5000"
DEFAULT_TEACHER_WEIGHT_DIR = "/dev/shm/zhujie_a_group/weights/Qwen3.8-27B"
DEFAULT_POSTRL_TEACHER_WEIGHT_DIR = f"{DEFAULT_BASE_DIR}/weights/Eduardo-27b-3bbf17e"
DEFAULT_JUDGE_WEIGHT_DIR = f"{DEFAULT_BASE_DIR}/weights/Qwen4-35B-A3B"
DEFAULT_STUDENT_WEIGHT_DIR = f"{DEFAULT_BASE_DIR}/weights/Meta-Llama-3.1-8B-Instruct"
DEFAULT_QWEN4_VLLM_ENV = f"{DEFAULT_BASE_DIR}/envs/vllm-qwen4"

DEFAULT_TEACHER_MODEL_ID = "Qwen/Qwen3.8-27B"
DEFAULT_POSTRL_TEACHER_MODEL_ID = "Eduardo-27b-3bbf17e"
DEFAULT_STUDENT_MODEL_ID = "Meta-Llama-3.1-8B-Instruct"
DEFAULT_JUDGE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
DEFAULT_JUDGE_SERVED_MODEL = "qwen4-35b-a3b"
DEFAULT_STUDENT_SERVED_MODEL = "Meta-Llama-3.1-8B-Instruct"

T017_SOURCE_COMMIT = "526ee983679e9406f3eb517eefb972f4ed214f82"
UPSTREAM_EDUARDO_COMMIT = "e8c89b7293e65e632149571b16a1c2d4e33c77fe"
T039_V2_COMMIT = "280285a1"
T048_QWEN4_COMMIT = "fbd8c4f527d7177854b2aedd7c20df00a8eb18a7"
VERL_V071_TOOL_AGENT_LOOP_COMMIT = "bec9ef7"
VERL_V071_TOOL_AGENT_LOOP_SHA256 = "2abfe16521dadef9d79aa95a2165714092f3c6643402ec7da1ae8465c6e469b8"
VERL_V071_AGENT_LOOP_SHA256 = "52a0b7387c6e7474ac1a6a6cae7ac2fc02d1ab23a6ac072366605b8b96e6c171"
VERL_V071_INTERACTION_REGISTRY_SHA256 = "653d7d4b7fe1c3d1fa9a26a0e0b0324252596ba09ebfe2aa658327e05b4ac5eb"
VERL_V071_CHAT_TEMPLATE_SHA256 = "be45c716739a1a63eb5f22c4f9f274fceed061eecdc7287027b6ec7821c24592"

REQUIRED_MATH_VERIFY_VERSION = "0.8.0"
REQUIRED_LATEX2SYMPY2_EXTENDED_VERSION = "1.10.2"

CLASSROOM_TECH_FAILURE_REASONS = frozenset({"student_failed", "teacher_failed"})
NORMAL_CLASSROOM_FINISH_REASONS = frozenset(
    {
        "end_of_conversation",
        "max_user_turns",
        "max_assistant_turns",
        "max_turns",
        "max_response_length",
        "context_budget",
    }
)

_FORBIDDEN_JUDGE_TOKENS = (
    "qwen3.6",
    "qwen3_6",
    "qwen3",
    "27b",
    "30b",
    "judge-local",
    "llama",
    "gemini",
    "gpt",
)

_FORBIDDEN_TEACHER_TOKENS = (
    "qwen3.6",
    "qwen3_6",
    "qwen3-4b",
    "4b",
    "eduardo-27b",
    "qwen4",
    "llama",
)

_FORBIDDEN_POSTRL_TEACHER_TOKENS = (
    "qwen3.6",
    "qwen3_6",
    "qwen3-4b",
    "4b",
    "qwen3.8",
    "qwen3_8",
    "qwen4",
    "llama",
)


@dataclass(frozen=True)
class T084V4Config:
    """Locked T-084 v4 single-variant protocol configuration (T-017 -> Qwen3.8-27B + Qwen4)."""

    protocol_label: str = PROTOCOL_LABEL

    # Teacher arm ("native_qwen38_27b" default, or "eduardo_27b_postrl" for post-RL comparison)
    teacher_arm: str = "native_qwen38_27b"
    teacher_model_id: str = DEFAULT_TEACHER_MODEL_ID
    teacher_model_dir: str = DEFAULT_TEACHER_WEIGHT_DIR
    teacher_dtype: str = "bfloat16"
    teacher_enable_thinking: bool = True
    teacher_temperature: float = 1.15
    max_tokens_per_turn: int = 150
    max_thinking_tokens_per_turn: int = 512
    per_turn_hard_cap: int = 662
    max_prompt_length: int = 2048
    max_response_length: int = 8192
    max_model_len: int = 10240
    max_user_turns: int = 10
    max_assistant_turns: int = 16
    group_size: int = 16

    # Frozen student (Meta-Llama-3.1-8B-Instruct, native template)
    student_model_id: str = DEFAULT_STUDENT_MODEL_ID
    student_model_dir: str = DEFAULT_STUDENT_WEIGHT_DIR
    student_served_model: str = DEFAULT_STUDENT_SERVED_MODEL
    student_dtype: str = "bfloat16"
    student_temperature: float = 0.6
    student_classroom_max_tokens: int = 500
    student_posttest_max_tokens: int = 800
    num_student_attempts: int = 16
    omit_teacher_turns: bool = True
    test_on_transfer: bool = True
    student_concurrency: int = 64

    # Gate judge (local Qwen4-35B-A3B, thinking OFF, per Inbox #13 & T-048)
    judge_model_id: str = DEFAULT_JUDGE_MODEL_ID
    judge_model_dir: str = DEFAULT_JUDGE_WEIGHT_DIR
    judge_served_model: str = DEFAULT_JUDGE_SERVED_MODEL
    judge_vllm_env: str = DEFAULT_QWEN4_VLLM_ENV
    judge_dtype: str = "bfloat16"
    judge_tp: int = 2
    judge_gpu_memory_utilization: float = 0.90
    judge_max_model_len: int = 32768
    judge_max_num_seqs: int = 256
    judge_enable_thinking: bool = False
    judge_temperature: float = 0.6
    judge_max_tokens: int = 4096
    judge_votes: int = 3
    judge_hard_gate: bool = True
    gate_penalty: float = 0.2
    judge_penalty: float = 0.75
    judge_concurrency: int = 128
    eval_judge_model: str = ""

    # Original author reward terms (matching T-017 / user.yaml)
    eoc_bonus: float = 0.0
    think_reward: float = 0.0

    # Retries (passed straight to upstream eduardo_reward_func / EduardoInteraction)
    num_retries: int = 3
    backoff_base: float = 2.0
    backoff_cap: float = 30.0
    jitter: bool = True

    # Strict control variables (all extra methods explicitly disabled)
    use_cs_bsp: bool = False
    use_four_line_state: bool = False
    use_external_memory: bool = False
    use_adapter: bool = False
    use_extra_prompt: bool = False
    use_extra_reward: bool = False
    use_llm_grader_fallback: bool = False
    agnes_concurrency: int = 0

    # Stop gate & offline statistics thresholds
    stop_failure_rate_threshold: float = 0.01
    taus: tuple[float, ...] = (0.01, 0.02, 0.05)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_v4_config(cfg: T084V4Config) -> None:
    """Strictly enforce T-084 v4 + Inbox #13/#14/#15 model, precision, and control-variable locks."""
    if cfg.protocol_label != PROTOCOL_LABEL:
        raise ValueError(f"protocol_label must be {PROTOCOL_LABEL!r}, got {cfg.protocol_label!r}")

    for role, dtype in (
        ("teacher", cfg.teacher_dtype),
        ("student", cfg.student_dtype),
        ("judge", cfg.judge_dtype),
    ):
        if dtype != "bfloat16":
            raise ValueError(f"{role}_dtype must be 'bfloat16', got {dtype!r}")

    t_id_low = cfg.teacher_model_id.lower()
    t_dir_low = str(cfg.teacher_model_dir).lower()
    if cfg.teacher_arm == "native_qwen38_27b":
        if "qwen3.8-27b" not in t_id_low or "qwen3.8-27b" not in t_dir_low:
            raise ValueError(
                f"Teacher must lock native Qwen3.8-27B, got id={cfg.teacher_model_id!r}, dir={cfg.teacher_model_dir!r}"
            )
        for bad in _FORBIDDEN_TEACHER_TOKENS:
            if bad in t_id_low or bad in t_dir_low:
                raise ValueError(f"Forbidden teacher model token {bad!r} in teacher config")
    elif cfg.teacher_arm == "eduardo_27b_postrl":
        if "eduardo-27b" not in t_id_low or "eduardo-27b" not in t_dir_low:
            raise ValueError(
                f"Post-RL teacher arm must lock Eduardo-27B, got id={cfg.teacher_model_id!r}, dir={cfg.teacher_model_dir!r}"
            )
        for bad in _FORBIDDEN_POSTRL_TEACHER_TOKENS:
            if bad in t_id_low or bad in t_dir_low:
                raise ValueError(f"Forbidden post-RL teacher model token {bad!r} in teacher config")
    else:
        raise ValueError(f"Unsupported teacher_arm: {cfg.teacher_arm!r}")

    j_id_low = cfg.judge_model_id.lower()
    j_dir_low = str(cfg.judge_model_dir).lower()
    j_srv_low = cfg.judge_served_model.lower()
    if "qwen4-35b-a3b" not in j_id_low or "qwen4-35b-a3b" not in j_dir_low:
        raise ValueError(
            f"Judge must lock Qwen4-35B-A3B, got id={cfg.judge_model_id!r}, dir={cfg.judge_model_dir!r}"
        )
    if cfg.judge_served_model != DEFAULT_JUDGE_SERVED_MODEL:
        raise ValueError(
            f"judge_served_model must be exactly {DEFAULT_JUDGE_SERVED_MODEL!r}, got {cfg.judge_served_model!r}"
        )
    for bad in _FORBIDDEN_JUDGE_TOKENS:
        if bad in j_id_low or bad in j_dir_low or bad in j_srv_low:
            raise ValueError(f"Forbidden judge model token {bad!r} (no 27B/other-MoE fallback allowed)")
    if cfg.judge_enable_thinking is not False:
        raise ValueError("judge_enable_thinking must be False for Qwen4 gate judge")
    if cfg.eval_judge_model != "":
        raise ValueError(f"eval_judge_model must be '', got {cfg.eval_judge_model!r}")
    if cfg.judge_tp != 2 or abs(cfg.judge_gpu_memory_utilization - 0.90) > 1e-9 or cfg.judge_max_model_len != 32768:
        raise ValueError("Qwen4 judge serving must lock TP=2, gpu_memory_utilization=0.90, max_model_len=32768")

    if "llama-3.1-8b-instruct" not in cfg.student_model_id.lower():
        raise ValueError(f"Student must lock Meta-Llama-3.1-8B-Instruct, got {cfg.student_model_id!r}")

    if not cfg.teacher_enable_thinking:
        raise ValueError("teacher_enable_thinking must be True")
    if cfg.max_tokens_per_turn != 150 or cfg.max_thinking_tokens_per_turn != 512:
        raise ValueError("Teacher turn budgets must remain 150 visible + 512 thinking")
    if cfg.per_turn_hard_cap != cfg.max_tokens_per_turn + cfg.max_thinking_tokens_per_turn:
        raise ValueError("per_turn_hard_cap must equal max_tokens_per_turn + max_thinking_tokens_per_turn (662)")
    if cfg.group_size != 16 or cfg.num_student_attempts != 16:
        raise ValueError("group_size and num_student_attempts must both be 16")
    if cfg.judge_votes != 3 or not cfg.judge_hard_gate or abs(cfg.gate_penalty - 0.2) > 1e-9:
        raise ValueError("Judge must keep 3 votes, hard gate True, gate_penalty=0.2")
    if not cfg.omit_teacher_turns or not cfg.test_on_transfer:
        raise ValueError("Must preserve omit_teacher_turns=True and test_on_transfer=True")
    if cfg.eoc_bonus != 0.0 or cfg.think_reward != 0.0:
        raise ValueError("Must preserve T-017/user.yaml eoc_bonus=0.0 and think_reward=0.0")
    if cfg.agnes_concurrency != 0:
        raise ValueError("Agnes concurrency must be 0")

    for name in (
        "use_cs_bsp",
        "use_four_line_state",
        "use_external_memory",
        "use_adapter",
        "use_extra_prompt",
        "use_extra_reward",
        "use_llm_grader_fallback",
    ):
        if getattr(cfg, name):
            raise ValueError(f"Control variable violation: {name} must be False")


def get_grader_package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in ("math-verify", "latex2sympy2-extended", "latex2sympy2"):
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def assert_grader_versions() -> dict[str, str]:
    """Hard gate before dispatching requests or replaying from disk."""
    vers = get_grader_package_versions()
    mv = vers["math-verify"]
    l2s = vers["latex2sympy2-extended"]
    if mv != REQUIRED_MATH_VERIFY_VERSION or l2s != REQUIRED_LATEX2SYMPY2_EXTENDED_VERSION:
        raise RuntimeError(
            "Grader package version mismatch (hard stop before dispatch): "
            f"math-verify={mv!r} (required {REQUIRED_MATH_VERIFY_VERSION!r}), "
            f"latex2sympy2-extended={l2s!r} (required {REQUIRED_LATEX2SYMPY2_EXTENDED_VERSION!r})"
        )
    return {
        "math-verify": mv,
        "latex2sympy2-extended": l2s,
        "latex2sympy2": vers["latex2sympy2"] or "not-installed",
    }


def build_eduardo_reward_kwargs(
    cfg: T084V4Config,
    *,
    run_name: str,
    student_api_base: str,
    judge_api_base: str,
    api_key_env: str = "SERVING_API_KEY",
    retry_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct exact kwargs passed directly to upstream eduardo.reward_function.eduardo_reward_func."""
    validate_v4_config(cfg)
    rk: dict[str, Any] = {
        "run_name": run_name,
        "model_path": cfg.teacher_model_dir,
        "judge_api_base": judge_api_base,
        "judge_api_key_env": api_key_env,
        "judge_model": cfg.judge_served_model,
        "judge_temperature": cfg.judge_temperature,
        "judge_max_tokens": cfg.judge_max_tokens,
        "judge_votes": cfg.judge_votes,
        "judge_hard_gate": cfg.judge_hard_gate,
        "gate_penalty": cfg.gate_penalty,
        "judge_penalty": cfg.judge_penalty,
        "judge_concurrency": cfg.judge_concurrency,
        "eval_judge_model": cfg.eval_judge_model,
        "student_api_base": student_api_base,
        "student_api_key_env": api_key_env,
        "student_model": cfg.student_served_model,
        "student_temperature": cfg.student_temperature,
        "num_student_attempts": cfg.num_student_attempts,
        "student_concurrency": cfg.student_concurrency,
        "test_on_transfer": cfg.test_on_transfer,
        "omit_teacher_turns": cfg.omit_teacher_turns,
        "enable_thinking": cfg.teacher_enable_thinking,
        "max_tokens_per_turn": cfg.max_tokens_per_turn,
        "max_thinking_tokens_per_turn": cfg.max_thinking_tokens_per_turn,
        "eoc_bonus": cfg.eoc_bonus,
        "think_reward": cfg.think_reward,
        "num_retries": cfg.num_retries,
        "backoff_base": cfg.backoff_base,
        "backoff_cap": cfg.backoff_cap,
        "jitter": cfg.jitter,
    }
    if retry_override:
        for k in ("num_retries", "backoff_base", "backoff_cap", "jitter"):
            if k in retry_override:
                rk[k] = retry_override[k]
    return rk


def build_qwen4_vllm_launch_cmd(
    cfg: T084V4Config,
    *,
    port: int,
    language_model_only: bool = False,
) -> tuple[dict[str, str], list[str]]:
    """Build exact Qwen4-35B-A3B vLLM launch env+cmd adapted from T-048 fbd8c4f5 run_stage1.sh."""
    validate_v4_config(cfg)
    env_dir = Path(cfg.judge_vllm_env)
    py_exe = str(env_dir / "bin" / "python")
    env = {
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "QWEN4_VLLM_ENV": str(env_dir),
    }
    cmd = [
        py_exe,
        "-B",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        cfg.judge_model_dir,
        "--served-model-name",
        cfg.judge_served_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        cfg.judge_dtype,
        "--gpu-memory-utilization",
        f"{cfg.judge_gpu_memory_utilization:.2f}",
        "--max-model-len",
        str(cfg.judge_max_model_len),
        "--max-num-seqs",
        str(cfg.judge_max_num_seqs),
        "--tensor-parallel-size",
        str(cfg.judge_tp),
        "--trust-remote-code",
        "--enable-prefix-caching",
        "--reasoning-parser",
        "qwen4",
        "--moe-backend",
        "triton",
        "--disable-flashinfer-autotune",
    ]
    if language_model_only:
        cmd.append("--language-model-only")
    return env, cmd


T017_TO_V4_DIFF_SUMMARY: tuple[dict[str, str], ...] = (
    {
        "source": "T-017@526ee983 training/a_group_pro5000/stage3_formal.py:298-302,366,371,470-480 & stage2_pilot.py:188-201",
        "v4_target": "v4_config.py + v4_preflight.py + v4_runner.py",
        "change": "Stop trainer launch; replace 4B tutor with /dev/shm/.../Qwen3.8-27B; replace Qwen3.6-27B judge-local with Qwen4-35B-A3B (T-048 vllm-qwen4, BF16, TP=2, 0.90, 32768, served-model-name qwen4-35b-a3b); write interaction YAML via write_v4_interaction_yaml preserving min_teacher_turns_before_eoc=3 and matching student_api_key_env; remove EDUARDO_CONV_DIR=/dev/null.",
    },
    {
        "source": "EduardoRL@e8c89b7 eduardo/eduardo_agent_loop.py::EduardoAgentLoop + veRL v0.7.1 (bec9ef7) agent_loop/tool_agent_loop/interaction_registry/chat_template",
        "v4_target": "v4_runner.py::load_eduardo_agent_loop & run_fixed_teacher_classroom",
        "change": "Instantiate unmodified EduardoAgentLoop with exact veRL 0.7.1 6-arg signature (trainer_config=DictConfigWrap, server_manager, tokenizer, processor, dataset_cls, data_config=DictConfigWrap with apply_chat_template_kwargs.enable_thinking=True), YAML file path via real interaction_registry, and post-init sidecar observer proxy. Requires real tokenizer (raises if omitted).",
    },
    {
        "source": "EduardoRL@e8c89b7 eduardo/process_dataset.py::_row & eduardo_interaction.py::EduardoInteraction",
        "v4_target": "v4_runner.py::run_fixed_teacher_classroom",
        "change": "Called directly unmodified for initial prompt, extra_info, student perspective flip, min_teacher_turns_before_eoc=3 EoC gate, and classroom student turns.",
    },
    {
        "source": "EduardoRL@e8c89b7 eduardo/reward_function.py::eduardo_reward_func (tokenizer=None, matching veRL 0.7.1 naive.py:67-73)",
        "v4_target": "v4_boundary.py + v4_runner.py + v4_store_and_stats.py",
        "change": "Called directly unmodified with tokenizer=None for both online collection and offline disk replay; sidecar recording and T-039 v2 request coalescing attach solely at eduardo.utils._CLIENT_CACHE boundary.",
    },
    {
        "source": "T-039@280285a1 v2 request batching",
        "v4_target": "v4_boundary.py::BoundaryAsyncClient (speedup=off|v2)",
        "change": "Port ONLY identical-request n-coalescing, out-of-order choice alignment, missing/duplicate index rejection, failed-slot retry isolation, and per-vote/per-attempt 1% stop gate.",
    },
)
