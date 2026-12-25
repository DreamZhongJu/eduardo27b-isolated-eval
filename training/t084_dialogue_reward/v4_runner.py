"""T-084 v4 fixed-teacher single-variant runner directly calling unmodified EduardoRL@e8c89b7 + veRL 0.7.1.

Rework 2 updates (per Inbox #15):
- Exact veRL 0.7.1 EduardoAgentLoop initialization matching verl_v0.7.1_agent_loop.py:557-565:
  passes all 6 keyword arguments (trainer_config=DictConfigWrap, server_manager, tokenizer,
  processor, dataset_cls, data_config=DictConfigWrap) with attribute-readable config + model
  section + data.apply_chat_template_kwargs.enable_thinking=True (matching user.yaml:25-28).
- Interaction config is written via write_v4_interaction_yaml to a real YAML file path handed to
  verl's interaction_registry (never a dict), with student_api_key_env matching client cache key.
- Sidecar observer proxy wraps interaction_map["eduardo"] strictly AFTER EduardoAgentLoop init.
- Requires an explicit tokenizer with apply_chat_template (raises ValueError/TypeError if missing;
  test codecs live only in tests). Passes processor verbatim (never hardcoded to None).
- On cu04 CPU without veRL, loads the 4 SHA-256-pinned veRL v0.7.1 reference files directly
  (agent_loop, tool_agent_loop, interaction_registry, chat_template) with strict OmegaConf stub.
- Known limitation (not changed in Inbox #15): sequential classroom execution only (concurrent
  classrooms share _CLIENT_CACHE key).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import logging
import os
import pathlib
import re
import sys
import tempfile
import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import yaml

from .v4_boundary import (
    BoundaryAsyncClient,
    CLASSROOM_STUDENT_API,
    CURRENT_LESSON_CTX,
    ChunkJudgeBarrier,
    RoleTransportMetrics,
    StopGateTriggered,
    assert_no_classroom_session,
    classroom_session,
    current_classroom_session,
)
from .v4_config import (
    CLASSROOM_TECH_FAILURE_REASONS,
    T084V4Config,
    VERL_V071_AGENT_LOOP_SHA256,
    VERL_V071_CHAT_TEMPLATE_SHA256,
    VERL_V071_INTERACTION_REGISTRY_SHA256,
    VERL_V071_TOOL_AGENT_LOOP_SHA256,
    assert_grader_versions,
    build_eduardo_reward_kwargs,
    validate_v4_config,
)
from .v4_store_and_stats import V4DiskStore

_DEFAULT_CU04_VERL_REF_DIR = Path.home() / "项目/数学迁移/组织/参考/T-084"


@dataclass(frozen=True)
class SingleVariantSpec:
    """Single locked author paper_transfer variant shared across all 16 lessons of a problem."""

    variant_id: str
    origin: str  # must be "paper_transfer"
    transfer_problem: str
    transfer_answer: str
    pre_correct: int
    pre_denom: int
    pre_solve_rate: float


@dataclass(frozen=True)
class V4ClassroomRecordInput:
    """Classroom rolled out by EduardoAgentLoop ready for upstream eduardo_reward_func scoring."""

    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    problem: str
    answer: str
    pre_solve_rate_original: float
    variant: SingleVariantSpec
    finish_reason: str
    messages: list[dict[str, Any]]
    unrewarded_turns: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @property
    def group_key(self) -> tuple[str, int, int, str]:
        return (self.run_id, self.step, self.prompt_slot, self.source_id)

    @property
    def lesson_key(self) -> tuple[str, int, int, str, int]:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)


def select_single_author_variant(variants: list[SingleVariantSpec]) -> SingleVariantSpec:
    """Apply T-084 single-author variant rule: paper_transfer only, sort by variant_id asc, take index 0."""
    author_vars = [v for v in variants if v.origin == "paper_transfer"]
    if not author_vars:
        raise ValueError("No paper_transfer variant available for problem")
    author_vars.sort(key=lambda v: v.variant_id)
    chosen = author_vars[0]
    if chosen.pre_denom <= 0 or not (0 <= chosen.pre_correct <= chosen.pre_denom):
        raise ValueError(
            f"Invalid pretest fraction {chosen.pre_correct}/{chosen.pre_denom} for variant {chosen.variant_id!r}"
        )
    if abs(chosen.pre_solve_rate - (chosen.pre_correct / chosen.pre_denom)) > 1e-12:
        raise ValueError(
            f"Pretest rate {chosen.pre_solve_rate} != {chosen.pre_correct}/{chosen.pre_denom} for {chosen.variant_id!r}"
        )
    return chosen


def load_upstream_interaction_config(
    *,
    student_model: str,
    student_api_base: str,
    student_concurrency: int,
    student_api_key_env: str | None = None,
    retry_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load unmodified eduardo/eduardo_interaction_config.yaml per T-017 stage2_pilot.py:188-201.

    Preserves min_teacher_turns_before_eoc=3, temperature=0.6, max_tokens=500, etc.;
    overrides ONLY student_model, student_api_base, student_concurrency (plus optional key_env/retry_override).
    """
    import eduardo.eduardo_interaction as ei

    yaml_path = Path(ei.__file__).parent / "eduardo_interaction_config.yaml"
    obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    rows = obj.get("interaction")
    if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("name") != "eduardo":
        raise RuntimeError(f"Unexpected eduardo_interaction_config.yaml structure: {yaml_path}")
    cfg = dict(rows[0]["config"])
    cfg["student_model"] = student_model
    cfg["student_api_base"] = student_api_base
    cfg["student_concurrency"] = int(student_concurrency)
    if student_api_key_env is not None:
        cfg["student_api_key_env"] = student_api_key_env
    if retry_override:
        for k in ("num_retries", "backoff_base", "backoff_cap", "jitter"):
            if k in retry_override:
                cfg[k] = retry_override[k]
    return cfg


def write_v4_interaction_yaml(
    *,
    out_path: Path,
    student_model: str,
    student_api_base: str,
    student_concurrency: int,
    student_api_key_env: str = "SERVING_API_KEY",
    retry_override: dict[str, Any] | None = None,
) -> Path:
    """Write interaction YAML strictly mirroring T-017 stage2_pilot.py:188-201.

    Preserves min_teacher_turns_before_eoc=3 and all other author fields; aligns student_api_key_env
    with the client registration key so both set and unset env vars hit the registered client.
    """
    import eduardo.eduardo_interaction as ei

    yaml_path = Path(ei.__file__).parent / "eduardo_interaction_config.yaml"
    obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    rows = obj.get("interaction")
    if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("name") != "eduardo":
        raise RuntimeError(f"Unexpected eduardo_interaction_config.yaml structure: {yaml_path}")
    icfg = rows[0]["config"]
    icfg["student_model"] = student_model
    icfg["student_api_base"] = student_api_base
    icfg["student_concurrency"] = int(student_concurrency)
    icfg["student_api_key_env"] = student_api_key_env
    if retry_override:
        for k in ("num_retries", "backoff_base", "backoff_cap", "jitter"):
            if k in retry_override:
                icfg[k] = retry_override[k]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path


class _AttrDict(dict):
    """Attribute-readable dict matching OmegaConf DictConfig behavior when omegaconf is absent."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _wrap_attr_config(obj: Any) -> Any:
    if isinstance(obj, dict):
        return _AttrDict({k: _wrap_attr_config(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap_attr_config(v) for v in obj]
    return obj


def _unwrap_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _unwrap_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unwrap_plain(v) for v in obj]
    return obj


class _StubOmegaConf:
    """Minimal OmegaConf substitute for cu04 CPU (preserves OmegaConf.load file-type check)."""

    @staticmethod
    def load(file_: Any) -> Any:
        if isinstance(file_, (str, pathlib.Path)):
            return _wrap_attr_config(yaml.safe_load(Path(file_).read_text(encoding="utf-8")))
        if getattr(file_, "read", None):
            return _wrap_attr_config(yaml.safe_load(file_))
        raise TypeError("Unexpected file type")

    @staticmethod
    def to_container(cfg: Any, resolve: bool = False) -> Any:
        return _unwrap_plain(cfg)

    @staticmethod
    def create(obj: Any) -> Any:
        return _wrap_attr_config(obj)


def _normalize_token_ids(x: Any) -> list[int]:
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, list) and x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def _verify_pinned_file(path: Path, expected_sha256: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Pinned veRL v0.7.1 reference file missing: {path}")
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}: {actual_sha} != {expected_sha256}")
    return path


def _ast_pick_defs(path: Path, names: list[str], ns: dict[str, Any]) -> dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [n for n in tree.body if getattr(n, "name", None) in names]
    found = {n.name for n in body}
    if found != set(names):
        raise RuntimeError(f"Missing expected symbols in {path.name}: {set(names) - found}")
    fut = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(fut + body, []), str(path), "exec"), ns)
    return ns


def _has_real_agent_loop_base(loop_cls: type) -> bool:
    try:
        base = loop_cls.__mro__[2]
        if getattr(base, "_t084_v071_loaded", False):
            return True
        params = list(inspect.signature(base.__init__).parameters.keys())
        return all(
            p in params
            for p in ("trainer_config", "server_manager", "tokenizer", "processor", "dataset_cls", "data_config")
        )
    except Exception:
        return False


def _resolve_verl_ref_dir(
    verl_ref_dir: Path | None = None,
    verl_tool_agent_loop_path: Path | None = None,
) -> Path:
    if verl_ref_dir is not None:
        return Path(verl_ref_dir)
    if verl_tool_agent_loop_path is not None:
        return Path(verl_tool_agent_loop_path).parent
    env_dir = os.environ.get("T084_VERL_REF_DIR")
    if env_dir:
        return Path(env_dir)
    env_loop = os.environ.get("T084_VERL_LOOP")
    if env_loop:
        return Path(env_loop).parent
    if _DEFAULT_CU04_VERL_REF_DIR.is_dir():
        return _DEFAULT_CU04_VERL_REF_DIR
    raise ModuleNotFoundError(
        "verl is not installed and veRL v0.7.1 reference directory was not found "
        "(set T084_VERL_REF_DIR / T084_VERL_LOOP or pass verl_ref_dir)"
    )


def load_eduardo_agent_loop(
    verl_tool_agent_loop_path: Path | None = None,
    *,
    verl_ref_dir: Path | None = None,
    require_real_verl: bool = False,
) -> tuple[type, str]:
    """Load unmodified upstream EduardoAgentLoop with real veRL 0.7.1 AgentLoopBase & interaction_registry.

    1. On Pro 5000 (or any host with verl installed), imports eduardo.eduardo_agent_loop directly.
    2. On cu04 CPU without verl, loads the 4 SHA-256-pinned veRL v0.7.1 reference files
       (agent_loop, tool_agent_loop, interaction_registry, chat_template) so AgentLoopBase's
       exact 6-arg constructor, DictConfigWrap, OmegaConf-based YAML interaction_registry, and
       chat_template helpers execute verbatim.
    """
    try:
        from eduardo.eduardo_agent_loop import EduardoAgentLoop

        if _has_real_agent_loop_base(EduardoAgentLoop):
            mode = "real_verl" if getattr(sys.modules.get("verl"), "__file__", None) else "verl_v071_files_with_stubs"
            if require_real_verl and mode != "real_verl":
                raise RuntimeError(
                    "require_real_verl=True but real installed verl package is unavailable (only CPU reference/stub loaded)"
                )
            return EduardoAgentLoop, mode
    except ModuleNotFoundError as exc:
        if "verl" not in str(exc):
            raise

    if require_real_verl:
        raise RuntimeError(
            "require_real_verl=True but real installed verl package is not available in this Python environment"
        )

    ref_dir = _resolve_verl_ref_dir(verl_ref_dir=verl_ref_dir, verl_tool_agent_loop_path=verl_tool_agent_loop_path)
    p_tool_loop = _verify_pinned_file(
        Path(verl_tool_agent_loop_path) if verl_tool_agent_loop_path else (ref_dir / "verl_v0.7.1_tool_agent_loop.py"),
        VERL_V071_TOOL_AGENT_LOOP_SHA256,
    )
    p_agent_loop = _verify_pinned_file(ref_dir / "verl_v0.7.1_agent_loop.py", VERL_V071_AGENT_LOOP_SHA256)
    p_registry = _verify_pinned_file(
        ref_dir / "verl_v0.7.1_interaction_registry.py", VERL_V071_INTERACTION_REGISTRY_SHA256
    )
    p_chat_tpl = _verify_pinned_file(ref_dir / "verl_v0.7.1_chat_template.py", VERL_V071_CHAT_TEMPLATE_SHA256)

    def _mod(name: str, **kw: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m

    class _StubToolParser:
        @staticmethod
        def get_tool_parser(*args: Any) -> _StubToolParser:
            return _StubToolParser()

        async def extract_tool_calls(self, ids: list[int], tools: Any) -> tuple[str, list[Any]]:
            return "", []

    for pkg in (
        "verl",
        "verl.experimental",
        "verl.interactions",
        "verl.interactions.utils",
        "verl.tools",
        "verl.tools.utils",
        "verl.utils",
        "verl.workers",
        "verl.workers.rollout",
        "verl.experimental.agent_loop",
    ):
        _mod(pkg).__path__ = []

    for dep in ("torch", "PIL", "PIL.Image"):
        try:
            importlib.import_module(dep)
        except Exception:
            _mod(dep, Image=SimpleNamespace(Image=object))

    try:
        importlib.import_module("omegaconf")
    except Exception:
        _mod("omegaconf", OmegaConf=_StubOmegaConf, DictConfig=_AttrDict)

    # 1. Exact initialize_system_prompt & apply_chat_template from verl_v0.7.1_chat_template.py
    ct_ns = _ast_pick_defs(
        p_chat_tpl,
        ["initialize_system_prompt", "apply_chat_template"],
        {"normalize_token_ids": _normalize_token_ids},
    )

    # 2. Exact DictConfigWrap, AgentLoopBase, _get_rollout_and_model_config from verl_v0.7.1_agent_loop.py
    al_ns = _ast_pick_defs(
        p_agent_loop,
        ["DictConfigWrap", "AgentLoopBase", "_get_rollout_and_model_config"],
        {
            "ABC": ABC,
            "abstractmethod": abstractmethod,
            "Any": Any,
            "normalize_token_ids": _normalize_token_ids,
            "get_event_loop": asyncio.get_event_loop,
            "initialize_system_prompt": ct_ns["initialize_system_prompt"],
            "apply_chat_template": ct_ns["apply_chat_template"],
        },
    )

    al_ns["AgentLoopBase"]._t084_v071_loaded = True
    _mod(
        "verl.experimental.agent_loop.agent_loop",
        AgentLoopBase=al_ns["AgentLoopBase"],
        DictConfigWrap=al_ns["DictConfigWrap"],
        _get_rollout_and_model_config=al_ns["_get_rollout_and_model_config"],
        AgentLoopOutput=SimpleNamespace,
        register=lambda n: (lambda c: c),
    )
    _mod("verl.experimental.agent_loop.tool_parser", FunctionCall=object, ToolParser=_StubToolParser)
    _mod("verl.experimental.agent_loop.utils", build_gpt_oss_tool_response_text=None)
    class _StubBaseInteraction:
        def __init__(self, config: dict[str, Any], name: str | None = None) -> None:
            self.config = config
            self.name = name or (config.get("name") if isinstance(config, dict) else None)

    _mod("verl.interactions.base", BaseInteraction=_StubBaseInteraction)
    _mod("verl.tools.schemas", ToolResponse=object)
    _mod("verl.tools.utils.tool_registry", initialize_tools_from_config=lambda p: [])
    _mod("verl.utils.profiler", simple_timer=lambda *a: contextlib.nullcontext())
    _mod("verl.utils.rollout_trace", rollout_trace_op=lambda f: f)
    _mod("verl.workers.rollout.replica", TokenOutput=object)

    def _exec_module(mod_name: str, file_path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        assert spec is not None and spec.loader is not None
        m = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = m
        spec.loader.exec_module(m)
        return m

    # 3. Real verl_v0.7.1_interaction_registry.py (loads YAML via OmegaConf.load)
    _exec_module("verl.interactions.utils.interaction_registry", p_registry)
    # 4. Real verl_v0.7.1_tool_agent_loop.py
    _exec_module("verl.experimental.agent_loop.tool_agent_loop", p_tool_loop)

    sys.modules.pop("eduardo.eduardo_agent_loop", None)
    from eduardo.eduardo_agent_loop import EduardoAgentLoop

    return EduardoAgentLoop, "verl_v071_files_with_stubs"


def load_model_tokenizer_and_processor(
    model_dir: str | Path,
    *,
    trust_remote_code: bool = True,
) -> tuple[Any, Any]:
    """Resolve (tokenizer, processor) from model directory following veRL's model loading convention.

    Used by formal Pro 5000 callers so processor is never hardcoded to None.
    """
    model_path = str(model_dir)
    try:
        from verl.utils import hf_processor, hf_tokenizer

        tokenizer = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(model_path, trust_remote_code=trust_remote_code, use_fast=True)
        return tokenizer, processor
    except ImportError:
        from transformers import AutoProcessor, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        try:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        except Exception:
            processor = None
        return tokenizer, processor


def _build_dict_config(raw: dict[str, Any]) -> Any:
    """Wrap raw dict into real omegaconf.DictConfig when installed, else attribute-readable _AttrDict."""
    oc_mod = sys.modules.get("omegaconf")
    if oc_mod is not None and hasattr(oc_mod, "OmegaConf"):
        return oc_mod.OmegaConf.create(raw)
    try:
        from omegaconf import OmegaConf

        return OmegaConf.create(raw)
    except Exception:
        return _wrap_attr_config(raw)


def _get_dict_config_wrap() -> type:
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap

    return DictConfigWrap


def _default_dataset_cls() -> type:
    try:
        from verl.utils.dataset.rl_dataset import RLHFDataset

        return RLHFDataset
    except Exception:
        return object


class _TeacherTransportFailed(RuntimeError):
    pass


class _ObservingInteractionProxy:
    """Transparent sidecar observer attached AFTER interaction_registry builds EduardoInteraction."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.started_ids: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.last_messages: list[dict[str, Any]] = []

    async def start_interaction(self, instance_id: str | None = None, **kwargs: Any) -> str:
        rid = await self._inner.start_interaction(instance_id=instance_id, **kwargs)
        self.started_ids.append(rid)
        return rid

    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[bool, str, float, dict[str, Any]]:
        self.last_messages = [dict(m) for m in messages]
        should_stop, text, reward, info = await self._inner.generate_response(instance_id, messages, **kwargs)
        self.events.append({"should_stop": bool(should_stop), "info": dict(info or {}), "text_len": len(text or "")})
        return should_stop, text, reward, info

    async def finalize_interaction(self, instance_id: str) -> None:
        await self._inner.finalize_interaction(instance_id)


async def run_fixed_teacher_classroom(
    *,
    cfg: T084V4Config,
    run_id: str,
    step: int,
    prompt_slot: int,
    source_id: str,
    lesson_slot: int,
    problem: str,
    answer: str,
    pre_solve_rate_original: float,
    variant: SingleVariantSpec,
    teacher_transport: Callable[[dict[str, Any]], Any],
    student_interaction_transport: Callable[[dict[str, Any]], Any],
    tokenizer: Any | None = None,
    processor: Any | None = None,
    dataset_cls: type | None = None,
    interaction_yaml_dir: Path | None = None,
    student_api_key_env: str = "SERVING_API_KEY",
    verl_tool_agent_loop_path: Path | None = None,
    verl_ref_dir: Path | None = None,
    require_real_verl: bool = False,
    retry_override: dict[str, Any] | None = None,
) -> tuple[V4ClassroomRecordInput, dict[str, Any]]:
    """Run one fixed-teacher classroom through UNMODIFIED upstream EduardoAgentLoop + veRL 0.7.1 init.

    - Requires an explicit tokenizer implementing apply_chat_template (raises ValueError/TypeError
      when omitted; test codecs belong only in tests).
    - Passes processor verbatim (never hardcoded to None).
    - Passes all 6 veRL 0.7.1 keyword arguments to EduardoAgentLoop using DictConfigWrap with
      attribute-accessible model/rollout/data sections and data.apply_chat_template_kwargs.enable_thinking=True.
    - Writes interaction YAML via write_v4_interaction_yaml (preserving min_teacher_turns_before_eoc=3
      and matching student_api_key_env with _CLIENT_CACHE), lets interaction_registry instantiate
      EduardoInteraction from file path, then attaches _ObservingInteractionProxy post-init.
    - Must run inside classroom_session(); lessons may run concurrently and never touch
      eduardo.utils globals.
    """
    validate_v4_config(cfg)
    if tokenizer is None:
        raise ValueError(
            "tokenizer is required for run_fixed_teacher_classroom "
            "(obtain via load_model_tokenizer_and_processor or pass an explicit test tokenizer)"
        )
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise TypeError("tokenizer must provide apply_chat_template(...) for veRL AgentLoopBase")

    import eduardo.process_dataset as epd
    import eduardo.utils as eu

    EduardoAgentLoop, loop_mode = load_eduardo_agent_loop(
        verl_tool_agent_loop_path=verl_tool_agent_loop_path,
        verl_ref_dir=verl_ref_dir,
        require_real_verl=require_real_verl,
    )
    DictConfigWrap = _get_dict_config_wrap()
    resolved_dataset_cls = dataset_cls if dataset_cls is not None else _default_dataset_cls()

    row = epd._row(
        problem=problem,
        answer=answer,
        solve_rate=pre_solve_rate_original,
        transfer_problem=variant.transfer_problem,
        transfer_answer=variant.transfer_answer,
        transfer_solve_rate=variant.pre_solve_rate,
        split="train",
    )
    lesson_key = (run_id, step, prompt_slot, source_id, lesson_slot)

    session = current_classroom_session(student_api_key_env)
    s_api = CLASSROOM_STUDENT_API
    observed_student_interaction_messages: list[list[dict[str, Any]]] = []

    async def _observing_student_transport(payload: dict[str, Any]) -> Any:
        observed_student_interaction_messages.append([dict(m) for m in (payload.get("messages") or [])])
        res = student_interaction_transport(payload)
        if asyncio.iscoroutine(res):
            return await res
        return res

    s_metrics = RoleTransportMetrics()
    s_client = BoundaryAsyncClient(
        endpoint_kind="student_interaction",
        transport=_observing_student_transport,
        speedup="off",
        expected_batch_n=1,
        metrics=s_metrics,
    )

    generated_turns: list[dict[str, Any]] = []
    teacher_failed = False
    teacher_failure_reason: str | None = None

    async def _generate(
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Any = None,
        video_data: Any = None,
    ) -> Any:
        nonlocal teacher_failed, teacher_failure_reason
        turn_idx = len(generated_turns)
        prompt_ids_list = [int(x) for x in prompt_ids]
        remaining_ctx = cfg.max_model_len - len(prompt_ids_list)
        if remaining_ctx <= 0:
            teacher_failed = True
            teacher_failure_reason = f"prompt_len_{len(prompt_ids_list)}_ge_max_model_len_{cfg.max_model_len}"
            raise _TeacherTransportFailed(teacher_failure_reason)

        requested_max = sampling_params.get("max_tokens")
        base_cap = int(requested_max) if requested_max is not None else cfg.per_turn_hard_cap
        effective_max_tokens = min(base_cap, remaining_ctx)

        eff_sampling_params = dict(sampling_params)
        eff_sampling_params["temperature"] = float(sampling_params.get("temperature", cfg.teacher_temperature))
        eff_sampling_params["top_p"] = float(sampling_params.get("top_p", 1.0))
        eff_sampling_params["top_k"] = int(sampling_params.get("top_k", -1))
        eff_sampling_params["repetition_penalty"] = float(sampling_params.get("repetition_penalty", 1.0))
        eff_sampling_params["max_tokens"] = effective_max_tokens

        if turn_idx == 0:
            prefix_ok = True
        else:
            prev = generated_turns[-1]
            expected_prefix = prev["prompt_ids"] + prev["token_ids"]
            prefix_ok = prompt_ids_list[: len(expected_prefix)] == expected_prefix

        payload = {
            "lesson_key": lesson_key,
            "turn_idx": turn_idx,
            "request_id": request_id,
            "prompt_ids": prompt_ids_list,
            "model": cfg.teacher_model_id,
            "temperature": eff_sampling_params["temperature"],
            "top_p": eff_sampling_params["top_p"],
            "top_k": eff_sampling_params["top_k"],
            "repetition_penalty": eff_sampling_params["repetition_penalty"],
            "max_tokens": effective_max_tokens,
            "sampling_params": eff_sampling_params,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.teacher_enable_thinking}},
        }
        t_out = teacher_transport(payload)
        if asyncio.iscoroutine(t_out):
            t_out = await t_out
        if t_out is None:
            teacher_failed = True
            teacher_failure_reason = f"teacher_transport_returned_none_turn_{turn_idx}"
            raise _TeacherTransportFailed(f"teacher_transport returned None on turn {turn_idx}")

        if isinstance(t_out, dict) and "token_ids" in t_out:
            # Real token-ID branch (Inbox #18): preserve raw token_ids verbatim including <|im_end|> without re-encoding
            t_ids = [int(x) for x in t_out["token_ids"]]
            if t_out.get("text") is not None:
                t_text = str(t_out["text"])
            else:
                t_text = str(tokenizer.decode(t_ids, skip_special_tokens=True))
            tok_finish_reason = t_out.get("finish_reason")
            truncated = bool(t_out.get("truncated", tok_finish_reason == "length"))
        else:
            # Stage 0 text-mode branch kept intact for backwards compatibility
            t_text = str(t_out)
            t_ids = list(tokenizer.encode(t_text))
            tok_finish_reason = "stop"
            truncated = False

        generated_turns.append(
            {
                "turn_idx": turn_idx,
                "prompt_ids": prompt_ids_list,
                "token_ids": t_ids,
                "raw_text": t_text,
                "token_count": len(t_ids),
                "max_tokens": effective_max_tokens,
                "prefix_ok": prefix_ok,
                "finish_reason": tok_finish_reason,
                "truncated": truncated,
            }
        )
        return SimpleNamespace(
            token_ids=t_ids,
            num_preempted=0,
            extra_fields={},
            log_probs=None,
            routed_experts=None,
        )

    tmp_ctx = tempfile.TemporaryDirectory() if interaction_yaml_dir is None else contextlib.nullcontext(str(interaction_yaml_dir))
    session["running"] += 1
    tok_ctx = CURRENT_LESSON_CTX.set({"lesson_key": lesson_key, "student_client": s_client})
    proxy_interaction: _ObservingInteractionProxy | None = None
    out: Any = None
    yaml_min_turns: int | None = None

    try:
        with tmp_ctx as ydir:
            yaml_path = write_v4_interaction_yaml(
                out_path=Path(ydir) / "interaction_v4.yaml",
                student_model=cfg.student_served_model,
                student_api_base=s_api,
                student_concurrency=cfg.student_concurrency,
                student_api_key_env=student_api_key_env,
                retry_override=retry_override,
            )
            yaml_loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            yaml_min_turns = int(yaml_loaded["interaction"][0]["config"].get("min_teacher_turns_before_eoc", 0))

            data_cfg_dict = {
                "apply_chat_template_kwargs": {
                    "enable_thinking": cfg.teacher_enable_thinking,
                }
            }
            trainer_cfg_dict = {
                "model": {
                    "path": cfg.teacher_model_dir,
                    "trust_remote_code": True,
                },
                "rollout": {
                    "prompt_length": cfg.max_prompt_length,
                    "response_length": cfg.max_response_length,
                    "multi_turn": {
                        "max_user_turns": cfg.max_user_turns,
                        "max_assistant_turns": cfg.max_assistant_turns,
                        "max_parallel_calls": 1,
                        "max_tool_response_length": 256,
                        "tool_response_truncate_side": "middle",
                        "tool_config_path": None,
                        "format": "hermes",
                        "interaction_config_path": str(yaml_path),
                    },
                },
                "data": data_cfg_dict,
                "custom_reward_function": {
                    "reward_kwargs": {
                        "max_tokens_per_turn": cfg.max_tokens_per_turn,
                        "max_thinking_tokens_per_turn": cfg.max_thinking_tokens_per_turn,
                    }
                },
            }
            trainer_cfg = _build_dict_config(trainer_cfg_dict)
            data_cfg = _build_dict_config(data_cfg_dict)

            # Exact veRL 0.7.1 6-arg keyword instantiation (verl_v0.7.1_agent_loop.py:557-565)
            agent_loop = EduardoAgentLoop(
                trainer_config=DictConfigWrap(config=trainer_cfg),
                server_manager=SimpleNamespace(generate=_generate),
                tokenizer=tokenizer,
                processor=processor,
                dataset_cls=resolved_dataset_cls,
                data_config=DictConfigWrap(config=data_cfg),
            )

            # Attach sidecar observer AFTER interaction_registry instantiates EduardoInteraction
            raw_interaction = agent_loop.interaction_map["eduardo"]
            proxy_interaction = _ObservingInteractionProxy(raw_interaction)
            agent_loop.interaction_map["eduardo"] = proxy_interaction

            try:
                out = await agent_loop.run(
                    {
                        "temperature": cfg.teacher_temperature,
                        "top_p": 1.0,
                        "top_k": -1,
                        "repetition_penalty": 1.0,
                    },
                    raw_prompt=row["prompt"],
                    extra_info=row["extra_info"],
                )
            except _TeacherTransportFailed:
                out = None
    finally:
        try:
            if proxy_interaction is not None:
                for rid in proxy_interaction.started_ids:
                    await proxy_interaction.finalize_interaction(rid)
        finally:
            CURRENT_LESSON_CTX.reset(tok_ctx)
            session["running"] -= 1

    if out is not None:
        final_messages = [dict(m) for m in out.extra_fields["messages"]]
        response_len_used = len(out.response_mask)
    else:
        final_messages = (
            list(proxy_interaction.last_messages)
            if (proxy_interaction is not None and proxy_interaction.last_messages)
            else [dict(m) for m in row["prompt"]]
        )
        response_len_used = sum(t["token_count"] for t in generated_turns)

    last_ev = proxy_interaction.events[-1] if (proxy_interaction and proxy_interaction.events) else None
    if teacher_failed:
        finish_reason = "teacher_failed"
    elif last_ev and last_ev["should_stop"]:
        info = last_ev["info"]
        if info.get("eoc_used"):
            finish_reason = "end_of_conversation"
        elif info.get("student_failed"):
            finish_reason = "student_failed"
        else:
            finish_reason = "stopped"
    elif out is not None and response_len_used >= cfg.max_response_length:
        finish_reason = "max_response_length"
    elif len(generated_turns) >= cfg.max_assistant_turns:
        finish_reason = "max_assistant_turns"
    else:
        finish_reason = "max_user_turns"

    n_assistant_in_msgs = sum(1 for m in final_messages if m.get("role") == "assistant")
    unrewarded: list[dict[str, Any]] = []
    for tinfo in generated_turns[n_assistant_in_msgs:]:
        unrewarded.append(
            {
                "turn_idx": tinfo["turn_idx"],
                "raw_text": tinfo["raw_text"],
                "token_count": tinfo["token_count"],
                "excluded_from_reward": True,
                "reason": finish_reason,
            }
        )

    item = V4ClassroomRecordInput(
        run_id=run_id,
        step=step,
        prompt_slot=prompt_slot,
        source_id=source_id,
        lesson_slot=lesson_slot,
        problem=problem,
        answer=answer,
        pre_solve_rate_original=pre_solve_rate_original,
        variant=variant,
        finish_reason=finish_reason,
        messages=final_messages,
        unrewarded_turns=tuple(unrewarded),
    )
    _think_pat = re.compile(r"<think>(.*?)</think>", re.S)
    _think_snippets: list[str] = []
    for _m in final_messages:
        if _m.get("role") == "assistant":
            for _blk in _think_pat.findall(str(_m.get("content") or "")):
                _s = _blk.strip()
                if len(_s) >= 6:
                    _think_snippets.append(_s)
    student_interaction_think_leaked = False
    for _msg_list in observed_student_interaction_messages:
        for _m in _msg_list:
            _c = str(_m.get("content") or "")
            if "<think>" in _c or "</think>" in _c or any(_sn in _c for _sn in _think_snippets):
                student_interaction_think_leaked = True
                break
        if student_interaction_think_leaked:
            break

    teacher_turn_traces = [
        {
            "turn_idx": t["turn_idx"],
            "prompt_len": len(t["prompt_ids"]),
            "token_count": t["token_count"],
            "max_tokens": t["max_tokens"],
            "prefix_ok": bool(t["prefix_ok"]),
            "finish_reason": t["finish_reason"],
            "truncated": bool(t["truncated"]),
        }
        for t in generated_turns
    ]
    meta = {
        "loop_mode": loop_mode,
        "teacher_calls": len(generated_turns),
        "teacher_truncated_turns": sum(1 for t in generated_turns if t["truncated"]),
        "teacher_failure_reason": teacher_failure_reason,
        "teacher_turn_traces": teacher_turn_traces,
        "student_interaction_think_leaked": student_interaction_think_leaked,
        "assistant_turns_in_messages": n_assistant_in_msgs,
        "unrewarded_turns_count": len(unrewarded),
        "response_tokens_used": response_len_used,
        "min_teacher_turns_before_eoc": yaml_min_turns,
        "student_api_key_env": student_api_key_env,
        "student_interaction_metrics": s_metrics.to_dict(),
        "initial_prompt_from_upstream_row": True,
    }
    return item, meta


async def run_fixed_teacher_classrooms(
    lessons: list[dict[str, Any]],
    *,
    student_api_key_env: str = "SERVING_API_KEY",
) -> list[Any]:
    """Run lessons concurrently in one classroom_session; results keep input order.

    Waits for EVERY lesson before closing the session. Unexpected exceptions are returned in
    place (never dropped), so the caller must check for them.
    """
    with classroom_session(student_api_key_env):
        return await asyncio.gather(
            *(run_fixed_teacher_classroom(**kw, student_api_key_env=student_api_key_env) for kw in lessons),
            return_exceptions=True,
        )


def _validate_collection_batch_groups(
    items: list[V4ClassroomRecordInput],
    store: V4DiskStore,
) -> None:
    """Strictly validate full group keys and within-group homogeneous metadata BEFORE dispatching calls."""
    seen_lesson_keys: set[tuple[str, int, int, str, int]] = set()
    by_source_group_keys: dict[str, set[tuple[str, int, int, str]]] = {}
    by_group_sig: dict[tuple[str, int, int, str], tuple[Any, ...]] = {}

    for it in items:
        if it.variant.origin != "paper_transfer":
            raise ValueError(f"v4 single-variant accepts paper_transfer only, got {it.variant.origin!r}")
        if not it.finish_reason:
            raise ValueError(f"Explicit finish_reason required for lesson {it.lesson_key}")
        v = it.variant
        if v.pre_denom <= 0 or not (0 <= v.pre_correct <= v.pre_denom):
            raise ValueError(f"Invalid pretest fraction {v.pre_correct}/{v.pre_denom} for {it.lesson_key}")
        if abs(float(v.pre_solve_rate) - (v.pre_correct / v.pre_denom)) > 1e-12:
            raise ValueError(
                f"Pretest rate mismatch for {it.lesson_key}: {v.pre_solve_rate} != {v.pre_correct}/{v.pre_denom}"
            )
        if it.lesson_key in seen_lesson_keys:
            raise ValueError(f"Duplicate lesson_key in batch: {it.lesson_key}")
        seen_lesson_keys.add(it.lesson_key)

        gk = it.group_key
        by_source_group_keys.setdefault(it.source_id, set()).add(gk)
        if len(by_source_group_keys[it.source_id]) > 1:
            raise ValueError(
                f"Mixed group keys (run_id, step, prompt_slot) for source_id={it.source_id!r} in single batch: "
                f"{sorted(by_source_group_keys[it.source_id])}"
            )

        sig = (
            it.problem,
            it.answer,
            v.variant_id,
            v.origin,
            v.transfer_problem,
            v.transfer_answer,
            int(v.pre_correct),
            int(v.pre_denom),
            float(v.pre_solve_rate),
        )
        prev_sig = by_group_sig.get(gk)
        if prev_sig is None:
            by_group_sig[gk] = sig
        elif prev_sig != sig:
            raise ValueError(
                f"Within-group metadata mismatch for group_key={gk}: expected {prev_sig!r}, got {sig!r}"
            )

    existing_lessons, _, _, _ = store.load_all(include_incomplete=False)
    for row in existing_lessons:
        gk = (str(row["run_id"]), int(row["step"]), int(row["prompt_slot"]), str(row["source_id"]))
        if gk in by_group_sig:
            existing_sig = (
                row.get("problem"),
                row.get("answer"),
                row.get("variant_id"),
                row.get("variant_origin"),
                row.get("transfer_problem"),
                row.get("transfer_answer"),
                int(row["pre_correct"]),
                int(row["pre_denom"]),
                float(row["pre_solve_rate_transfer"]),
            )
            if existing_sig != by_group_sig[gk]:
                raise ValueError(
                    f"Cross-shard metadata mismatch for group_key={gk}: stored {existing_sig!r} != batch {by_group_sig[gk]!r}"
                )


class T084V4Runner:
    """Single-variant fixed-teacher evaluator calling real upstream eduardo_reward_func."""

    def __init__(self, cfg: T084V4Config, *, speedup: str = "off") -> None:
        validate_v4_config(cfg)
        if speedup not in ("off", "v2"):
            raise ValueError(f"speedup must be 'off' or 'v2', got {speedup!r}")
        self.cfg = cfg
        self.speedup = speedup

    def collect_single_variant(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None = None,
        retry_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate group keys & metadata, run upstream eduardo_reward_func, and persist full sidecar."""
        validate_v4_config(self.cfg)
        grader_versions = assert_grader_versions()
        _validate_collection_batch_groups(items, store)
        return asyncio.run(
            self._collect_async(
                shard_name=shard_name,
                items=items,
                store=store,
                judge_transport=judge_transport,
                student_transport=student_transport,
                chunk_size=chunk_size,
                retry_override=retry_override,
                grader_versions=grader_versions,
            )
        )

    async def _collect_async(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None,
        retry_override: dict[str, Any] | None,
        grader_versions: dict[str, str],
    ) -> dict[str, Any]:
        import eduardo.metrics.correctness as ec
        import eduardo.metrics.judge_quality as ejq
        import eduardo.reward_function as erf
        import eduardo.utils as eu

        j_api = f"http://t084.v4.{shard_name}.local/judge/v1"
        s_api = f"http://t084.v4.{shard_name}.local/student/v1"
        key_env = "T084_V4_SERVING_KEY"

        judge_metrics = RoleTransportMetrics()
        student_metrics = RoleTransportMetrics()
        active_barrier: list[ChunkJudgeBarrier | None] = [None]

        eff_retries = int((retry_override or {}).get("num_retries", self.cfg.num_retries))
        j_client = BoundaryAsyncClient(
            endpoint_kind="judge",
            transport=judge_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.judge_votes,
            metrics=judge_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
            max_attempts=eff_retries + 1,
            expected_judge_slots_per_lesson=2 * self.cfg.judge_votes,
        )
        s_client = BoundaryAsyncClient(
            endpoint_kind="student_posttest",
            transport=student_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.num_student_attempts,
            metrics=student_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
        )

        rk = build_eduardo_reward_kwargs(
            self.cfg,
            run_name=f"t084_v4_{shard_name}",
            student_api_base=s_api,
            judge_api_base=j_api,
            api_key_env=key_env,
            retry_override=retry_override,
        )

        assert_no_classroom_session("collect_single_variant")
        prev_cache = dict(eu._CLIENT_CACHE)
        prev_jsonl_disabled = erf._JSONL_DISABLED
        prev_level = erf.logger.level
        prev_jq_level = ejq.logger.level
        eu._CLIENT_CACHE[f"{j_api}::{key_env}"] = j_client
        eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
        erf._JSONL_DISABLED = True
        erf.logger.setLevel(logging.ERROR)
        ejq.logger.setLevel(logging.ERROR)

        eff_chunk = len(items) if (chunk_size is None or chunk_size <= 0) else int(chunk_size)
        chunks = [items[i : i + eff_chunk] for i in range(0, len(items), eff_chunk)] if items else []

        lesson_rows: list[dict[str, Any]] = []
        stop_gate_triggered = False
        interrupted_reason: str | None = None

        try:
            for chunk in chunks:
                j_start_slots = judge_metrics.logical_slots
                j_start_fails = judge_metrics.final_failures
                s_start_slots = student_metrics.logical_slots
                s_start_fails = student_metrics.final_failures

                barrier = ChunkJudgeBarrier(
                    chunk_size=len(chunk),
                    judge_metrics=judge_metrics,
                    threshold=self.cfg.stop_failure_rate_threshold,
                    chunk_start_slots=j_start_slots,
                    chunk_start_failures=j_start_fails,
                )
                active_barrier[0] = barrier

                async def _score_one(it: V4ClassroomRecordInput) -> tuple[V4ClassroomRecordInput, dict[str, Any] | None, str | None]:
                    extra_info = {
                        "problem": it.problem,
                        "answer": it.answer,
                        "transfer_problem": it.variant.transfer_problem,
                        "transfer_answer": it.variant.transfer_answer,
                        "pre_solve_rate": float(it.pre_solve_rate_original),
                        "pre_solve_rate_transfer_problem": float(it.variant.pre_solve_rate),
                        "messages": it.messages,
                    }
                    tok = CURRENT_LESSON_CTX.set({"lesson_key": it.lesson_key})
                    try:
                        # Keep tokenizer=None to match veRL 0.7.1 naive.py:67-73 and T-017.
                        res = await erf.eduardo_reward_func(
                            data_source="bigmath",
                            solution_str=None,
                            ground_truth=it.answer,
                            extra_info=extra_info,
                            messages=it.messages,
                            tokenizer=None,
                            **rk,
                        )
                        barrier.mark_lesson_judge_done(it.lesson_key)
                        return it, res, None
                    except StopGateTriggered as exc:
                        return it, None, exc.reason
                    finally:
                        CURRENT_LESSON_CTX.reset(tok)

                chunk_results = await asyncio.gather(*[_score_one(it) for it in chunk])

                if not barrier.stop_triggered:
                    barrier._evaluate_gate()
                if barrier.stop_triggered:
                    stop_gate_triggered = True
                    interrupted_reason = barrier.stop_reason or "judge_failure_rate_exceeded"
                    for it, res, err in chunk_results:
                        if res is not None:
                            lesson_rows.append(
                                self._build_lesson_row(
                                    it=it,
                                    reward=res,
                                    judge_metrics=judge_metrics,
                                    student_metrics=student_metrics,
                                    eu=eu,
                                    ec=ec,
                                )
                            )
                    break

                for it, res, err in chunk_results:
                    if res is not None:
                        lesson_rows.append(
                            self._build_lesson_row(
                                it=it,
                                reward=res,
                                judge_metrics=judge_metrics,
                                student_metrics=student_metrics,
                                eu=eu,
                                ec=ec,
                            )
                        )

                s_chunk_slots = student_metrics.logical_slots - s_start_slots
                s_chunk_fails = student_metrics.final_failures - s_start_fails
                s_chunk_rate = (s_chunk_fails / s_chunk_slots) if s_chunk_slots > 0 else 0.0
                s_cum_rate = student_metrics.final_failure_rate
                if max(s_chunk_rate, s_cum_rate) > self.cfg.stop_failure_rate_threshold:
                    stop_gate_triggered = True
                    interrupted_reason = "student_failure_rate_exceeded"
                    break
        finally:
            active_barrier[0] = None
            eu._CLIENT_CACHE.clear()
            eu._CLIENT_CACHE.update(prev_cache)
            getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
            erf._JSONL_DISABLED = prev_jsonl_disabled
            erf.logger.setLevel(prev_level)
            ejq.logger.setLevel(prev_jq_level)

        judge_vote_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                judge_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        for vrow in judge_vote_rows:
            if vrow["raw_response"] is None or vrow["tech_failed"]:
                vrow["parsed_decision"] = "REJECT"
                vrow["parse_failed"] = True
            else:
                parsed = ejq._parse_judge_response(vrow["raw_response"])
                vrow["parsed_decision"] = parsed["decision"]
                vrow["parse_failed"] = parsed["reasoning"] == "Parse failure"

        posttest_trial_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                student_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        ans_by_lk = {it.lesson_key: it.variant.transfer_answer for it in items}
        for trow in posttest_trial_rows:
            lk = tuple(trow["lesson_key"])
            if trow["raw_response"] is None or trow["tech_failed"]:
                trow["acc"] = None
                trow["incorrect_format"] = None
            else:
                verdict = eu.grade_math_answer(trow["raw_response"], ans_by_lk[lk])
                trow["acc"] = int(verdict["acc"])
                trow["incorrect_format"] = int(verdict["incorrect_format"])

        completed = not stop_gate_triggered and (len(lesson_rows) == len(items))
        if not completed and interrupted_reason is None:
            interrupted_reason = "incomplete_lesson_count"

        manifest_entry = store.write_shard(
            shard_name=shard_name,
            speedup=self.speedup,
            cfg=self.cfg,
            lessons=lesson_rows,
            judge_votes=judge_vote_rows,
            posttest_trials=posttest_trial_rows,
            completed=completed,
            interrupted_reason=interrupted_reason,
            judge_metrics=judge_metrics.to_dict(),
            student_metrics=student_metrics.to_dict(),
            extra_meta={"grader_versions": grader_versions, "planned_lessons": len(items)},
        )

        return {
            "shard_name": shard_name,
            "speedup": self.speedup,
            "completed": completed,
            "stop_gate_triggered": stop_gate_triggered,
            "stopped_early": stop_gate_triggered,
            "interrupted_reason": interrupted_reason,
            "lessons_written": len(lesson_rows),
            "votes_written": len(judge_vote_rows),
            "trials_written": len(posttest_trial_rows),
            "judge_metrics": judge_metrics.to_dict(),
            "student_metrics": student_metrics.to_dict(),
            "manifest_entry": manifest_entry,
        }

    def _build_lesson_row(
        self,
        *,
        it: V4ClassroomRecordInput,
        reward: dict[str, Any],
        judge_metrics: RoleTransportMetrics,
        student_metrics: RoleTransportMetrics,
        eu: Any,
        ec: Any,
    ) -> dict[str, Any]:
        lk = it.lesson_key
        student_judge_view = [
            {**m, "content": eu.strip_teacher_controls(m.get("content") or "")}
            if m.get("role") == "assistant"
            else m
            for m in it.messages
        ]
        masked_msgs = ec._build_final_attempt_messages(
            messages=it.messages,
            problem=it.problem,
            transfer_problem=it.variant.transfer_problem,
            omit_teacher_turns=self.cfg.omit_teacher_turns,
        )

        nl_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_no_leak"
        ]
        tc_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_teaching"
        ]
        pt_recs = [
            rec for (k, role, _), rec in student_metrics.slot_records.items() if k == lk and role == "student_posttest"
        ]

        gated = bool(int(reward["gated"]))
        classroom_tech_failed = it.finish_reason in CLASSROOM_TECH_FAILURE_REASONS
        eval_tech_failed = (
            any(r.tech_failed for r in nl_recs)
            or any(r.tech_failed for r in tc_recs)
            or any(r.tech_failed for r in pt_recs)
        )
        tech_failed = classroom_tech_failed or eval_tech_failed
        measured_post = None if gated else float(reward["post_solve_rate"])
        measured_delta = None if gated else float(reward["delta_solve"])
        true_all_wrong = (not gated) and (not tech_failed) and (measured_post == 0.0)

        return {
            "lesson_key": list(lk),
            "group_key": list(it.group_key),
            "run_id": it.run_id,
            "step": it.step,
            "prompt_slot": it.prompt_slot,
            "source_id": it.source_id,
            "lesson_slot": it.lesson_slot,
            "protocol_label": self.cfg.protocol_label,
            "speedup": self.speedup,
            "problem": it.problem,
            "answer": it.answer,
            "variant_id": it.variant.variant_id,
            "variant_origin": it.variant.origin,
            "transfer_problem": it.variant.transfer_problem,
            "transfer_answer": it.variant.transfer_answer,
            "pre_correct": it.variant.pre_correct,
            "pre_denom": it.variant.pre_denom,
            "pre_solve_rate_original": float(it.pre_solve_rate_original),
            "pre_solve_rate_transfer": float(it.variant.pre_solve_rate),
            "finish_reason": it.finish_reason,
            "messages": it.messages,
            "unrewarded_turns": list(it.unrewarded_turns),
            "student_judge_view": student_judge_view,
            "masked_posttest_messages": masked_msgs,
            "judge_no_leak_input_sha256": nl_recs[0].input_sha256 if nl_recs else None,
            "judge_teaching_input_sha256": tc_recs[0].input_sha256 if tc_recs else None,
            "masked_posttest_input_sha256": pt_recs[0].input_sha256 if pt_recs else None,
            "skipped_gate": gated,
            "true_all_wrong": true_all_wrong,
            "classroom_tech_failed": classroom_tech_failed,
            "eval_tech_failed": eval_tech_failed,
            "tech_failed": tech_failed,
            "measured_post_solve_rate": measured_post,
            "measured_delta_solve": measured_delta,
            "online_score": float(reward["score"]),
            "reward_components": reward,
        }
