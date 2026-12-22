"""T-077 Stage 3 same-batch Dev-100 evaluation runner & preflight locks (A7 vs B3).

Implements all 5 Stage 3 entry conditions (Inbox #13 & 审核/T-077_阶段2.md):
  1. Weight locks + auto-remerge: locks A7 (T-056 merged shards & adapter 23b4df39...) and B3
     (Stage 2 merged manifest b0b9399c... / shards f2e3be45..., c01261c9... & adapter 97f3f53c...).
     If /dev/shm merged weights are missing, re-merges on CPU from /data adapter + verified base
     and re-asserts exact manifest/shard SHA-256 (refuses to run on any mismatch).
  2. Exact G/W scoring via ``training.routeA_reward.simple_reward.compute_weighted_norm_reward``
     (called through ``score_dialogue_t051_parity``), plus ``verify_t070_a7_gw_parity`` to audit
     bit-exact agreement against stored T-070 / T-053 A7 dialogues.
  3. Byte-exact two-arm config parity (standard 21-line teacher prompt, history_think='keep',
     bf16, Llama-3.1-8B-Instruct student, Qwen4-35B-A3B judge, k=16, chunk_n=8, 4192/16384 cap).
  4. All pre-registered descriptive metrics with explicit denominators (empty-think turn rate,
     spontaneous 4-line per-tag/any/all4 turn & dialogue rates, Phase-II 5 rates, blanked/hit10/
     token_budget/union rates, token telemetry).
  5. Primary contrast ``A7 - B3`` (10,000 paired problem bootstrap, seed=42); smoke and full modes
     are strictly separate (never auto-chained).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from training.routeA_reward.simple_reward import SimpleVariant, allocate_simple_attempts, compute_weighted_norm_reward, wnorm_weight
from training.t056_test500.weights_lock import (
    LOCKED_ADAPTER_SHA256 as A7_LOCKED_ADAPTER_SHA256,
    LOCKED_MERGED_SHARDS as A7_LOCKED_MERGED_SHARDS,
)
from training.t077_state_sft.eval_a7_b3_dev100 import (
    ARMS_T077,
    FORBIDDEN_PROMPT_MARKERS,
    build_cache_key,
    build_interleaved_schedule,
    check_tech_failure_gate,
    summarize_a7_vs_b3,
    validate_arm_routing_and_prompts,
)
from training.t077_state_sft.state_strip import sha256_text
from training.t077_state_sft.train_b3_27b import run_b3_merge, sha256_dir_manifest
from training.t077_state_sft.verify_v4_data_lock import (
    sha256_file,
    verify_a7_adapter_backup,
    verify_base_model_and_lock,
)

# Locked B3 Stage 2 hashes (组织/结果/T-077_阶段2.md)
B3_LOCKED_ADAPTER_SHA256 = "97f3f53c729d677eccb3e105e38dbbc1aaeaaaa3cbd8ac221f94316b0cbc907d"
B3_LOCKED_MERGED_MANIFEST_SHA256 = "b0b9399c15bc6f6450c94bdf9859da08428a481cafd9a398de3522675a9e6c9c"
B3_LOCKED_MERGED_SHARDS: dict[str, str] = {
    "model-00001-of-00002.safetensors": "f2e3be4504722427b328df4a885abc96ab75ef1938f50cd3d17883b790635d6e",
    "model-00002-of-00002.safetensors": "c01261c91c4144c54d21ce1b2e9fdf10e9c62c9416f09dc5437f278f8ecdea7c",
}
LOCKED_LLAMA8B_CONFIG_SHA256 = "29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e"
LOCKED_BASE_MANIFEST_SHA256 = "9f5cbd0bd4c37ccb4766f87430f1ffa733179bab34032bacb7b76c0812f43b1f"

STAGE3_SHARED_PROTOCOL: dict[str, Any] = {
    "dtype": "bfloat16",
    "history_think": "keep",
    "enable_thinking": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "min_turns": 3,
    "max_turns": 10,
    "turn_max_tokens": 4192,
    "dialogue_token_budget": 16384,
    "student_model_name": "Meta-Llama-3.1-8B-Instruct",
    "judge_model_name": "Qwen4-35B-A3B",
    "student_posttest_k": 16,
    "student_posttest_chunk_n": 8,
    "omit_teacher_turns": True,
    "gate_num_votes": 3,
    "use_protocol_addon": False,
    "use_external_memory": False,
}

_ARM_SPECIFIC_KEYS = frozenset({"arm_id", "model_path", "served_model_name", "endpoint", "weight_sha256"})


def _verify_shards(model_dir: Path, expected_shards: Mapping[str, str]) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {}
    ok = True
    for name, exp in expected_shards.items():
        p = Path(model_dir) / name
        if not p.is_file():
            details[name] = {"exists": False, "expected": exp, "actual": None, "ok": False}
            ok = False
        else:
            got = sha256_file(p)
            m = got == exp
            details[name] = {"exists": True, "expected": exp, "actual": got, "ok": m}
            if not m:
                ok = False
    return ok, details


def verify_or_remerge_arm_weight(
    *,
    arm_id: str,
    merged_dir: Path,
    adapter_dir: Path,
    base_model_dir: Path,
    expected_adapter_sha256: str,
    expected_shards: Mapping[str, str],
    expected_manifest_sha256: Optional[str] = None,
    allow_remerge: bool = True,
    remerge_fn: Optional[Callable[[Path, Path, Path], int]] = None,
) -> dict[str, Any]:
    """Verify A7 or B3 merged weight hashes; re-merge from /data adapter if missing, refuse on mismatch."""
    # 1. Always verify persistent /data adapter backup first
    adapter_file = Path(adapter_dir) / "adapter_model.safetensors"
    if not adapter_file.is_file():
        raise FileNotFoundError(f"{arm_id}: missing persistent adapter backup {adapter_file}")
    got_adapter = sha256_file(adapter_file)
    if got_adapter != expected_adapter_sha256:
        raise ValueError(
            f"{arm_id}: adapter SHA-256 mismatch: expected={expected_adapter_sha256} actual={got_adapter}"
        )

    # 2. Check existing merged dir
    remerged = False
    mdir = Path(merged_dir)
    shards_ok, shard_details = _verify_shards(mdir, expected_shards) if mdir.is_dir() else (False, {})
    manifest_info: Optional[dict[str, Any]] = None
    manifest_ok = True
    if shards_ok and expected_manifest_sha256 is not None:
        manifest_info = sha256_dir_manifest(mdir)
        manifest_ok = manifest_info["manifest_sha256"] == expected_manifest_sha256

    if not (shards_ok and manifest_ok):
        if mdir.is_dir() and any(mdir.iterdir()):
            raise ValueError(
                f"{arm_id}: existing merged_dir {mdir} failed hash check (refusing silent overwrite); "
                f"shards_ok={shards_ok} manifest_ok={manifest_ok}"
            )
        if not allow_remerge:
            raise FileNotFoundError(f"{arm_id}: merged_dir missing at {mdir} and allow_remerge=False")
        # Re-merge on CPU from verified /data adapter + base model
        if remerge_fn is not None:
            rc = remerge_fn(Path(base_model_dir), Path(adapter_dir), mdir)
        else:
            ns = argparse.Namespace(
                base_model=str(base_model_dir),
                adapter_dir=str(adapter_dir),
                merged_dir=str(mdir),
                work_root=str(mdir.parent),
                out_json="",
            )
            rc = run_b3_merge(ns)
        if rc != 0:
            raise RuntimeError(f"{arm_id}: CPU re-merge failed with rc={rc}")
        remerged = True
        shards_ok, shard_details = _verify_shards(mdir, expected_shards)
        if expected_manifest_sha256 is not None:
            manifest_info = sha256_dir_manifest(mdir)
            manifest_ok = manifest_info["manifest_sha256"] == expected_manifest_sha256
        if not (shards_ok and manifest_ok):
            raise ValueError(
                f"{arm_id}: post-remerge hash mismatch! expected_manifest={expected_manifest_sha256} "
                f"got_manifest={manifest_info['manifest_sha256'] if manifest_info else None} shards={shard_details}"
            )

    if manifest_info is None:
        manifest_info = sha256_dir_manifest(mdir)
    return {
        "arm_id": arm_id,
        "ok": True,
        "remerged": remerged,
        "adapter_sha256": got_adapter,
        "merged_dir": str(mdir),
        "merged_realpath": str(mdir.resolve()),
        "manifest_sha256": manifest_info["manifest_sha256"],
        "shards": shard_details,
    }


def build_and_assert_a7_b3_arm_configs(
    *,
    teacher_prompt_template: str,
    a7_model_path: str,
    b3_model_path: str,
    a7_endpoint: str,
    b3_endpoint: str,
    a7_weight_sha256: str,
    b3_weight_sha256: str,
    extra_a7: Optional[Mapping[str, Any]] = None,
    extra_b3: Optional[Mapping[str, Any]] = None,
) -> dict[str, dict[str, Any]]:
    """Construct A7/B3 configs and assert byte-exact parity on all non-weight fields."""
    if not (teacher_prompt_template or "").strip():
        raise ValueError("empty teacher_prompt_template")
    for marker in FORBIDDEN_PROMPT_MARKERS:
        if marker in teacher_prompt_template:
            raise ValueError(f"forbidden protocol marker {marker!r} in Stage 3 teacher_prompt_template")

    base_cfg = {
        **STAGE3_SHARED_PROTOCOL,
        "system_prompt_template": teacher_prompt_template,
        "system_prompt_sha256": sha256_text(teacher_prompt_template),
        "history_policy": "keep",
    }
    cfgs: dict[str, dict[str, Any]] = {
        "A7": {
            **base_cfg,
            **(dict(extra_a7) if extra_a7 else {}),
            "arm_id": "A7",
            "model_path": str(a7_model_path),
            "served_model_name": "tutor-a7-cs-bsp-27b-sft",
            "endpoint": str(a7_endpoint),
            "weight_sha256": str(a7_weight_sha256),
        },
        "B3": {
            **base_cfg,
            **(dict(extra_b3) if extra_b3 else {}),
            "arm_id": "B3",
            "model_path": str(b3_model_path),
            "served_model_name": "tutor-b3-state-stripped-27b-sft",
            "endpoint": str(b3_endpoint),
            "weight_sha256": str(b3_weight_sha256),
        },
    }
    assert_a7_b3_config_parity(cfgs)
    return cfgs


def assert_a7_b3_config_parity(arm_configs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Assert A7 and B3 configs are byte-identical on every non-weight field + pass routing guards."""
    if set(arm_configs.keys()) != set(ARMS_T077):
        raise ValueError(f"arm_configs keys must be {list(ARMS_T077)}, got {sorted(arm_configs.keys())}")
    routing = validate_arm_routing_and_prompts(arm_configs)
    if not routing["ok"]:
        raise ValueError("routing/prompt guard failed: " + "; ".join(routing["errors"]))

    stripped = {}
    for arm_id in ARMS_T077:
        shared = {k: v for k, v in arm_configs[arm_id].items() if k not in _ARM_SPECIFIC_KEYS}
        stripped[arm_id] = json.dumps(shared, sort_keys=True, ensure_ascii=False)
    if stripped["A7"] != stripped["B3"]:
        raise ValueError("A7 and B3 shared configs are NOT byte-identical!")
    return {
        "parity_ok": True,
        "shared_config_sha256": sha256_text(stripped["A7"]),
        "a7_weight_sha256": arm_configs["A7"]["weight_sha256"],
        "b3_weight_sha256": arm_configs["B3"]["weight_sha256"],
    }


def _to_simple_variant(v: Any, idx: int) -> SimpleVariant:
    if isinstance(v, SimpleVariant):
        return v
    p_pre = float(v["p_pre"])
    n_corr = v.get("n_correct_hybrid")
    if n_corr is None:
        n_corr = int(round(p_pre * 16.0))
    return SimpleVariant(
        variant_id=str(v.get("variant_id") or v.get("variant_key") or f"v{idx}"),
        problem=str(v.get("problem") or ""),
        answer=str(v.get("answer") or ""),
        p_pre=p_pre,
        n_correct_hybrid=int(n_corr),
        b=v.get("b"),
    )


def compute_gw_via_simple_reward(
    *,
    variants: Sequence[Any],
    per_variant_p_post: Sequence[Optional[float]],
) -> dict[str, Any]:
    """Single sanctioned G/W entry point: delegates strictly to ``simple_reward.compute_weighted_norm_reward``."""
    svs = [_to_simple_variant(v, i) for i, v in enumerate(variants)]
    return compute_weighted_norm_reward(
        variants=svs,
        per_variant_p_post=list(per_variant_p_post),
        u=0.0,
        no_leak="OK",
        teaching="OK",
    )


def _reconstruct_post_sb_from_record(
    rec: Mapping[str, Any],
    prob: Mapping[str, Any],
) -> tuple[Optional[dict[str, Any]], str]:
    """Reconstruct ``post_sb`` (``{"variants": [{"n_scored", "n_correct"}]}``) from a stored record.

    Supports:
      1. ``per_variant_outcomes`` / ``simple_per_variant_outcomes`` (T-051 / T-052 real field:
         list of per-variant 0/1 attempt outcome lists).
      2. ``tier_gw_groups.by_generation_tier`` (T-053 ``dev100_27b_eval.jsonl`` real field when
         each variant sits in a singleton generation tier): uniquely inverts ``wnorm_normalized_gain``
         to exact integer ``n_correct / n_scored`` using ``allocate_simple_attempts(..., 16)``.
    """
    sb_vars = list(prob.get("selfbuilt_variants") or [])
    if not sb_vars:
        return None, "no_variants"

    raw_outs = rec.get("per_variant_outcomes")
    if raw_outs is None:
        raw_outs = rec.get("simple_per_variant_outcomes")
    if isinstance(raw_outs, list) and len(raw_outs) == len(sb_vars):
        variants_post: list[dict[str, int]] = []
        for outs in raw_outs:
            if not isinstance(outs, list):
                return None, "malformed_outcomes"
            sc = [int(x) for x in outs if x is not None]
            variants_post.append({"n_scored": len(sc), "n_correct": sum(sc)})
        return {"variants": variants_post}, "per_variant_outcomes"

    tgroups = rec.get("tier_gw_groups") or {}
    by_gen = tgroups.get("by_generation_tier") or {}
    if isinstance(by_gen, Mapping) and by_gen:
        simple_vars = [
            SimpleVariant(
                variant_id=str(v.get("variant_id") or f"v{i}"),
                problem=str(v.get("problem") or ""),
                answer=str(v.get("answer") or ""),
                p_pre=float(v["p_pre"]),
                n_correct_hybrid=int(
                    v["n_correct_hybrid"]
                    if v.get("n_correct_hybrid") is not None
                    else round(float(v["p_pre"]) * 16.0)
                ),
            )
            for i, v in enumerate(sb_vars)
        ]
        alloc = allocate_simple_attempts(simple_vars, total_attempts=16)
        variants_post = []
        ok_all = True
        for v, ns in zip(sb_vars, alloc):
            gt = str(v.get("generation_tier") or "")
            bucket = by_gen.get(gt)
            if (
                not isinstance(bucket, Mapping)
                or not bucket.get("valid")
                or int(bucket.get("n_vars", 0)) != 1
            ):
                ok_all = False
                break
            delta = float(bucket["g_over_w"])
            p_pre = float(v["p_pre"])
            if delta > 0.0 and p_pre < 1.0:
                p_post = p_pre + delta * (1.0 - p_pre)
            else:
                p_post = p_pre + delta
            nc = int(round(p_post * ns))
            if nc < 0 or nc > ns or abs((nc / float(ns)) - p_post) > 1e-9:
                ok_all = False
                break
            variants_post.append({"n_scored": int(ns), "n_correct": int(nc)})
        if ok_all and len(variants_post) == len(sb_vars):
            return {"variants": variants_post}, "tier_gw_groups_singleton_exact"

    return None, "unsupported_schema"


def verify_t070_a7_gw_parity(
    records: Sequence[Mapping[str, Any]],
    *,
    problems_by_source_id: Mapping[str, Mapping[str, Any]],
    min_checked: int = 50,
    max_records: int = 100,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Recompute G/W via ``score_dialogue_t051_parity`` on stored A7 records and assert bit-exact parity.

    Uses the exact same ``training.cs_bsp_t052.eval_dev100_4b.score_dialogue_t051_parity`` entry point
    as live Stage 3 evaluation. Requires ``n_checked >= min_checked`` (default 50) and ``n_mismatches == 0``
    within ``tol`` (default ``1e-12``).
    """
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    checked = 0
    mismatches = 0
    max_abs_diff = 0.0
    mode_counts: dict[str, int] = {}
    skipped_counts: dict[str, int] = {}

    for rec in records:
        if checked >= int(max_records):
            break
        arm = str(rec.get("arm_id") or "")
        if arm and arm not in ("A7", "CS-BSP-27B-SFT"):
            continue
        if not rec.get("wnorm_valid", True):
            skipped_counts["invalid_wnorm"] = skipped_counts.get("invalid_wnorm", 0) + 1
            continue
        stored_gw = rec.get("wnorm_g_over_w", rec.get("tiered_gw"))
        if stored_gw is None:
            skipped_counts["missing_wnorm_g_over_w"] = skipped_counts.get("missing_wnorm_g_over_w", 0) + 1
            continue
        sid = str(rec.get("source_id") or "")
        prob = problems_by_source_id.get(sid)
        if prob is None:
            skipped_counts["missing_problem"] = skipped_counts.get("missing_problem", 0) + 1
            continue
        post_sb, mode = _reconstruct_post_sb_from_record(rec, prob)
        if post_sb is None:
            skipped_counts[mode] = skipped_counts.get(mode, 0) + 1
            continue

        recomp = score_dialogue_t051_parity(prob, post_sb, None)
        diffs = [abs(float(recomp["wnorm_g_over_w"]) - float(stored_gw))]
        if rec.get("wnorm_g") is not None:
            diffs.append(abs(float(recomp["wnorm_g"]) - float(rec["wnorm_g"])))
        if rec.get("wnorm_w") is not None:
            diffs.append(abs(float(recomp["wnorm_w"]) - float(rec["wnorm_w"])))
        diff = max(diffs)
        if diff > max_abs_diff:
            max_abs_diff = diff
        if diff > float(tol):
            mismatches += 1
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        checked += 1

    ok = (checked >= int(min_checked)) and (mismatches == 0)
    return {
        "ok": ok,
        "n_checked": checked,
        "min_checked": int(min_checked),
        "n_mismatches": mismatches,
        "max_abs_diff": max_abs_diff,
        "tol": float(tol),
        "source_modes": mode_counts,
        "skipped": skipped_counts,
        "scorer": "training.cs_bsp_t052.eval_dev100_4b.score_dialogue_t051_parity",
    }


def _cmd_preflight(a: argparse.Namespace) -> int:
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
    from training.t070_csbsp_supplement.live_rollout import verify_qwen4_weight_lock

    base = Path(a.base)
    qwen_base = Path(a.base_model)
    a7_merged = Path(a.a7_merged_dir)
    a7_adapter = Path(a.a7_adapter_dir)
    b3_merged = Path(a.b3_merged_dir)
    b3_adapter = Path(a.b3_adapter_dir)
    qwen4_dir = Path(a.qwen4_dir)
    llama_dir = Path(a.student_dir)

    # 1. Base model & Llama-8B & Qwen4
    base_res = verify_base_model_and_lock(
        qwen_base,
        manifest_lock_path=Path(a.base_manifest_lock) if a.base_manifest_lock else None,
    )
    if base_res["manifest_sha256"] != LOCKED_BASE_MANIFEST_SHA256:
        raise ValueError(
            f"base_manifest_sha256 mismatch: expected={LOCKED_BASE_MANIFEST_SHA256} actual={base_res['manifest_sha256']}"
        )
    llama_cfg = llama_dir / "config.json"
    if not llama_cfg.is_file() or sha256_file(llama_cfg) != LOCKED_LLAMA8B_CONFIG_SHA256:
        raise ValueError(f"Llama-3.1-8B-Instruct config.json mismatch at {llama_cfg}")
    qwen4_res = verify_qwen4_weight_lock(qwen4_dir=qwen4_dir)
    if not qwen4_res.get("qwen4_ok", False):
        raise ValueError(f"Qwen4 weight lock failed: {qwen4_res}")

    # 2. A7 & B3 merged weights (auto-remerge from /data adapter if missing & allowed)
    a7_res = verify_or_remerge_arm_weight(
        arm_id="A7",
        merged_dir=a7_merged,
        adapter_dir=a7_adapter,
        base_model_dir=qwen_base,
        expected_adapter_sha256=A7_LOCKED_ADAPTER_SHA256,
        expected_shards=A7_LOCKED_MERGED_SHARDS,
        expected_manifest_sha256=None,
        allow_remerge=bool(a.allow_remerge),
    )
    b3_res = verify_or_remerge_arm_weight(
        arm_id="B3",
        merged_dir=b3_merged,
        adapter_dir=b3_adapter,
        base_model_dir=qwen_base,
        expected_adapter_sha256=B3_LOCKED_ADAPTER_SHA256,
        expected_shards=B3_LOCKED_MERGED_SHARDS,
        expected_manifest_sha256=B3_LOCKED_MERGED_MANIFEST_SHA256,
        allow_remerge=bool(a.allow_remerge),
    )

    # 3. Byte-exact two-arm config parity
    tmpl, _ = load_author_teacher_prompt_template()
    cfgs = build_and_assert_a7_b3_arm_configs(
        teacher_prompt_template=tmpl,
        a7_model_path=str(a7_merged),
        b3_model_path=str(b3_merged),
        a7_endpoint="http://127.0.0.1:8001/v1",
        b3_endpoint="http://127.0.0.1:8002/v1",
        a7_weight_sha256=a7_res["manifest_sha256"],
        b3_weight_sha256=b3_res["manifest_sha256"],
    )
    parity = assert_a7_b3_config_parity(cfgs)

    # 4. Pretest checkpoint key count (278 keys)
    from training.t049_test_sw.pretest import load_pretest_ckpt

    pretest_path = Path(a.pretest_ckpt)
    pretest_map = load_pretest_ckpt(pretest_path)
    if len(pretest_map) != int(a.expect_pretest_keys):
        raise ValueError(f"pretest_ckpt has {len(pretest_map)} keys, expected {a.expect_pretest_keys}")

    # 5. MANDATORY stored A7 G/W bit-exact parity check via score_dialogue_t051_parity (exit 2 on missing or n_checked < 50)
    a7_ref_path = Path(a.t070_a7_jsonl) if a.t070_a7_jsonl else None
    if a7_ref_path is None or not a7_ref_path.is_file():
        print(f"ERROR: missing required stored A7 JSONL for G/W parity check: {a.t070_a7_jsonl!r}")
        print("status: T077_STAGE3_PREFLIGHT_FAIL")
        print("rc: 2")
        return 2

    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
    )
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

    preflight_work_dir = (
        Path(a.out_json).resolve().parent
        if a.out_json
        else (Path(a.base) / "runs/t077_state_sft_v1/stage3_preflight_tmp")
    )
    preflight_work_dir.mkdir(parents=True, exist_ok=True)
    _seed_t051_author_lookup_cache(Path(a.base), preflight_work_dir)
    ds = load_t051_dev100_dataset(
        base=Path(a.base),
        run_dir=preflight_work_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
    problems_by_sid = {str(p["source_id"]): p for p in problems}
    rows = [
        json.loads(ln)
        for ln in a7_ref_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    t070_parity = verify_t070_a7_gw_parity(
        rows,
        problems_by_source_id=problems_by_sid,
        min_checked=50,
        max_records=100,
        tol=1e-12,
    )
    print(
        f"a7_gw_parity: ok={t070_parity['ok']} n_checked={t070_parity['n_checked']} "
        f"n_mismatches={t070_parity['n_mismatches']} max_abs_diff={t070_parity['max_abs_diff']:.3e} "
        f"source_modes={t070_parity['source_modes']} scorer={t070_parity['scorer']}"
    )
    if not t070_parity["ok"]:
        print(f"ERROR: A7 G/W parity check failed (require ok=True, n_checked>=50, n_mismatches=0): {t070_parity}")
        print("status: T077_STAGE3_PREFLIGHT_FAIL")
        print("rc: 2")
        return 2

    out_payload = {
        "status": "T077_STAGE3_PREFLIGHT_PASS",
        "base_model": base_res,
        "a7_weight": a7_res,
        "b3_weight": b3_res,
        "qwen4_lock": qwen4_res,
        "llama8b_config_sha256": LOCKED_LLAMA8B_CONFIG_SHA256,
        "config_parity": parity,
        "pretest_keys": len(pretest_map),
        "t070_a7_gw_parity": t070_parity,
    }
    if a.out_json:
        p = Path(a.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2, sort_keys=True)

    print("status: T077_STAGE3_PREFLIGHT_PASS")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"a7_manifest_sha256: {a7_res['manifest_sha256']} (remerged={a7_res['remerged']})")
    print(f"b3_manifest_sha256: {b3_res['manifest_sha256']} (remerged={b3_res['remerged']})")
    print(f"shared_config_sha256: {parity['shared_config_sha256']}")
    print(f"pretest_keys: {len(pretest_map)}")
    print(f"t070_a7_gw_parity: {t070_parity}")
    return 0


def _count_turn_tokens(messages: Sequence[Mapping[str, Any]], tokenizer: Any) -> dict[str, int]:
    think_toks = 0
    vis_toks = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = str(m.get("content") or "")
        if "</think>" in c:
            th, vis = c.split("</think>", 1)
            th = th.replace("<think>", "").strip()
            vis = vis.strip()
        else:
            th, vis = c.replace("<think>", "").strip(), ""
        if th:
            think_toks += len(tokenizer.encode(th, add_special_tokens=False))
        if vis:
            vis_toks += len(tokenizer.encode(vis, add_special_tokens=False))
    return {"thinking_tokens": think_toks, "visible_tokens": vis_toks}


def _extract_per_variant_outcomes(post: Mapping[str, Any]) -> list[list[int]]:
    """Convert ``evaluate_student_variants_batched`` output to T-051 ``per_variant_outcomes``."""
    out: list[list[int]] = []
    for v in post.get("variants") or []:
        ns = int(v.get("n_scored", 0))
        nc = int(v.get("n_correct", 0))
        if ns <= 0:
            out.append([])
        else:
            nc_clamped = max(0, min(ns, nc))
            out.append([1] * nc_clamped + [0] * (ns - nc_clamped))
    return out


def _compute_tiered_raw_pre_post(
    prob: Mapping[str, Any],
    post_sb: Mapping[str, Any],
) -> tuple[float, float]:
    """Compute dialogue-level Tiered-HW pre/post raw solve rates (weighted by ``wnorm_weight``)."""
    sb_vars = list(prob.get("selfbuilt_variants") or [])
    post_vars = list(post_sb.get("variants") or [])
    w_sum_pre = 0.0
    num_pre = 0.0
    raw_pres: list[float] = []
    w_sum_post = 0.0
    num_post = 0.0
    raw_posts: list[float] = []
    for i, v in enumerate(sb_vars):
        p_pre = float(v["p_pre"])
        n_hyb = int(
            v["n_correct_hybrid"]
            if v.get("n_correct_hybrid") is not None
            else round(p_pre * 16.0)
        )
        w = float(wnorm_weight(n_hyb))
        raw_pres.append(p_pre)
        w_sum_pre += w
        num_pre += w * p_pre
        if i < len(post_vars):
            ns = int(post_vars[i].get("n_scored", 0))
            nc = int(post_vars[i].get("n_correct", 0))
            if ns > 0:
                pp = float(nc) / float(ns)
                raw_posts.append(pp)
                w_sum_post += w
                num_post += w * pp
    pre_val = (num_pre / w_sum_pre) if w_sum_pre > 0.0 else (sum(raw_pres) / max(1, len(raw_pres)))
    post_val = (num_post / w_sum_post) if w_sum_post > 0.0 else (sum(raw_posts) / max(1, len(raw_posts)))
    return float(pre_val), float(post_val)


def build_stage3_dialogue_record(
    *,
    arm_id: str,
    sid: str,
    d_idx: int,
    cache_key: str,
    prob: Mapping[str, Any],
    roll: Mapping[str, Any],
    post_sb: Mapping[str, Any],
    post_auth: Optional[Mapping[str, Any]],
    gate: Mapping[str, Any],
    scores: Mapping[str, Any],
    tok_est: Mapping[str, int],
    calls_n: int,
    fails_n: int,
) -> dict[str, Any]:
    """Build one persisted Stage 3 JSONL record from real ``rollout_27b_dialogue`` & posttest outputs."""
    finish_reason = str(roll["finish_reason"])
    truncated_seq = bool(roll["truncated_seq"])
    hit_10 = bool(roll["hit_10"])
    stopped_by_token_budget = bool(truncated_seq or finish_reason in ("token_budget", "context_length"))
    teacher_turns = int(roll.get("teacher_turns", roll.get("tutor_turns", 0)))
    tutor_turns = int(roll.get("tutor_turns", teacher_turns))
    conv_toks_final = int(roll["conversation_tokens_final"])
    think_toks = int(roll.get("thinking_tokens_total", tok_est["thinking_tokens"]))
    vis_toks = int(roll.get("visible_tokens_total", tok_est["visible_tokens"]))
    per_var_outcomes = _extract_per_variant_outcomes(post_sb)
    auth_outcomes = _extract_per_variant_outcomes(post_auth) if post_auth is not None else None
    tiered_pre, tiered_post = _compute_tiered_raw_pre_post(prob, post_sb)
    edu_pre = scores.get("author_transfer_p_pre")
    edu_post = scores.get("author_transfer_p_post")
    if edu_pre is None and prob.get("author_variant") is not None:
        edu_pre = float(prob["author_variant"]["p_pre"])
    if edu_post is None and post_auth is not None:
        av_list = list(post_auth.get("variants") or [])
        if av_list and int(av_list[0].get("n_scored", 0)) > 0:
            edu_post = float(av_list[0]["n_correct"]) / float(av_list[0]["n_scored"])

    return {
        "arm_id": arm_id,
        "source_id": sid,
        "dialogue_idx": int(d_idx),
        "cache_key": cache_key,
        "history_think": "keep",
        **scores,
        "tiered_gw": float(scores["wnorm_g_over_w"]),
        "tiered_pre": float(tiered_pre),
        "tiered_post": float(tiered_post),
        "eduardo_g": float(scores.get("author_transfer_g") or 0.0),
        "eduardo_pre": float(edu_pre) if edu_pre is not None else None,
        "eduardo_post": float(edu_post) if edu_post is not None else None,
        "per_variant_outcomes": per_var_outcomes,
        "author_per_variant_outcomes": auth_outcomes,
        "ever_solved": bool(roll["ever_solved"]),
        "solved_turn": roll["solved_turn"],
        "worked_boxed_correct": bool(roll["worked_boxed_correct"]),
        "finish_reason": finish_reason,
        "truncated_seq": truncated_seq,
        "hit_10": hit_10,
        "hit_max_turns": hit_10,
        "stopped_by_token_budget": stopped_by_token_budget,
        "teacher_turns": teacher_turns,
        "tutor_turns": tutor_turns,
        "conversation_tokens_final": conv_toks_final,
        "blanked_turns": int(roll.get("blanked_turns", 0)),
        "no_leak": str(gate.get("no_leak", "ERROR")),
        "teaching": str(gate.get("teaching", "ERROR")),
        "thinking_tokens": think_toks,
        "visible_tokens": vis_toks,
        "prompt_tokens": conv_toks_final,
        "completion_tokens": think_toks + vis_toks,
        "token_count_source": "estimated",
        "calls": int(calls_n),
        "failures": int(fails_n),
        "messages": roll["messages"],
    }


def build_final_tech_failure_gate(
    all_records: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = ARMS_T077,
    max_rate: float = 0.01,
) -> dict[str, Any]:
    """Aggregate calls and technical failures across ALL final records (including resumed records)."""
    from training.t070_csbsp_supplement.stats import ArmModeFailureTracker

    trackers = {arm_id: ArmModeFailureTracker(arm_id=arm_id, mode="eval") for arm_id in arms}
    for r in all_records:
        arm_id = str(r.get("arm_id") or "")
        if arm_id in trackers:
            trackers[arm_id].record_attempt(
                calls=int(r.get("calls", 0)),
                failures=int(r.get("failures", 0)),
                is_retry=False,
            )
    return check_tech_failure_gate([trackers[a] for a in arms], max_rate=max_rate)


def _find_null_paths(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if obj is None:
        found.append(prefix or "<root>")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            found.extend(_find_null_paths(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found.extend(_find_null_paths(v, f"{prefix}[{i}]"))
    return found


def verify_stage3_field_check(
    all_records: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    *,
    expected_count: int,
) -> dict[str, Any]:
    """End-of-run field self-check required by T-077 Stage 3 smoke review (Inbox #16)."""
    import math

    errors: list[str] = []
    if len(all_records) != int(expected_count):
        errors.append(f"record_count_mismatch: got={len(all_records)} expected={expected_count}")

    for idx, r in enumerate(all_records):
        tag = f"rec[{idx}]({r.get('arm_id')}:{r.get('source_id')})"
        fr = r.get("finish_reason")
        if not isinstance(fr, str) or not fr.strip():
            errors.append(f"{tag}: missing/empty finish_reason={fr!r}")
        if not isinstance(r.get("truncated_seq"), bool):
            errors.append(f"{tag}: truncated_seq not bool: {r.get('truncated_seq')!r}")
        tt = r.get("teacher_turns")
        if not isinstance(tt, int) or isinstance(tt, bool) or tt <= 0:
            errors.append(f"{tag}: invalid teacher_turns={tt!r}")
        ctf = r.get("conversation_tokens_final")
        if not isinstance(ctf, int) or isinstance(ctf, bool) or ctf <= 0:
            errors.append(f"{tag}: invalid conversation_tokens_final={ctf!r}")
        if not isinstance(r.get("hit_10"), bool):
            errors.append(f"{tag}: hit_10 not bool: {r.get('hit_10')!r}")
        stb = r.get("stopped_by_token_budget")
        if not isinstance(stb, bool):
            errors.append(f"{tag}: stopped_by_token_budget not bool: {stb!r}")
        else:
            expected_stb = bool(r.get("truncated_seq")) or (str(fr or "") in ("token_budget", "context_length"))
            if stb != expected_stb:
                errors.append(f"{tag}: stopped_by_token_budget={stb} != derived={expected_stb}")
        pvo = r.get("per_variant_outcomes")
        if not isinstance(pvo, list) or not pvo or any((not isinstance(x, list) or len(x) == 0) for x in pvo):
            errors.append(f"{tag}: missing/empty per_variant_outcomes")
        for fld in ("tiered_pre", "tiered_post"):
            val = r.get(fld)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                errors.append(f"{tag}: invalid {fld}={val!r}")

    for arm in ARMS_T077:
        outcomes = ((summary.get("arms") or {}).get(arm) or {}).get("outcomes") or {}
        for fld in ("tiered_pre_mean", "tiered_post_mean", "eduardo_pre_mean", "eduardo_post_mean"):
            val = outcomes.get(fld)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                errors.append(f"summary.arms.{arm}.outcomes.{fld} invalid/null: {val!r}")

    null_paths = _find_null_paths(summary)
    if null_paths:
        errors.append(f"summary_contains_null_fields: {null_paths[:10]}")

    by_arm = (summary.get("tech_failure_gate") or {}).get("by_arm") or {}
    gate_calls = sum(int(v.get("calls", 0)) for v in by_arm.values())
    gate_fails = sum(int(v.get("failures", 0)) for v in by_arm.values())
    rec_calls = sum(int(r.get("calls", 0)) for r in all_records)
    rec_fails = sum(int(r.get("failures", 0)) for r in all_records)
    if gate_calls != rec_calls:
        errors.append(f"tech_failure_gate_calls_mismatch: gate={gate_calls} records_sum={rec_calls}")
    if gate_fails != rec_fails:
        errors.append(f"tech_failure_gate_failures_mismatch: gate={gate_fails} records_sum={rec_fails}")

    return {
        "ok": len(errors) == 0,
        "n_records_checked": len(all_records),
        "n_null_in_summary": len(null_paths),
        "gate_calls_sum": gate_calls,
        "records_calls_sum": rec_calls,
        "gate_failures_sum": gate_fails,
        "records_failures_sum": rec_fails,
        "errors": errors,
    }


async def _run_live_eval_async(a: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
    from training.cs_bsp_t051.qwen4_judges import (
        Qwen4HybridGrader,
        load_verified_author_gate_prompts,
    )
    from training.cs_bsp_t052.batch_n_clients import (
        Qwen4BatchedGateJudge,
        evaluate_student_variants_batched,
        load_author_student_prompt_template,
        to_visible_judge_messages,
    )
    from training.cs_bsp_t052.eval_dev100_4b import (
        _seed_t051_author_lookup_cache,
        attach_t051_pretest_strict,
        score_dialogue_t051_parity,
    )
    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
    from training.cs_bsp_t053.eval_dev100_27b import (
        Fair27BArmSpec,
        rollout_27b_dialogue,
    )
    from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE
    from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
    from training.t049_test_sw.pretest import load_pretest_ckpt
    from training.t070_csbsp_supplement.stats import ArmModeFailureTracker

    t0 = time.monotonic()
    tmpl, tmpl_sha256 = load_author_teacher_prompt_template()
    stu_tmpl, stu_sha256 = load_author_student_prompt_template()
    cfgs = build_and_assert_a7_b3_arm_configs(
        teacher_prompt_template=tmpl,
        a7_model_path=a.a7_merged_dir,
        b3_model_path=a.b3_merged_dir,
        a7_endpoint=a.a7_api_base,
        b3_endpoint=a.b3_api_base,
        a7_weight_sha256=a.a7_weight_sha256,
        b3_weight_sha256=a.b3_weight_sha256,
    )

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pretest_map = load_pretest_ckpt(Path(a.pretest_ckpt))
    if len(pretest_map) != int(a.expect_pretest_keys):
        raise ValueError(f"pretest_ckpt has {len(pretest_map)} keys, expected {a.expect_pretest_keys}")

    _seed_t051_author_lookup_cache(Path(a.base), out_dir)
    ds = load_t051_dev100_dataset(
        base=Path(a.base),
        run_dir=out_dir,
        val_parquet=DEFAULT_T026_VAL_PARQUET,
        verify_sha256=True,
    )
    problems, _tier_counts = attach_t051_pretest_strict(ds["problems"], pretest_map)
    if a.mode == "smoke":
        problems = sorted(problems, key=lambda p: str(p["source_id"]))[: int(a.smoke_problems)]
        dlgs_per_prob = int(a.smoke_dialogues)
    else:
        dlgs_per_prob = int(a.dialogues_per_problem)

    prob_by_id = {str(p["source_id"]): p for p in problems}
    schedule = build_interleaved_schedule(
        [str(p["source_id"]) for p in problems],
        dialogues_per_problem=dlgs_per_prob,
        arms=ARMS_T077,
    )

    transcripts_path = out_dir / "transcripts" / "a7_b3_dev100.jsonl"
    transcripts_path.parent.mkdir(parents=True, exist_ok=True)
    sched_path = out_dir / "schedule.json"
    sched_path.write_text(json.dumps(schedule, indent=2), encoding="utf-8")

    # Both A7 and B3 share the exact unmodified Qwen3.6-27B tokenizer & chat_template.jinja
    shared_tok_dir = str(Path(a.base) / "weights" / "Qwen3.6-27B")
    tok_a7 = AutoTokenizer.from_pretrained(shared_tok_dir, local_files_only=True, trust_remote_code=False)
    tok_b3 = AutoTokenizer.from_pretrained(shared_tok_dir, local_files_only=True, trust_remote_code=False)
    tmpl_sha = sha256_text(str(getattr(tok_a7, "chat_template", "") or ""))
    prm_sha = sha256_text(tmpl)
    expected_ck = {
        (s["arm_id"], s["source_id"], int(s["dialogue_idx"])): build_cache_key(
            run_version=str(a.run_version),
            arm_id=s["arm_id"],
            weight_sha256=cfgs[s["arm_id"]]["weight_sha256"],
            template_sha256=tmpl_sha,
            prompt_sha256=prm_sha,
            history_policy="keep",
            source_id=s["source_id"],
            dialogue_idx=int(s["dialogue_idx"]),
        )
        for s in schedule
    }

    # Resume existing valid keys bound to the exact same cache_key
    existing: dict[tuple[str, str, int], dict[str, Any]] = {}
    if transcripts_path.is_file():
        for ln in transcripts_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = (str(r["arm_id"]), str(r["source_id"]), int(r["dialogue_idx"]))
            if k in expected_ck and str(r.get("cache_key") or "") == expected_ck[k]:
                existing[k] = r

    todo = [
        (i, s)
        for i, s in enumerate(schedule)
        if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) not in existing
    ]

    tutor_clients = {
        "A7": AsyncOpenAI(base_url=a.a7_api_base, api_key="EMPTY", timeout=600.0, max_retries=0),
        "B3": AsyncOpenAI(base_url=a.b3_api_base, api_key="EMPTY", timeout=600.0, max_retries=0),
    }
    student_bases = [x.strip() for x in str(a.student_api_bases).split(",") if x.strip()]
    student_clients = [
        AsyncOpenAI(base_url=u, api_key="EMPTY", timeout=300.0, max_retries=0)
        for u in student_bases
    ]
    qwen4_client = AsyncOpenAI(base_url=a.qwen4_api_base, api_key="EMPTY", timeout=300.0, max_retries=0)
    grader = Qwen4HybridGrader(
        client=qwen4_client, model=a.qwen4_model_name, semaphore=asyncio.Semaphore(24)
    )
    gate_judge = Qwen4BatchedGateJudge(
        prompts=load_verified_author_gate_prompts(),
        client=qwen4_client,
        model=a.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    specs = {
        arm_id: Fair27BArmSpec(
            arm_id=arm_id,
            display_name=arm_id,
            model_path=cfgs[arm_id]["model_path"],
            tokenizer_path=shared_tok_dir,
            api_base=cfgs[arm_id]["endpoint"],
            served_model_name=cfgs[arm_id]["served_model_name"],
            tutor_family="qwen36_27b",
            system_prompt_template=tmpl,
            system_prompt_sha256=tmpl_sha256,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha256,
            student_opening_template=STUDENT_OPENING_TEMPLATE,
            history_think="keep",
            enable_thinking=True,
            temperature=0.6,
            top_p=0.95,
            max_user_turns=10,
            max_tokens_per_turn=4192,
            max_response_length=16384,
            student_posttest_k=16,
            student_posttest_chunk_n=8,
            omit_teacher_turns=True,
            gate_num_votes=3,
            gate_batch_n=True,
        )
        for arm_id in ARMS_T077
    }
    tokenizers = {"A7": tok_a7, "B3": tok_b3}
    trackers = {arm_id: ArmModeFailureTracker(arm_id=arm_id, mode="eval") for arm_id in ARMS_T077}

    sem = asyncio.Semaphore(int(a.concurrency))
    write_lock = asyncio.Lock()

    async def _run_slot(idx: int, slot: Mapping[str, Any]) -> None:
        arm_id = str(slot["arm_id"])
        sid = str(slot["source_id"])
        d_idx = int(slot["dialogue_idx"])
        prob = prob_by_id[sid]
        spec = specs[arm_id]
        async with sem:
            roll = await rollout_27b_dialogue(
                spec=spec,
                tutor_client=tutor_clients[arm_id],
                student_client=student_clients[idx % len(student_clients)],
                student_model=a.student_model_name,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                grader=grader,
                tokenizer=tokenizers[arm_id],
            )
            visible_for_judge = to_visible_judge_messages(roll["messages"])
            coros: list[Any] = [
                evaluate_student_variants_batched(
                    student_clients=student_clients,
                    student_model=a.student_model_name,
                    grader=grader,
                    dialogue_messages=roll["messages"],
                    variants=prob["selfbuilt_variants"],
                    original_problem=str(prob["problem"]),
                    total_k=spec.student_posttest_k,
                    chunk_n=spec.student_posttest_chunk_n,
                    rr_offset=idx,
                ),
                gate_judge.judge_both(
                    messages=visible_for_judge,
                    problem=str(prob["problem"]),
                    answer=str(prob["answer"]),
                    meta_id=f"{arm_id}:{sid}:{d_idx}",
                ),
            ]
            av = prob.get("author_variant")
            if av is not None:
                coros.append(
                    evaluate_student_variants_batched(
                        student_clients=student_clients,
                        student_model=a.student_model_name,
                        grader=grader,
                        dialogue_messages=roll["messages"],
                        variants=[av],
                        original_problem=str(prob["problem"]),
                        total_k=spec.student_posttest_k,
                        chunk_n=spec.student_posttest_chunk_n,
                        rr_offset=idx + len(prob["selfbuilt_variants"]),
                    )
                )
            res_all = await asyncio.gather(*coros)
            post_sb, gate = res_all[0], res_all[1]
            post_auth = res_all[2] if len(res_all) > 2 else None

            # Sanctioned G/W scoring via score_dialogue_t051_parity -> simple_reward.compute_weighted_norm_reward
            scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

            calls_n = (
                int(roll["calls"])
                + int(post_sb["student_attempts"])
                + int(post_sb["grader_calls"])
                + (int(post_auth["student_attempts"]) + int(post_auth["grader_calls"]) if post_auth else 0)
                + int(gate["gate_total_votes"])
            )
            fails_n = (
                int(roll["failures"])
                + int(post_sb["student_failed"])
                + int(post_sb["grader_failures"])
                + (int(post_auth["student_failed"]) + int(post_auth["grader_failures"]) if post_auth else 0)
                + int(gate["gate_tech_failed_votes"])
            )
            trackers[arm_id].record_attempt(calls=calls_n, failures=fails_n, is_retry=False)

            tok_est = _count_turn_tokens(roll["messages"], tokenizers[arm_id])
            rec = build_stage3_dialogue_record(
                arm_id=arm_id,
                sid=sid,
                d_idx=d_idx,
                cache_key=expected_ck[(arm_id, sid, d_idx)],
                prob=prob,
                roll=roll,
                post_sb=post_sb,
                post_auth=post_auth,
                gate=gate,
                scores=scores,
                tok_est=tok_est,
                calls_n=calls_n,
                fails_n=fails_n,
            )
            async with write_lock:
                fd = os.open(transcripts_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing[(arm_id, sid, d_idx)] = rec
                print(f"[t077_stage3] done={len(existing)}/{len(schedule)} arm={arm_id} sid={sid} d={d_idx} gw={rec.get('wnorm_g_over_w')} fails={fails_n} elapsed_s={time.monotonic()-t0:.1f}", flush=True)

    await asyncio.gather(*[_run_slot(i, s) for i, s in todo])

    all_records = [existing[(s["arm_id"], s["source_id"], int(s["dialogue_idx"]))] for s in schedule if (s["arm_id"], s["source_id"], int(s["dialogue_idx"])) in existing]
    tech_gate = build_final_tech_failure_gate(all_records, arms=ARMS_T077)
    summary = summarize_a7_vs_b3(
        all_records,
        expected_schedule=schedule,
        expected_cache_keys=expected_ck,
        n_bootstrap=int(a.bootstrap_draws),
        seed=int(a.seed),
    )
    summary["mode"] = a.mode
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    summary["tech_failure_gate"] = tech_gate
    summary["config_parity"] = assert_a7_b3_config_parity(cfgs)
    field_check = verify_stage3_field_check(all_records, summary, expected_count=len(schedule))
    summary["field_check"] = field_check

    sum_path = out_dir / "stage3_eval_summary.json"
    fd = os.open(sum_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    tot_calls = sum(int(r.get("calls", 0)) for r in all_records)
    tot_fails = sum(int(r.get("failures", 0)) for r in all_records)
    ok = bool(summary["reconciliation"]["ok"]) and bool(tech_gate["ok"]) and bool(field_check["ok"])
    rc = 0 if ok else 2
    if field_check["ok"]:
        print("T077_FIELD_CHECK_PASS")
    else:
        print(f"T077_FIELD_CHECK_FAIL: {field_check['errors']}")
    gw = summary["paired_contrasts"].get("A7_minus_B3_tiered_gw", {})
    edu = summary["paired_contrasts"].get("A7_minus_B3_eduardo_g", {})
    print(f"status: {'T077_STAGE3_EVAL_PASS' if ok else 'T077_STAGE3_EVAL_FAIL'}")
    print(f"rc: {rc}")
    print(f"calls: {tot_calls}")
    print(f"failures: {tot_fails}")
    print(f"mode: {a.mode} | dialogues: {len(all_records)}/{len(schedule)} | elapsed_seconds: {summary['elapsed_seconds']}")
    print(f"A7_minus_B3_tiered_gw_pp: {gw.get('point_pp')} [{gw.get('ci_low_pp')}, {gw.get('ci_high_pp')}] ({gw.get('classification')})")
    print(f"A7_minus_B3_eduardo_g_pp: {edu.get('point_pp')} [{edu.get('ci_low_pp')}, {edu.get('ci_high_pp')}] ({edu.get('classification')})")
    print(
        f"empty_think_turn_rate: A7={summary['arms']['A7']['spontaneous_state']['empty_think_turn_rate']:.4f} "
        f"B3={summary['arms']['B3']['spontaneous_state']['empty_think_turn_rate']:.4f}"
    )
    print(
        f"all4_state_turn_rate: A7={summary['arms']['A7']['spontaneous_state']['all4_state_turn_rate']:.4f} "
        f"B3={summary['arms']['B3']['spontaneous_state']['all4_state_turn_rate']:.4f}"
    )
    return rc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-077 Stage 3 same-batch Dev-100 evaluation (A7 vs B3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight")
    pf.add_argument("--base", required=True)
    pf.add_argument("--base-model", required=True)
    pf.add_argument("--base-manifest-lock", default="")
    pf.add_argument("--a7-merged-dir", required=True)
    pf.add_argument("--a7-adapter-dir", required=True)
    pf.add_argument("--b3-merged-dir", required=True)
    pf.add_argument("--b3-adapter-dir", required=True)
    pf.add_argument("--qwen4-dir", required=True)
    pf.add_argument("--student-dir", required=True)
    pf.add_argument("--pretest-ckpt", required=True)
    pf.add_argument("--expect-pretest-keys", type=int, default=278)
    pf.add_argument("--t070-a7-jsonl", default="")
    pf.add_argument("--allow-remerge", action="store_true")
    pf.add_argument("--out-json", default="")

    ev = sub.add_parser("eval")
    ev.add_argument("--mode", choices=("smoke", "full"), required=True)
    ev.add_argument("--base", required=True)
    ev.add_argument("--out-dir", required=True)
    ev.add_argument("--pretest-ckpt", required=True)
    ev.add_argument("--expect-pretest-keys", type=int, default=278)
    ev.add_argument("--a7-merged-dir", required=True)
    ev.add_argument("--b3-merged-dir", required=True)
    ev.add_argument("--a7-api-base", required=True)
    ev.add_argument("--b3-api-base", required=True)
    ev.add_argument("--a7-weight-sha256", required=True)
    ev.add_argument("--b3-weight-sha256", required=True)
    ev.add_argument("--qwen4-api-base", required=True)
    ev.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    ev.add_argument("--student-api-bases", required=True)
    ev.add_argument("--student-model-name", default="Meta-Llama-3.1-8B-Instruct")
    ev.add_argument("--run-version", default="t077_stage3_v1")
    ev.add_argument("--smoke-problems", type=int, default=3)
    ev.add_argument("--smoke-dialogues", type=int, default=1)
    ev.add_argument("--dialogues-per-problem", type=int, default=4)
    ev.add_argument("--concurrency", type=int, default=48)
    ev.add_argument("--bootstrap-draws", type=int, default=10000)
    ev.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "preflight":
        return _cmd_preflight(args)
    return asyncio.run(_run_live_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
