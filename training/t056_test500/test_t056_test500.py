"""Comprehensive synthetic unit tests for T-056 (Stage 0, runs on cu04 & Pro 5000 with 0 GPUs).

Covers all 4 mandatory test groups in T-056 card v2:
  1. 500-problem union dedup & 3-scope slicing (494 + 499 -> 500, 1,982 = 1,489 + 493,
     493 dedup / 494 orig-table weight / 499 selfbuilt / 492 intersection, smoke 3-membership).
  2. Train-test anti-leakage guard reusing T-038/T-041 normalization & 5-gram Jaccard >= 0.8
     (brute-force parity, 722 collision -> rc=2 block, 900 pool -> report-only, 0600 zero-text).
  3. 3-arm & cross-batch absolute fairness parity directly imported from T-053 kit-v4
     (min_teacher_turns_before_eoc=3, max_model_len=32768, identical Student/Qwen4 across batches).
  4. Weight/pretest hash lock & tamper detection, smoke zero-G/W guard, same-seed retry (max 2)
     & paired omission, resume idempotency, T-039 per-sample failure accounting, pre-registered
     verdicts (incl. Batch B > +0.02 margin), 494 weighted sensitivity, and zero-text privacy sentinel.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from training.headroom_test.author_overlap import normalize_problem_text, problem_text_hash
from training.t056_test500.anti_leakage import (
    RightDatasetIndex,
    char_ngrams,
    jaccard_ge,
    run_anti_leakage_check,
)
from training.t056_test500.dataset_500 import (
    apply_pretest_weights_500,
    build_pretest_items_500,
    build_test500_union,
    select_smoke_problems_500,
    slice_test500_scopes,
)
from training.t056_test500.eval_test500 import (
    MAX_SEGMENT_RETRIES,
    assert_smoke_output_has_no_gw,
    detect_segment_tech_failure,
    deterministic_segment_seed,
    execute_segment_with_retries,
    posttest_calls,
    posttest_counts,
    posttest_failures,
    score_dialogue_test500,
)
from training.t056_test500.fair_config import (
    LOCKED_VLLM_MAX_MODEL_LEN,
    SharedServiceSpec,
    assert_t056_cross_batch_service_parity,
    build_t056_fair_specs,
)
from training.t056_test500.pretest_500 import (
    compare_pretest_vs_t049,
    run_batched_pretest_500_async,
)
from training.t056_test500.summarize_test500 import (
    MANDATORY_QUALIFIERS,
    assert_zero_text_leak_in_summary,
    compute_mechanism_stats,
    evaluate_batch_b_verdict,
    evaluate_primary_verdict,
    filter_paired_valid_segments,
    summarize_test500_results,
)
from training.t056_test500.weights_lock import (
    ensure_sft_merged_and_verify,
    lock_all_weights,
    lock_pretest_file,
    sha256_file,
    verify_pretest_lock,
    verify_weights_lock,
)


def _make_synthetic_bundle_and_author(
    *,
    n_both: int = 493,
    n_sb_only: int = 6,
    n_au_only: int = 0,
    dup_both_idx: int = 0,
    dup_author_only: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build synthetic loaded t021_bundle (499 / 1,489) and author494 (494 rows / 493 unique)."""
    # Create 499 selfbuilt sources with exact tier counts: easy=497, medium=497, hard=495 (sum=1489)
    n_sb = n_both + n_sb_only
    eligible: list[dict[str, Any]] = []
    tier_counts = {"easy": 0, "medium": 0, "hard": 0}
    sb_origs: list[tuple[str, str, str]] = []

    for i in range(n_sb):
        sid = f"sb_{i:04d}"
        prob = f"Compute the unique synthetic integer value for original problem index {i} plus 17."
        ans = str(i + 17)
        sb_origs.append((sid, prob, ans))
        # Drop 2 easy, 2 medium, 4 hard on different sources (total 8 skipped -> 497, 497, 495 = 1,489)
        # so every one of the 499 sources keeps at least one variant.
        tiers_for_i = []
        if i not in (0, 1):
            tiers_for_i.append("easy")
        if i not in (2, 3):
            tiers_for_i.append("medium")
        if i not in (4, 5, 6, 7):
            tiers_for_i.append("hard")
        for t in tiers_for_i:
            tier_counts[t] += 1
            eligible.append(
                {
                    "source_id": sid,
                    "difficulty": t,
                    "row": {
                        "problem": prob,
                        "answer": ans,
                        "transfer_problem": f"Variant ({t}) of synthetic problem {i} with parameter {i * 3 + 1}.",
                        "transfer_answer": str(i * 3 + 1),
                        "student_correct": 8,
                        "student_n_scored": 16,
                    },
                }
            )

    bundle_doc = {
        "manifest_export": {"eligible_count": len(eligible), "skipped_count": 8},
        "eligible_count": len(eligible),
        "skipped_count": 8,
        "per_tier_counts": tier_counts,
        "eligible": eligible,
    }

    author_rows: list[dict[str, Any]] = []
    r_idx = 0
    for i in range(n_both):
        sid, prob, ans = sb_origs[i]
        # Real data: the one duplicated author problem (2 rows) is also in the self-built set.
        for _ in range(2 if i == dup_both_idx else 1):
            author_rows.append(
                {
                    "author_row_index": r_idx,
                    "author_source_id": sid,
                    "orig_hash": problem_text_hash(prob),
                    "problem": prob,
                    "answer": ans,
                    "transfer_problem": f"Author transfer problem for matched index {i} with shift 99.",
                    "transfer_answer": str(i + 99),
                    "pre_solve_rate": 0.25,
                    "pre_solve_rate_transfer_problem": 0.25,
                }
            )
            r_idx += 1

    for j in range(n_au_only):
        prob = f"Author-only exclusive original problem number {j} with distinct constant 98765."
        ans = str(98765 + j)
        tprob = f"Author-only exclusive transfer problem number {j} with distinct constant 54321."
        tans = str(54321 + j)
        reps = 2 if (dup_author_only and j == 0) else 1
        for _ in range(reps):
            author_rows.append(
                {
                    "author_row_index": r_idx,
                    "author_source_id": f"au_only_{j}",
                    "orig_hash": problem_text_hash(prob),
                    "problem": prob,
                    "answer": ans,
                    "transfer_problem": tprob,
                    "transfer_answer": tans,
                    "pre_solve_rate": 0.125,
                    "pre_solve_rate_transfer_problem": 0.125,
                }
            )
            r_idx += 1

    author_doc = {
        "parquet_sha256": "a" * 64,
        "row_count": len(author_rows),
        "rows": author_rows,
    }
    return bundle_doc, author_doc


class TestDataset500UnionAndSlicing(unittest.TestCase):
    def test_500_union_1982_items_and_three_scopes(self) -> None:
        bundle_doc, author_doc = _make_synthetic_bundle_and_author()
        with patch(
            "training.t056_test500.dataset_500.load_and_verify_t021_bundle",
            return_value=bundle_doc,
        ), patch(
            "training.t056_test500.dataset_500.load_author494_parquet",
            return_value=author_doc,
        ):
            ds = build_test500_union(Path("/fake/bundle"), Path("/fake/test.parquet"), require_exact_totals=True)

        st = ds["stats"]
        self.assertEqual(st["union_count"], 499)
        self.assertEqual(st["intersection_count"], 493)
        self.assertEqual(st["t049_492_count"], 492)
        self.assertEqual(st["selfbuilt_count"], 499)
        self.assertEqual(st["selfbuilt_only_count"], 6)
        self.assertEqual(st["author_total_rows"], 494)
        self.assertEqual(st["author_dedup_count"], 493)
        self.assertEqual(st["author_only_count"], 0)
        self.assertEqual(st["author_dup_hashes"], 1)
        self.assertEqual(st["author_dup_in_selfbuilt"], 1)
        self.assertTrue(st["author_dup_transfer_identical"])
        self.assertEqual(st["selfbuilt_total_variants"], 1489)
        self.assertEqual(st["author_dedup_variants"], 493)
        self.assertEqual(st["total_posttest_items"], 1982)

        scopes = slice_test500_scopes(ds["problems"])
        self.assertEqual(len(scopes["union_500_ids"]), 499)
        self.assertEqual(len(scopes["selfbuilt_499_ids"]), 499)
        self.assertEqual(len(scopes["author_493_dedup_ids"]), 493)
        self.assertEqual(len(scopes["intersection_492_ids"]), 492)
        self.assertEqual(scopes["author_494_weight_sum"], 494)
        self.assertEqual(scopes["selfbuilt_499_variant_count"], 1489)
        self.assertEqual(scopes["author_493_variant_count"], 493)
        # Exactly one author problem has weight 2, all other 492 have weight 1
        w_vals = sorted(scopes["author_494_weights"].values())
        self.assertEqual(w_vals.count(2), 1)
        self.assertEqual(w_vals.count(1), 492)

        items = build_pretest_items_500(ds["problems"])
        self.assertEqual(len(items), 1982)
        pt_map = {
            (it["source_id"], it["variant_id"]): {"n_correct": 4, "n_scored": 16}
            for it in items
        }
        enriched = apply_pretest_weights_500(ds["problems"], pt_map, strict_no_extra=True)
        self.assertEqual(len(enriched), 499)

        # Missing pretest key must raise
        bad_map = dict(pt_map)
        bad_map.pop(next(iter(bad_map)))
        with self.assertRaises(ValueError):
            apply_pretest_weights_500(ds["problems"], bad_map, strict_no_extra=True)

        # Smoke picker must include all 3 memberships
        smoke = select_smoke_problems_500(enriched, k=5, seed=42)
        self.assertEqual(len(smoke), 5)
        self.assertEqual({p["membership"] for p in smoke}, {"both", "selfbuilt_only"})
        self.assertEqual(sum(1 for p in smoke if p["author_row_weight"] == 2), 1)
        self.assertEqual(len({p["source_id"] for p in smoke}), 5)

        # Card v2's 500 = 492 + 7 + 1 reading (author duplicate NOT in self-built) must stop
        bundle_v2, author_v2 = _make_synthetic_bundle_and_author(
            n_both=492, n_sb_only=7, n_au_only=1, dup_both_idx=-1
        )
        with patch(
            "training.t056_test500.dataset_500.load_and_verify_t021_bundle",
            return_value=bundle_v2,
        ), patch(
            "training.t056_test500.dataset_500.load_author494_parquet",
            return_value=author_v2,
        ):
            with self.assertRaises(ValueError):
                build_test500_union(Path("/fake/bundle"), Path("/fake/test.parquet"), require_exact_totals=True)

    def test_stage1_stop_gate_on_wrong_union_count(self) -> None:
        bundle_doc, author_doc = _make_synthetic_bundle_and_author(n_both=491, n_sb_only=8, n_au_only=0)
        with patch(
            "training.t056_test500.dataset_500.load_and_verify_t021_bundle",
            return_value=bundle_doc,
        ), patch(
            "training.t056_test500.dataset_500.load_author494_parquet",
            return_value=author_doc,
        ):
            with self.assertRaises(ValueError):
                build_test500_union(Path("/fake/bundle"), Path("/fake/test.parquet"), require_exact_totals=True)


class TestAntiLeakageGuard(unittest.TestCase):
    def test_prefix_index_matches_bruteforce_5gram_jaccard(self) -> None:
        corpus = [
            ("r0", "orig", "Find all positive integers n such that n^2 + 3n + 7 is divisible by 11."),
            ("r1", "orig", "Let ABC be an acute triangle with circumcenter O and orthocenter H."),
            ("r2", "orig", "Compute the sum of all real solutions to x^3 - 6x^2 + 11x - 6 = 0."),
        ]
        idx = RightDatasetIndex("test_corpus", corpus)
        queries = [
            # Exact after NFKC + LaTeX spacing removal
            "Find all positive integers n such that n^2 +\\,3n +\\quad 7 is divisible by 11.",
            # High 5-gram Jaccard (>= 0.8): single char swap in long string
            "Find all positive integers n such that n^2 + 3n + 8 is divisible by 11.",
            # Below 0.8 threshold
            "Find all negative rationals m such that m^5 - 9m + 2 = 0 in the complex plane.",
        ]
        for q in queries:
            res = idx.query(q)
            qn = normalize_problem_text(q)
            qng = char_ngrams(qn)
            bf_exact = any(problem_text_hash(q) == problem_text_hash(txt) for _, _, txt in corpus)
            bf_approx = any(jaccard_ge(qng, char_ngrams(normalize_problem_text(txt))) for _, _, txt in corpus)
            self.assertEqual(res["exact"], bf_exact)
            self.assertEqual(res["approx"], bf_approx)
        # Verify exact match on query 0, approx-only on query 1, none on query 2
        self.assertTrue(idx.query(queries[0])["exact"])
        self.assertFalse(idx.query(queries[1])["exact"])
        self.assertTrue(idx.query(queries[1])["approx"])
        self.assertFalse(idx.query(queries[2])["approx"])

    def test_722_blocks_rc2_while_900_pool_only_reports(self) -> None:
        secret_prob = "SECRET_TEST_PROBLEM_TEXT_NEVER_LEAK_FIND_INTEGRAL_OF_X_SQUARED_FROM_0_TO_10"
        test_problems = [
            {
                "source_id": "t_001",
                "problem": secret_prob,
                "selfbuilt_variants": [
                    {"variant_id": "easy", "problem": "Easy variant of completely different geometry circle problem 42."},
                ],
                "author_variant": {
                    "variant_id": "author_transfer",
                    "problem": "Author transfer variant about polynomial roots modulo prime 101.",
                },
                "author_row_indices": [0],
            },
            {
                "source_id": "t_002",
                "problem": "Count the number of ways to color a 5x5 grid with 3 colors avoiding adjacent matches.",
                "selfbuilt_variants": [
                    {"variant_id": "medium", "problem": "Count the number of ways to tile a 2x12 board with dominoes and trominoes."},
                ],
                "author_variant": None,
                "author_row_indices": [],
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # Case 1: Clean 722, but 900 pool collides -> rc=0 (report only, no block!)
            rep_pool = run_anti_leakage_check(
                test_problems=test_problems,
                sft_actual_map={"tr_1": "Unrelated combinatorics problem on bipartite graphs with 19 vertices."},
                pool_900_map={
                    "tr_1": "Unrelated combinatorics problem on bipartite graphs with 19 vertices.",
                    "tr_pool_only": secret_prob,
                },
                out_dir=out_dir,
            )
            self.assertEqual(rep_pool["rc"], 0)
            self.assertFalse(rep_pool["blocked"])
            self.assertEqual(rep_pool["sft_722_actual"]["total_collided_test_problems"], 0)
            self.assertEqual(rep_pool["synth_pool_900"]["orig_exact_count"], 1)
            # Privacy: 0600 mode and ZERO raw text in report JSON
            rp = Path(rep_pool["report_path"])
            self.assertEqual(stat.S_IMODE(rp.stat().st_mode), 0o600)
            self.assertNotIn(secret_prob, rp.read_text(encoding="utf-8"))

            # Case 2: 722 approx collision on variant -> rc=2 block!
            rep_block = run_anti_leakage_check(
                test_problems=test_problems,
                sft_actual_map={
                    "tr_leak": "Count the number of ways to tile a 2x13 board with dominoes and trominoes.",
                },
                pool_900_map={
                    "tr_leak": "Count the number of ways to tile a 2x13 board with dominoes and trominoes.",
                },
                out_dir=out_dir,
            )
            self.assertEqual(rep_block["rc"], 2)
            self.assertTrue(rep_block["blocked"])
            self.assertEqual(rep_block["status"], "STOP_TRAIN_TEST_OVERLAP")
            self.assertEqual(rep_block["sft_722_actual"]["selfbuilt_variant_approx_count"], 1)
            self.assertEqual(rep_block["sft_722_actual"]["collided_test_source_ids"], ["t_002"])


class TestFairConfigAndCrossBatchParity(unittest.TestCase):
    def test_3arm_parity_imported_from_kit_v4_and_cross_batch_service_parity(self) -> None:
        arm_cfg = {
            "CS-BSP-27B-SFT": {
                "model_path": "/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
                "tokenizer_path": "/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged",
                "api_base": "http://127.0.0.1:8001/v1",
                "served_model_name": "tutor-cs-bsp-27b-sft",
                "tutor_family": "cs_bsp_27b_sft",
            },
            "C7_edu27b": {
                "model_path": "/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e",
                "tokenizer_path": "/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e",
                "api_base": "http://127.0.0.1:8002/v1",
                "served_model_name": "tutor-eduardo27b",
                "tutor_family": "eduardo_27b",
            },
            "C3_think": {
                "model_path": "/dev/shm/zhujie_a_group/Qwen3.6-27B",
                "tokenizer_path": "/dev/shm/zhujie_a_group/Qwen3.6-27B",
                "api_base": "http://127.0.0.1:8003/v1",
                "served_model_name": "tutor-c3-think",
                "tutor_family": "qwen36_27b",
            },
        }
        specs = build_t056_fair_specs(arm_cfg)
        self.assertEqual(set(specs.keys()), {"CS-BSP-27B-SFT", "C7_edu27b", "C3_think"})
        for sp in specs.values():
            self.assertEqual(sp.min_teacher_turns_before_eoc, 3)
            self.assertEqual(sp.vllm_max_model_len, 32768)
            self.assertEqual(LOCKED_VLLM_MAX_MODEL_LEN, 32768)
            self.assertEqual(sp.max_tokens_per_turn, 4192)
            self.assertEqual(sp.max_response_length, 16384)
            self.assertEqual(sp.history_think, "keep")
            self.assertTrue(sp.enable_thinking)
            self.assertIs(sp.assume_thinking, True)
            self.assertTrue(sp.omit_teacher_turns)
            self.assertEqual(sp.dtype, "bfloat16")

        svc_a = SharedServiceSpec(
            qwen4_api_base="http://127.0.0.1:9000/v1",
            qwen4_model_name="qwen4-35b-a3b",
            qwen4_weight_manifest_sha256="1" * 64,
            student_api_bases=("http://127.0.0.1:9001/v1", "http://127.0.0.1:9002/v1"),
            student_model_name="student-8b",
            student_weight_manifest_sha256="2" * 64,
        )
        svc_b_same = SharedServiceSpec(**svc_a.__dict__)
        assert_t056_cross_batch_service_parity(svc_a, svc_b_same)

        # Changing student URL or Qwen4 hash across batches MUST raise
        svc_b_diff_url = SharedServiceSpec(
            **{**svc_a.__dict__, "student_api_bases": ("http://127.0.0.1:9999/v1",)}
        )
        with self.assertRaises(AssertionError):
            assert_t056_cross_batch_service_parity(svc_a, svc_b_diff_url)

        svc_b_diff_q4 = SharedServiceSpec(
            **{**svc_a.__dict__, "qwen4_weight_manifest_sha256": "9" * 64}
        )
        with self.assertRaises(AssertionError):
            assert_t056_cross_batch_service_parity(svc_a, svc_b_diff_q4)


class TestLocksSmokeRetryResumeAccountingAndSummary(unittest.TestCase):
    def test_weight_and_pretest_locks_catch_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            def _mk_dir(name: str, files: dict[str, bytes]) -> Path:
                d = root / name
                d.mkdir(parents=True, exist_ok=True)
                for fn, payload in files.items():
                    (d / fn).write_bytes(payload)
                return d

            ad_bytes = b"adapter_payload_v1"
            sh1_bytes = b"merged_shard_1_payload"
            sh2_bytes = b"merged_shard_2_payload"
            ad_dir = _mk_dir("adapter", {"adapter_model.safetensors": ad_bytes, "adapter_config.json": b"{}"})
            m_dir = _mk_dir("merged", {
                "model-00001-of-00002.safetensors": sh1_bytes,
                "model-00002-of-00002.safetensors": sh2_bytes,
                "config.json": b"{}",
            })
            edu_dir = _mk_dir("edu", {"model.safetensors": b"edu", "config.json": b"{}"})
            q36_dir = _mk_dir("q36", {"model.safetensors": b"q36", "config.json": b"{}"})
            q4_dir = _mk_dir("q4", {"model.safetensors": b"q4", "config.json": b"{}"})
            stu_dir = _mk_dir("stu", {"model.safetensors": b"stu", "config.json": b"{}"})

            lock_json = root / "weights_lock.json"
            exp_ad = hashlib.sha256(ad_bytes).hexdigest()
            exp_sh = {
                "model-00001-of-00002.safetensors": hashlib.sha256(sh1_bytes).hexdigest(),
                "model-00002-of-00002.safetensors": hashlib.sha256(sh2_bytes).hexdigest(),
            }
            lock_all_weights(
                adapter_backup_dir=ad_dir,
                shm_merged_dir=m_dir,
                qwen36_27b_dir=q36_dir,
                eduardo_27b_dir=edu_dir,
                qwen4_35b_dir=q4_dir,
                student_8b_dir=stu_dir,
                out_lock_json=lock_json,
                expected_adapter_sha256=exp_ad,
                expected_merged_shards=exp_sh,
                allow_cpu_remerge=False,
            )
            paths = {
                "sft_best_adapter_backup": ad_dir,
                "cs_bsp_27b_sft_merged": m_dir,
                "eduardo_27b": edu_dir,
                "qwen36_27b": q36_dir,
                "qwen4_35b": q4_dir,
                "student_8b": stu_dir,
            }
            self.assertTrue(verify_weights_lock(lock_json=lock_json, current_paths=paths)["ok"])

            # Tamper 1 byte in eduardo_27b -> must raise!
            (edu_dir / "model.safetensors").write_bytes(b"edX")
            with self.assertRaises(ValueError):
                verify_weights_lock(lock_json=lock_json, current_paths=paths)

            # Refuse CPU re-merge outside /dev/shm/
            with self.assertRaises(ValueError):
                ensure_sft_merged_and_verify(
                    adapter_backup_dir=ad_dir,
                    base_qwen_dir=q36_dir,
                    shm_merged_dir=root / "data_forbidden_merged",
                    expected_adapter_sha256=exp_ad,
                    expected_merged_shards=exp_sh,
                    allow_cpu_remerge=True,
                    require_shm_prefix="/dev/shm/",
                )

            # Pretest lock & tamper check
            pt_ckpt = root / "pretest_ckpt.jsonl"
            pt_ckpt.write_text('{"source_id":"s1","variant_id":"easy","p_pre":0.5}\n', encoding="utf-8")
            pt_lock = root / "pretest_lock.json"
            lock_pretest_file(pt_ckpt, pt_lock, expected_lines=1)
            self.assertTrue(verify_pretest_lock(pt_lock, pt_ckpt)["ok"])
            pt_ckpt.write_text('{"source_id":"s1","variant_id":"easy","p_pre":0.9}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_pretest_lock(pt_lock, pt_ckpt)

    def test_smoke_zero_gw_guard(self) -> None:
        clean_summary = {"status": "SMOKE_PASS", "rc": 0, "calls": 100, "failures": 0, "clamped_turns": 0}
        clean_lines = ["status: SMOKE_PASS", "rc: 0", "calls: 100", "failures: 0"]
        assert_smoke_output_has_no_gw(clean_summary, clean_lines)

        with self.assertRaises(AssertionError):
            assert_smoke_output_has_no_gw({**clean_summary, "self_all_gw": 0.25}, clean_lines)
        with self.assertRaises(AssertionError):
            assert_smoke_output_has_no_gw(clean_summary, clean_lines + ["smoke G/W: 0.25"])

    def test_same_seed_retry_max2_and_paired_omission(self) -> None:
        seen_seeds: list[int] = []
        async def _flaky_pass_on_second(seg_seed: int, attempt: int) -> dict[str, Any]:
            seen_seeds.append(seg_seed)
            if attempt == 0:
                return {"calls": 10, "failures": 2, "tech_failed": True, "tech_failure_reasons": ["tutor_failed"]}
            return {"calls": 12, "failures": 0, "tech_failed": False, "tech_failure_reasons": []}

        res_ok = asyncio.run(
            execute_segment_with_retries(
                attempt_fn=_flaky_pass_on_second, base_seed=42, source_id="p1", dialogue_idx=0, max_retries=MAX_SEGMENT_RETRIES
            )
        )
        self.assertEqual(len(seen_seeds), 2)
        self.assertEqual(seen_seeds[0], seen_seeds[1])
        self.assertEqual(seen_seeds[0], deterministic_segment_seed(42, "p1", 0))
        self.assertEqual(res_ok["retry_count"], 1)
        self.assertFalse(res_ok["tech_failed_final"])
        self.assertEqual(res_ok["calls_total"], 22)
        self.assertEqual(res_ok["failures_total"], 2)

        # Always failing -> stops after 1 + 2 = 3 attempts
        attempts_always_fail = 0
        async def _always_fail(seg_seed: int, attempt: int) -> dict[str, Any]:
            nonlocal attempts_always_fail
            attempts_always_fail += 1
            return {"calls": 5, "failures": 5, "tech_failed": True, "tech_failure_reasons": ["gate_tech_failure"]}

        res_fail = asyncio.run(
            execute_segment_with_retries(
                attempt_fn=_always_fail, base_seed=42, source_id="p2", dialogue_idx=1, max_retries=MAX_SEGMENT_RETRIES
            )
        )
        self.assertEqual(attempts_always_fail, 3)
        self.assertEqual(res_fail["retry_count"], 2)
        self.assertTrue(res_fail["tech_failed_final"])
        self.assertEqual(res_fail["calls_total"], 15)
        self.assertEqual(res_fail["failures_total"], 15)

        # Paired omission drops (p2, 1) from BOTH arms
        recs_a = [
            {"source_id": "p1", "dialogue_idx": 0, "tech_failed_final": False},
            {"source_id": "p2", "dialogue_idx": 1, "tech_failed_final": True},
        ]
        recs_b = [
            {"source_id": "p1", "dialogue_idx": 0, "tech_failed_final": False},
            {"source_id": "p2", "dialogue_idx": 1, "tech_failed_final": False},
        ]
        ka, kb, omit = filter_paired_valid_segments(recs_a, recs_b)
        self.assertEqual(len(ka), 1)
        self.assertEqual(len(kb), 1)
        self.assertEqual(omit["n_omitted_pairs"], 1)
        self.assertEqual(omit["omitted_keys"], ["p2::1"])

    def test_segment_failure_detection_and_author_only_scoring_on_real_shapes(self) -> None:
        def _post(n_scored: int, n_correct: int, failed: int = 0) -> dict[str, Any]:
            return {
                "variants": [{"variant_id": "author_transfer", "n_correct": n_correct, "n_scored": n_scored}],
                "student_attempts": 16,
                "student_failed": failed,
                "grader_calls": n_scored,
                "grader_failures": 0,
            }

        prob_au = {
            "source_id": "au_only_0",
            "selfbuilt_variants": [],
            "author_variant": {"variant_id": "author_transfer", "p_pre": 0.25},
        }
        roll_ok = {"failures": 0}
        gate_ok = {"no_leak": "OK", "teaching": "REJECT", "gate_tech_failed_votes": 0}

        self.assertEqual(posttest_calls(_post(16, 4)), 32)
        self.assertEqual(posttest_failures(_post(8, 4, failed=8)), 8)
        self.assertEqual(posttest_counts(_post(16, 4)), [{"variant_id": "author_transfer", "n_correct": 4, "n_scored": 16}])

        failed, reasons = detect_segment_tech_failure(
            roll=roll_ok, prob=prob_au, post_sb=None, post_auth=_post(16, 8), gate=gate_ok
        )
        self.assertFalse(failed, reasons)
        for roll, post, gate, want in (
            ({"failures": 1}, _post(16, 8), gate_ok, "rollout_failed"),
            (roll_ok, _post(0, 0), gate_ok, "post_auth_unscored"),
            (roll_ok, _post(8, 4, failed=8), gate_ok, "post_auth_tech_failure"),
            (roll_ok, None, gate_ok, "post_auth_missing"),
            (roll_ok, _post(16, 8), {**gate_ok, "gate_tech_failed_votes": 1}, "gate_tech_failure"),
            (roll_ok, _post(16, 8), {**gate_ok, "teaching": "PARSE_FAIL"}, "gate_tech_failure"),
        ):
            failed, reasons = detect_segment_tech_failure(
                roll=roll, prob=prob_au, post_sb=None, post_auth=post, gate=gate
            )
            self.assertTrue(failed)
            self.assertIn(want, reasons)

        sc = score_dialogue_test500(prob_au, None, _post(16, 12))
        self.assertFalse(sc["wnorm_valid"])
        self.assertTrue(sc["author_transfer_valid"])
        self.assertAlmostEqual(sc["author_transfer_g"], 0.75 - 0.25)
        self.assertIsNotNone(sc["author_transfer_norm_g"])
        sc_bad = score_dialogue_test500(prob_au, None, _post(0, 0))
        self.assertFalse(sc_bad["author_transfer_valid"])
        self.assertIsNone(sc_bad["author_transfer_g"])

    def test_pretest_t039_per_sample_failure_accounting_and_resume(self) -> None:
        items = [
            {"source_id": "s1", "variant_id": "easy", "line": "selfbuilt", "tier": "easy", "problem": "1+1?", "answer": "2", "old_p_pre": 0.5},
            {"source_id": "s2", "variant_id": "author_transfer", "line": "author", "tier": "author", "problem": "2+2?", "answer": "4", "old_p_pre": 0.25},
        ]

        class _StubGrader:
            async def grade(self, p: str, a: str, txt: str) -> Any:
                return SimpleNamespace(correct=(a in txt), llm_called=False, is_unknown=False, technical_failure=False)

        call_counter = {"n": 0}
        async def _sampler(msgs: Any, k: int, chunk_n: int) -> dict[str, Any]:
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                # 1 of 2 chunks of n=8 failed -> failed_attempts MUST be 8 (T-039 rule!)
                return {"responses": ["\\boxed{2}"] * 8, "total_attempts": 16, "failed_attempts": 8}
            return {"responses": ["\\boxed{4}"] * 16, "total_attempts": 16, "failed_attempts": 0}

        with tempfile.TemporaryDirectory() as td:
            pt_dir = Path(td) / "pretest"
            res1 = asyncio.run(
                run_batched_pretest_500_async(
                    items=items, pretest_dir=pt_dir, student_clients=[], student_model="stu",
                    grader=_StubGrader(), k_samples=16, chunk_n=8, student_sampler_fn=_sampler,
                )
            )
            self.assertEqual(res1["calls"], 32)
            self.assertEqual(res1["failures"], 8)  # 1 failed chunk of n=8 => 8 failures!

            # Resume run must NOT call sampler again (0 new calls)
            res2 = asyncio.run(
                run_batched_pretest_500_async(
                    items=items, pretest_dir=pt_dir, student_clients=[], student_model="stu",
                    grader=_StubGrader(), k_samples=16, chunk_n=8, student_sampler_fn=_sampler,
                )
            )
            self.assertEqual(call_counter["n"], 2)  # unchanged!
            self.assertEqual(res2["n_items"], 2)

            # Descriptive T-049 comparison
            t049_ckpt = Path(td) / "t049_pretest.jsonl"
            t049_ckpt.write_text(
                json.dumps({"source_id": "s1", "variant_id": "easy", "p_pre": 0.8}) + "\n"
                + json.dumps({"source_id": "s2", "variant_id": "author_transfer", "p_pre": 0.7}) + "\n",
                encoding="utf-8",
            )
            cmp = compare_pretest_vs_t049(
                new_records_by_key=res2["records_by_key"],
                t049_ckpt_candidates=[t049_ckpt],
                intersection_492_ids=["s1", "s2"],
            )
            self.assertTrue(cmp["t049_found"])
            self.assertEqual(cmp["selfbuilt_492"]["n_paired"], 1)
            self.assertEqual(cmp["author_492"]["n_paired"], 1)

    def test_verdicts_494_weighted_sensitivity_and_privacy_sentinel(self) -> None:
        # Pre-registered Batch A verdicts
        self.assertEqual(
            evaluate_primary_verdict({"ci_lo": 0.01}, {"ci_lo": 0.02})["verdict_code"],
            "BOTH_LINES_SIG_WIN_OVER_EDUARDO27B",
        )
        self.assertEqual(
            evaluate_primary_verdict({"ci_lo": 0.01}, {"ci_lo": -0.01})["verdict_code"],
            "SINGLE_LINE_SIG_WIN",
        )
        self.assertEqual(
            evaluate_primary_verdict({"ci_lo": -0.01}, {"ci_lo": 0.0})["verdict_code"],
            "NO_SIG_WIN_V1_BASELINE",
        )
        # Pre-registered Batch B > +0.02 cross-batch threshold
        vb_no = evaluate_batch_b_verdict({"ci_lo": 0.019}, {"ci_lo": 0.020})
        self.assertFalse(vb_no["self_499_pass"])
        self.assertFalse(vb_no["author_493_pass"])
        vb_yes = evaluate_batch_b_verdict({"ci_lo": 0.021}, {"ci_lo": 0.05})
        self.assertTrue(vb_yes["self_499_pass"])
        self.assertTrue(vb_yes["author_493_pass"])

        # Synthetic records testing 494 duplicate weighting (w=2 vs w=1) and summary structure
        recs = []
        for arm, shift in (("CS-BSP-27B-SFT", 0.30), ("C7_edu27b", 0.10), ("C3_think", 0.05)):
            for idx, (sid, in_sb, in_au, in_492, w, g_extra) in enumerate([
                ("p1", True, True, True, 1, 0.0),
                ("p2", True, True, True, 1, 0.0),
                ("p3", True, False, False, 0, 0.0),
                ("p4", False, True, False, 2, 0.30),  # duplicate author row weighted 2x!
            ]):
                recs.append({
                    "arm_id": arm,
                    "source_id": sid,
                    "in_selfbuilt_499": in_sb,
                    "in_author_493": in_au,
                    "in_t049_492": in_492,
                    "author_row_weight": w,
                    "dialogue_idx": 0,
                    "tech_failed_final": False,
                    "wnorm_valid": in_sb,
                    "wnorm_g_over_w": (shift if in_sb else 0.0),
                    "author_transfer_valid": in_au,
                    "author_transfer_g": ((shift + g_extra) if in_au else None),
                    "author_transfer_norm_g": ((shift + g_extra) if in_au else None),
                    "tier_gw_groups": {
                        "by_gen_tier_3band": {"easy": {"valid": True, "g_over_w": shift}} if in_sb else {},
                        "by_pretest_tier": {"easy": {"valid": True, "g_over_w": shift}} if in_sb else {},
                    },
                    "no_leak": "OK",
                    "teaching": "OK",
                    "ever_solved": True,
                    "eoc_used": True,
                    "hit_10": False,
                    "worked_boxed_correct": True,
                    "teacher_turns": 4,
                    "blanked_teacher_turns": 0,
                    "phase_parsed_turns": 2,
                    "phase2_triggered": True,
                    "phase3_triggered": True,
                    "anchor_tail_turns": 2,
                    "anchor_tail_any": True,
                    "turn1_think_tokens": 200,
                    "turn2p_think_tokens_sum": 300,
                    "turn2p_think_turns": 3,
                    "visible_tokens_sum": 400,
                    "finish_reason": "eoc",
                    "clamped_turns": 0,
                    "calls": 20,
                    "failures": 0,
                    "retry_count": 0,
                })

        summary = summarize_test500_results(
            recs,
            arms=("CS-BSP-27B-SFT", "C7_edu27b", "C3_think"),
            seed=42,
            bootstrap_draws=200,
            t041_upstream_overlap_ids=["p1"],
        )
        # Dedup author mean for SFT: (0.30 + 0.30 + 0.60) / 3 = 0.40
        # Weighted 494 author mean for SFT: (0.30*1 + 0.30*1 + 0.60*2) / 4 = 0.45
        m_dedup = summary["table1_author_493_dedup"]["arms"]["CS-BSP-27B-SFT"]["author_all_g"]["mean"]
        m_494 = summary["table2_author_494_sensitivity"]["arms"]["CS-BSP-27B-SFT"]["author_494_weighted_g"]["mean"]
        self.assertAlmostEqual(m_dedup, 0.40, places=5)
        self.assertAlmostEqual(m_494, 0.45, places=5)
        self.assertEqual(len(summary["mandatory_qualifiers"]), len(MANDATORY_QUALIFIERS))
        self.assertEqual(summary["table3_mechanism"]["CS-BSP-27B-SFT"]["eight_cell_crosstab"]["TTT"], 4)

        # Privacy sentinel
        secret_snip = "UNIQUE_RAW_PROBLEM_TEXT_SHOULD_NEVER_APPEAR_IN_SUMMARY"
        assert_zero_text_leak_in_summary(summary, [secret_snip])
        with self.assertRaises(AssertionError):
            assert_zero_text_leak_in_summary({**summary, "leaked": secret_snip}, [secret_snip])


if __name__ == "__main__":
    unittest.main()
