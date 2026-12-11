"""Stage-0 unit tests for T-054 W1 (synthetic data only, no real problems/answers/dialogues)."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for _p in (CODE_ROOT, PRO5000_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from training.context_mining.analysis import within_problem_ols_regression  # noqa: E402
from training.context_mining.features import CachedMathGrader  # noqa: E402
from training.context_mining.mining_runner import assert_no_forbidden_text_leak  # noqa: E402
from training.trace_proxy.analysis_ext import (  # noqa: E402
    defect_remedy_gain,
    paired_condition_gap,
    paired_gain_difference,
)
from training.trace_proxy.inventory_ext import load_all_runs  # noqa: E402
from training.trace_proxy.proxy_metrics import (  # noqa: E402
    compute_proxy_metrics,
    compute_schema_coverage,
    extract_final_student_solution,
    structure_flags,
)
from training.trace_proxy.t054_runner import (  # noqa: E402
    EXPECTED_REF_SHA256,
    EXPECTED_SCHEMA_SHA256,
    assert_artefact_hashes,
    assert_grader_versions,
    run_stage1,
    verify_grader_versions,
)

FAKE_PROBLEM = "FAKEPROBLEM_ALPHA_TEXT_0001"
FAKE_ANSWER = "FAKEANSWERTOKEN_0001"
FAKE_TUTOR = "FAKETUTOR_UTTERANCE_0001"
FAKE_STUDENT = "FAKESTUDENT_SOLUTION_0001"


class _WhitespaceTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return str(text or "").split()


def _simple_equiv_verify(pred: str, gold: str) -> bool:
    return str(pred).strip() == str(gold).strip()


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _make_run(
    root: Path,
    run_dir_name: str,
    records_rel: str,
    transcripts_rel: str,
    *,
    conditions: Sequence[str],
    source_ids: Sequence[str],
    final_texts: Mapping[tuple[str, str], str],
) -> None:
    run_dir = root / run_dir_name
    records: list[dict[str, Any]] = []
    for cid in conditions:
        for sid in source_ids:
            for d_idx in (0, 1):
                records.append(
                    {
                        "condition": cid,
                        "source_id": sid,
                        "dialogue_idx": d_idx,
                        "no_leak": "OK",
                        "teaching": "OK",
                        "wnorm_valid": True,
                        "wnorm_g_over_w": 0.2 + 0.1 * d_idx,
                        "author_transfer_valid": True,
                        "author_transfer_g": 0.1 + 0.1 * d_idx,
                    }
                )
    _write_jsonl(run_dir / records_rel, records)

    tx_rows: list[dict[str, Any]] = []
    for cid in conditions:
        for sid in source_ids:
            for d_idx in (0, 1):
                final_text = final_texts.get((cid, sid), FAKE_STUDENT)
                tx_rows.append(
                    {
                        "condition": cid,
                        "source_id": sid,
                        "dialogue_idx": d_idx,
                        "messages": [
                            {"role": "user", "content": f"This is the problem I am trying to understand: {FAKE_PROBLEM}"},
                            {"role": "assistant", "content": FAKE_TUTOR},
                            {"role": "user", "content": "intermediate fake attempt"},
                            {"role": "assistant", "content": FAKE_TUTOR},
                            {"role": "user", "content": final_text},
                        ],
                    }
                )
    _write_jsonl(run_dir / transcripts_rel, tx_rows)


def _synthetic_schema() -> dict[str, Any]:
    return {
        "problem_id": "p1",
        "split": "dev",
        "core_concepts": ["FAKECONCEPT alpha theorem"],
        "transferable_steps": ["fakestep beta gamma procedure"],
        "key_milestones": [
            {
                "step_idx": 1,
                "description": "fakemilestone delta action",
                "canonical_expr": "7x+3",
            }
        ],
        "common_pitfalls": ["fakepitfall epsilon"],
        "self_check_final_answer": FAKE_ANSWER,
    }


class TestTraceProxy(unittest.TestCase):
    def test_01_run_record_parsing_and_final_solution_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_run(
                root,
                "t038_style",
                "t038_records.jsonl",
                "transcripts/c1.jsonl",
                conditions=["C3"],
                source_ids=["p1", "p2"],
                final_texts={("C3", "p1"): f"{FAKE_STUDENT} one", ("C3", "p2"): f"{FAKE_STUDENT} two"},
            )
            _make_run(
                root,
                "t042_style",
                "full/probe_c_records.jsonl",
                "full/transcripts/sw.jsonl",
                conditions=["SW"],
                source_ids=["p1", "p2"],
                final_texts={("SW", "p1"): f"{FAKE_STUDENT} three", ("SW", "p2"): f"{FAKE_STUDENT} four"},
            )
            _make_run(
                root,
                "t051_style",
                "full/stage1_records.jsonl",
                "full/transcripts/b1.jsonl",
                conditions=["B1"],
                source_ids=["p1", "p2"],
                final_texts={("B1", "p1"): f"{FAKE_STUDENT} five", ("B1", "p2"): f"{FAKE_STUDENT} six"},
            )
            specs = (
                {
                    "source_task": "T-038",
                    "run_dir_name": "t038_style",
                    "records_relpaths": ("t038_records.jsonl",),
                    "transcripts_relpaths": ("transcripts",),
                    "pool": "dev",
                },
                {
                    "source_task": "T-042",
                    "run_dir_name": "t042_style",
                    "records_relpaths": ("full/probe_c_records.jsonl",),
                    "transcripts_relpaths": ("full/transcripts",),
                    "pool": "dev",
                },
                {
                    "source_task": "T-051",
                    "run_dir_name": "t051_style",
                    "records_relpaths": ("full/stage1_records.jsonl",),
                    "transcripts_relpaths": ("full/transcripts",),
                    "pool": "dev",
                },
            )
            rows, entries, metas = load_all_runs(
                root, dev_source_ids={"p1", "p2"}, run_specs=specs
            )
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(entries), 3)
            self.assertTrue(all(e["included"] for e in entries))
            self.assertTrue(all(m["run_dir_exists"] for m in metas))

            by_key = {(r["run_dir_name"], r["condition"], r["source_id"], r["dialogue_idx"]): r for r in rows}
            final = extract_final_student_solution(
                by_key[("t038_style", "C3", "p1", 0)]["messages"]
            )
            self.assertEqual(final, f"{FAKE_STUDENT} one")
            self.assertNotIn(FAKE_TUTOR, final or "")
            self.assertNotIn(FAKE_PROBLEM, final or "")
            self.assertNotIn("intermediate fake attempt", final or "")

            # tutor-only dialogue must yield no final solution at all
            self.assertIsNone(
                extract_final_student_solution(
                    [{"role": "user", "content": FAKE_PROBLEM}, {"role": "assistant", "content": FAKE_TUTOR}]
                )
            )

    def test_02_proxy_metrics_exact_and_schema_only_version(self) -> None:
        tok = _WhitespaceTokenizer()
        grader = CachedMathGrader(verify_fn=_simple_equiv_verify, use_math_verify_parse_filter=False)
        schema = _synthetic_schema()

        msgs = [
            {"role": "user", "content": FAKE_PROBLEM},
            {"role": "assistant", "content": FAKE_TUTOR},
            {
                "role": "user",
                "content": f"FAKECONCEPT alpha theorem applies here. \\boxed{{{FAKE_ANSWER}}}",
            },
        ]
        m = compute_proxy_metrics(
            msgs,
            source_answer=FAKE_ANSWER,
            schema_row=schema,
            tokenizer=tok,
            grader=grader,
            verbose_threshold=5,
        )
        self.assertTrue(m.has_final_solution)
        self.assertAlmostEqual(m.schema_cov, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m.schema_recall_mean, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m.milestone_expr_cov, 0.0, places=12)
        self.assertTrue(m.final_answer_correct)
        self.assertTrue(m.has_boxed)
        self.assertTrue(m.think_balanced)
        self.assertTrue(m.struct_ok)
        self.assertAlmostEqual(m.proxy_full, (1.0 / 3.0 + 1.0 + 1.0) / 3.0, places=12)
        self.assertAlmostEqual(m.proxy_schema_only, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(m.proxy_bc, 1.0, places=12)
        self.assertTrue(m.defect_missing_key_steps)
        self.assertFalse(m.defect_wrong_conclusion)
        self.assertFalse(m.defect_unclosed)
        self.assertTrue(m.defect_verbose)  # 5 words > verbose_threshold=5 is False -> check below
        self.assertEqual(m.final_tokens, 6)

        # schema-only version must not depend on answer/structure metrics
        msgs_zero = [
            {"role": "user", "content": FAKE_PROBLEM},
            {"role": "user", "content": f"unrelated words only \\boxed{{{FAKE_ANSWER}}}"},
        ]
        m0 = compute_proxy_metrics(
            msgs_zero,
            source_answer=FAKE_ANSWER,
            schema_row=schema,
            tokenizer=tok,
            grader=grader,
            verbose_threshold=100,
        )
        self.assertAlmostEqual(m0.schema_cov, 0.0, places=12)
        self.assertAlmostEqual(m0.proxy_schema_only, 0.0, places=12)
        self.assertAlmostEqual(m0.proxy_full, (0.0 + 1.0 + 1.0) / 3.0, places=12)

        # unclosed think block -> struct_ok False and defect_unclosed True
        msgs_unclosed = [
            {"role": "user", "content": FAKE_PROBLEM},
            {"role": "user", "content": f"<think> partial reasoning \\boxed{{{FAKE_ANSWER}}}"},
        ]
        m1 = compute_proxy_metrics(
            msgs_unclosed,
            source_answer=FAKE_ANSWER,
            schema_row=schema,
            tokenizer=tok,
            grader=grader,
            verbose_threshold=100,
        )
        self.assertEqual(m1.think_open, 1)
        self.assertEqual(m1.think_close, 0)
        self.assertFalse(m1.think_balanced)
        self.assertFalse(m1.struct_ok)
        self.assertTrue(m1.defect_unclosed)

        # wrong conclusion
        msgs_wrong = [
            {"role": "user", "content": FAKE_PROBLEM},
            {"role": "user", "content": "FAKECONCEPT alpha theorem \\boxed{WRONGVALUE}"},
        ]
        m2 = compute_proxy_metrics(
            msgs_wrong,
            source_answer=FAKE_ANSWER,
            schema_row=schema,
            tokenizer=tok,
            grader=grader,
            verbose_threshold=100,
        )
        self.assertFalse(m2.final_answer_correct)
        self.assertTrue(m2.defect_wrong_conclusion)

        # milestone expression coverage when the canonical expression is reproduced
        cov_hit = compute_schema_coverage(schema, "we reach 7x+3 and stop")
        self.assertAlmostEqual(cov_hit["milestone_expr_cov"], 1.0, places=12)
        cov_miss = compute_schema_coverage(schema, "we reach 7x+9 and stop")
        self.assertAlmostEqual(cov_miss["milestone_expr_cov"], 0.0, places=12)

        # no schema -> schema metrics undefined, b/c metrics still defined
        m3 = compute_proxy_metrics(
            msgs,
            source_answer=FAKE_ANSWER,
            schema_row=None,
            tokenizer=tok,
            grader=grader,
            verbose_threshold=100,
        )
        self.assertIsNone(m3.schema_cov)
        self.assertIsNone(m3.proxy_full)
        self.assertIsNone(m3.defect_missing_key_steps)
        self.assertAlmostEqual(m3.proxy_bc, 1.0, places=12)

        self.assertEqual(structure_flags("no tags here")["struct_ok"], False)

    def test_03_within_problem_fe_and_bootstrap_exact(self) -> None:
        rows: list[dict[str, Any]] = []
        for p_idx, base in enumerate((0.80, 0.40, 0.10, 0.55, 0.25)):
            sid = f"p{p_idx}"
            for d_idx, x in enumerate((0.0, 0.25, 0.5, 1.0)):
                rows.append(
                    {
                        "source_id": sid,
                        "condition": "C3",
                        "no_leak": "OK",
                        "teaching": "OK",
                        "wnorm_valid": True,
                        "wnorm_g_over_w": base + 0.25 * x,
                        "author_transfer_valid": True,
                        "author_transfer_g": base + 0.25 * x,
                        "proxy_full": x,
                    }
                )

        res = within_problem_ols_regression(
            rows, feature_keys=["proxy_full"], cell="self_all", only_final_correct=False,
            seed=42, draws=10000,
        )
        coef = res["coefficients"]["proxy_full"]
        self.assertEqual(res["n_problems"], 5)
        self.assertEqual(res["n_dialogues"], 20)
        self.assertAlmostEqual(coef["slope_per_raw_unit"], 0.25, places=9)

        xs = np.array([[0.0, 0.25, 0.5, 1.0]] * 5, dtype=np.float64)
        x_dm = xs - xs.mean(axis=1, keepdims=True)
        sd_within = float(np.sqrt(np.mean(x_dm ** 2)))
        self.assertAlmostEqual(coef["sd_within"], sd_within, places=12)
        self.assertAlmostEqual(coef["beta_per_1sd"], 0.25 * sd_within, places=9)
        self.assertLessEqual(coef["ci_lo"], coef["beta_per_1sd"])
        self.assertGreaterEqual(coef["ci_hi"], coef["beta_per_1sd"])

        res2 = within_problem_ols_regression(
            rows, feature_keys=["proxy_full"], cell="self_all", only_final_correct=False,
            seed=42, draws=10000,
        )
        self.assertEqual(res2["coefficients"]["proxy_full"]["ci_lo"], coef["ci_lo"])
        self.assertEqual(res2["coefficients"]["proxy_full"]["ci_hi"], coef["ci_hi"])

        # identical problems -> bootstrap distribution collapses onto the point estimate
        ident_rows: list[dict[str, Any]] = []
        for p_idx in range(4):
            sid = f"q{p_idx}"
            for x in (0.0, 0.5, 1.0):
                ident_rows.append(
                    {
                        "source_id": sid,
                        "condition": "C3",
                        "no_leak": "OK",
                        "teaching": "OK",
                        "wnorm_valid": True,
                        "wnorm_g_over_w": 0.3 + 0.4 * x,
                        "proxy_full": x,
                    }
                )
        ident = within_problem_ols_regression(
            ident_rows, feature_keys=["proxy_full"], cell="self_all", only_final_correct=False,
            seed=42, draws=10000,
        )
        ic = ident["coefficients"]["proxy_full"]
        self.assertAlmostEqual(ic["slope_per_raw_unit"], 0.4, places=9)
        self.assertAlmostEqual(ic["ci_lo"], ic["beta_per_1sd"], places=9)
        self.assertAlmostEqual(ic["ci_hi"], ic["beta_per_1sd"], places=9)

        # defect remedy gain: constant +0.30 per problem -> CI collapses
        gain_rows: list[dict[str, Any]] = []
        for p_idx in range(4):
            sid = f"g{p_idx}"
            for flag, gw in ((True, 0.20), (False, 0.50)):
                gain_rows.append(
                    {
                        "source_id": sid,
                        "condition": "C3",
                        "no_leak": "OK",
                        "teaching": "OK",
                        "wnorm_valid": True,
                        "wnorm_g_over_w": gw,
                        "defect_a": flag,
                        "defect_b": not flag,
                    }
                )
        g = defect_remedy_gain(gain_rows, flag_key="defect_a", cell="self_all", seed=42, draws=10000)
        self.assertAlmostEqual(g["gain"], 0.30, places=9)
        self.assertAlmostEqual(g["ci_lo"], 0.30, places=9)
        self.assertAlmostEqual(g["ci_hi"], 0.30, places=9)

        pd = paired_gain_difference(
            gain_rows, flag_a="defect_a", flag_b="defect_b", cell="self_all", seed=42, draws=10000
        )
        self.assertAlmostEqual(pd["diff"], 0.60, places=9)
        self.assertAlmostEqual(pd["ci_lo"], 0.60, places=9)
        self.assertAlmostEqual(pd["ci_hi"], 0.60, places=9)

        gap = paired_condition_gap(
            rows, cond_a="C3", cond_b="C3", value_key="proxy_full", seed=42, draws=1000
        )
        self.assertAlmostEqual(gap["diff"], 0.0, places=12)

    def test_04_zero_text_leak_sentinel_and_file_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_root = root / "runs"
            _make_run(
                runs_root,
                "t038_style",
                "t038_records.jsonl",
                "transcripts/c3.jsonl",
                conditions=["C3"],
                source_ids=["p1", "p2"],
                final_texts={
                    ("C3", "p1"): f"FAKECONCEPT alpha theorem \\boxed{{{FAKE_ANSWER}}} {FAKE_STUDENT}",
                    ("C3", "p2"): f"<think> unclosed {FAKE_STUDENT}",
                },
            )
            specs = (
                {
                    "source_task": "T-038",
                    "run_dir_name": "t038_style",
                    "records_relpaths": ("t038_records.jsonl",),
                    "transcripts_relpaths": ("transcripts",),
                    "pool": "dev",
                },
            )
            run_dir = root / "out"
            answers = {"p1": FAKE_ANSWER, "p2": FAKE_ANSWER}
            schemas = {"p1": _synthetic_schema(), "p2": _synthetic_schema()}
            refs = {"p1": f"FAKECONCEPT alpha theorem 7x+3 \\boxed{{{FAKE_ANSWER}}}"}

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, summary = run_stage1(
                    run_dir=run_dir,
                    runs_root=runs_root,
                    answers_by_sid=answers,
                    schemas_by_pid=schemas,
                    ref_solutions_by_pid=refs,
                    tokenizer=_WhitespaceTokenizer(),
                    grader=CachedMathGrader(
                        verify_fn=_simple_equiv_verify, use_math_verify_parse_filter=False
                    ),
                    pkg_versions={"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"},
                    seed=42,
                    bootstrap_draws=200,
                    run_specs=specs,
                    verbose_threshold=3,
                )
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("status: T054_W1_STAGE1_DONE", out)

            needles = [FAKE_PROBLEM, FAKE_ANSWER, FAKE_TUTOR, FAKE_STUDENT, "FAKECONCEPT", "7x+3"]
            for needle in needles:
                self.assertNotIn(needle, out)
                self.assertNotIn(needle, (run_dir / "stage1.log").read_text(encoding="utf-8"))
                self.assertNotIn(
                    needle, (run_dir / "t054_w1_summary.json").read_text(encoding="utf-8")
                )
                self.assertNotIn(
                    needle, (run_dir / "segment_metrics.jsonl").read_text(encoding="utf-8")
                )

            for name in ("t054_w1_summary.json", "segment_metrics.jsonl", "stage1.log"):
                mode = stat.S_IMODE(os.stat(run_dir / name).st_mode)
                self.assertEqual(mode, 0o600, name)

            # the sentinel itself must fire when text does leak
            with self.assertRaises(AssertionError):
                assert_no_forbidden_text_leak({"leak": FAKE_STUDENT}, [FAKE_STUDENT])

            self.assertEqual(summary["counts"]["n_rows"], 4)

    def test_05_grader_version_gate(self) -> None:
        assert_grader_versions(
            {"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2"}
        )
        with self.assertRaises(RuntimeError):
            assert_grader_versions(
                {"math-verify": "0.9.0", "latex2sympy2-extended": "1.10.2"}
            )
        with self.assertRaises(RuntimeError):
            assert_grader_versions(
                {"math-verify": "0.8.0", "latex2sympy2-extended": "1.11.0"}
            )
        with self.assertRaises(RuntimeError):
            assert_grader_versions({"math-verify": None, "latex2sympy2-extended": None})

        real = verify_grader_versions()
        if real.get("math-verify") is not None or real.get("latex2sympy2-extended") is not None:
            assert_grader_versions(real)


    def test_06_pinned_artefact_hash_gate(self) -> None:
        assert_artefact_hashes(EXPECTED_SCHEMA_SHA256, EXPECTED_REF_SHA256)
        with self.assertRaises(RuntimeError):
            assert_artefact_hashes("0" * 64, EXPECTED_REF_SHA256)
        with self.assertRaises(RuntimeError):
            assert_artefact_hashes(EXPECTED_SCHEMA_SHA256, "0" * 64)
        with self.assertRaises(RuntimeError):
            assert_artefact_hashes(None, None)


if __name__ == "__main__":
    unittest.main()
