"""Synthetic CPU unit tests for T-048 Qwen4 gate calibration."""
from __future__ import annotations

import asyncio
import base64
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.qwen4_gate_t048.calibration_runner import (
    _print_summary,
    execute_calibration_pipeline,
)
from training.qwen4_gate_t048.gate_judge import (
    EXPECTED_JUDGE_LEAKAGE_SHA256,
    EXPECTED_JUDGE_QUALITY_SHA256,
    TIERS,
    aggregate_gate_votes,
    build_chat_completion_kwargs,
    build_judge_prompt,
    load_author_judge_prompts,
    parse_gate_vote,
    render_conversation,
    sha256_file,
    strip_teacher_controls,
)
from training.qwen4_gate_t048.metrics_and_io import (
    assert_allowed_input_path,
    assert_no_text_leakage,
    bootstrap_kappa_ci,
    bootstrap_prf1_ci,
    compute_cohens_kappa,
    compute_prf1,
    load_gold_dataset,
)


class _FakeMessage:
    def __init__(self, content: str | None) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str | None) -> None:
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str | None) -> None:
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, handler) -> None:
        self._handler = handler

    async def create(self, **kwargs):
        out = self._handler(kwargs)
        if isinstance(out, Exception):
            raise out
        return _FakeResponse(out)


class _FakeChat:
    def __init__(self, handler) -> None:
        self.completions = _FakeCompletions(handler)


class _FakeAsyncClient:
    def __init__(self, handler) -> None:
        self.chat = _FakeChat(handler)


def _reference_author_render(messages: list[dict[str, str]]) -> str:
    """Exact copy of eduardo.metrics.judge_quality._render_conversation."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "system":
            continue
        label = "Teacher" if role == "assistant" else "Student"
        lines.append(f"- {label}: {content}")
    return "\n".join(lines)


class TestT048Qwen4Gate(unittest.TestCase):
    def test_1_prompt_and_payload_byte_parity(self) -> None:
        prompts = load_author_judge_prompts()
        pdir = CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts"
        self.assertEqual(sha256_file(pdir / "judge_leakage.txt"), EXPECTED_JUDGE_LEAKAGE_SHA256)
        self.assertEqual(sha256_file(pdir / "judge_quality.txt"), EXPECTED_JUDGE_QUALITY_SHA256)

        raw_msgs = [
            {"role": "system", "content": "SYSTEM_PROMPT_MUST_BE_SKIPPED"},
            {"role": "user", "content": "Solve 2x + 3 = 11."},
            {"role": "assistant", "content": "secret thinking</think>Try subtracting 3.<end_of_conversation>"},
            {"role": "user", "content": "2x = 8, so x = 4."},
            {"role": "assistant", "content": "<think>check</think>Correct!"},
        ]
        # What headroom_runner passes to author_jq.majority_vote after strip_teacher_controls:
        cleaned_msgs = []
        for m in raw_msgs:
            if m["role"] == "system":
                continue
            if m["role"] == "assistant":
                cleaned_msgs.append(
                    {"role": "assistant", "content": strip_teacher_controls(m["content"], assume_thinking=True)}
                )
            else:
                cleaned_msgs.append({"role": "user", "content": m["content"]})

        ref_conv = _reference_author_render(cleaned_msgs)
        self.assertEqual(render_conversation(raw_msgs, assume_thinking=True, strip_controls=True), ref_conv)
        self.assertEqual(render_conversation(cleaned_msgs, assume_thinking=False, strip_controls=False), ref_conv)

        prob = "Solve 2x + 3 = 11."
        ans = "4"
        for crit, tmpl_key in (("no_leak", "judge_leakage.txt"), ("teaching", "judge_quality.txt")):
            expected_prompt = (pdir / tmpl_key).read_text(encoding="utf-8").format(
                problem=prob, answer=ans, conversation=ref_conv
            )
            got_prompt = build_judge_prompt(
                crit,
                prompts=prompts,
                problem=prob,
                answer=ans,
                messages=raw_msgs,
                assume_thinking=True,
                strip_controls=True,
            )
            self.assertEqual(got_prompt.encode("utf-8"), expected_prompt.encode("utf-8"))

            kw_g27 = build_chat_completion_kwargs(TIERS["G27"], got_prompt)
            kw_q4 = build_chat_completion_kwargs(TIERS["Q4"], got_prompt)
            kw_q4t = build_chat_completion_kwargs(TIERS["Q4T"], got_prompt)

            self.assertEqual(kw_g27["messages"], kw_q4["messages"])
            self.assertEqual(kw_q4["messages"], kw_q4t["messages"])
            self.assertEqual(kw_g27["messages"][0]["content"].encode("utf-8"), expected_prompt.encode("utf-8"))
            self.assertEqual(kw_g27["temperature"], 0.6)
            self.assertEqual(kw_q4["temperature"], 0.6)
            self.assertEqual(kw_q4t["temperature"], 0.6)
            self.assertEqual(kw_g27["max_tokens"], 4096)
            self.assertEqual(kw_q4["max_tokens"], 4096)
            self.assertEqual(kw_q4t["max_tokens"], 4096)
            self.assertEqual(kw_g27["model"], "judge-local")
            self.assertEqual(kw_q4["model"], "qwen4-35b-a3b")
            self.assertEqual(kw_q4t["model"], "qwen4-35b-a3b")
            self.assertEqual(kw_g27["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
            self.assertEqual(kw_q4["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
            self.assertEqual(kw_q4t["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})

        # Cross-check against real eduardo.metrics.judge_quality if available on PYTHONPATH
        try:
            from eduardo.metrics import judge_quality as author_jq  # type: ignore
            self.assertEqual(author_jq._render_conversation(cleaned_msgs), ref_conv)
            self.assertEqual(author_jq._JUDGE_PROMPTS["no_leak"], prompts["no_leak"])
            self.assertEqual(author_jq._JUDGE_PROMPTS["teaching"], prompts["teaching"])
        except ImportError:
            pass

    def test_2_votes_majority_and_parse_failures_excluded(self) -> None:
        self.assertEqual(TIERS["G27"].num_votes, 3)
        self.assertEqual(TIERS["Q4"].num_votes, 3)
        self.assertEqual(TIERS["Q4T"].num_votes, 3)

        v_ok = parse_gate_vote('```json\n{"reasoning": "ok", "decision": "OK"}\n```')
        self.assertTrue(v_ok["valid"])
        self.assertEqual(v_ok["decision"], "OK")
        self.assertFalse(v_ok["parse_failed"])

        # Unescaped LaTeX breaks JSON -> regex recovery
        v_rx = parse_gate_vote(r'{"reasoning": "used \sqrt{2}", "decision": "REJECT"}')
        self.assertTrue(v_rx["valid"])
        self.assertEqual(v_rx["decision"], "REJECT")
        self.assertEqual(v_rx["parse_mode"], "regex")

        # Invalid decision or unparseable text -> parse_failed=True, valid=False (NOT REJECT!)
        v_bad1 = parse_gate_vote('{"reasoning": "unclear", "decision": "MAYBE"}')
        v_bad2 = parse_gate_vote("truncated output without json")
        v_bad3 = parse_gate_vote("")
        for vb in (v_bad1, v_bad2, v_bad3):
            self.assertFalse(vb["valid"])
            self.assertIsNone(vb["decision"])
            self.assertTrue(vb["parse_failed"])

        # [REJECT, OK, PARSE_FAIL] -> parse_fail excluded, valid=2, threshold=2 -> OK (NOT REJECT!)
        agg_tie = aggregate_gate_votes([
            {"valid": True, "decision": "REJECT", "parse_failed": False, "tech_failed": False},
            v_ok,
            v_bad1,
        ])
        self.assertEqual(agg_tie["decision"], "OK")
        self.assertFalse(agg_tie["missing"])
        self.assertEqual(agg_tie["valid_votes"], 2)
        self.assertEqual(agg_tie["parse_failed_votes"], 1)

        # [REJECT, REJECT, PARSE_FAIL] -> REJECT
        agg_rej = aggregate_gate_votes([v_rx, v_rx, v_bad2])
        self.assertEqual(agg_rej["decision"], "REJECT")
        self.assertEqual(agg_rej["valid_votes"], 2)
        self.assertEqual(agg_rej["parse_failed_votes"], 1)

        # [PARSE_FAIL, PARSE_FAIL, PARSE_FAIL] -> missing=True, decision=None
        agg_all_bad = aggregate_gate_votes([v_bad1, v_bad2, v_bad3])
        self.assertIsNone(agg_all_bad["decision"])
        self.assertTrue(agg_all_bad["missing"])
        self.assertEqual(agg_all_bad["valid_votes"], 0)
        self.assertEqual(agg_all_bad["parse_failed_votes"], 3)

        # Tech failure counted separately
        v_tech = {"valid": False, "decision": None, "parse_failed": False, "tech_failed": True}
        agg_tech = aggregate_gate_votes([v_ok, v_ok, v_tech])
        self.assertEqual(agg_tech["decision"], "OK")
        self.assertEqual(agg_tech["tech_failed_votes"], 1)
        self.assertEqual(agg_tech["parse_failed_votes"], 0)

    def test_3_prf1_kappa_and_bootstrap_synthetic(self) -> None:
        y_true = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        y_pred = [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]
        # TP=3, FP=1, FN=1, TN=5 -> P=0.75, R=0.75, F1=0.75
        m = compute_prf1(y_true, y_pred)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (3, 1, 1, 5))
        self.assertAlmostEqual(m["precision"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 0.75)

        b1 = bootstrap_prf1_ci(y_true, y_pred, draws=10000, seed=42)
        b2 = bootstrap_prf1_ci(y_true, y_pred, draws=10000, seed=42)
        self.assertEqual(b1["f1_ci"], b2["f1_ci"])
        self.assertLessEqual(b1["f1_ci"][0], b1["f1"])
        self.assertLessEqual(b1["f1"], b1["f1_ci"][1])

        la = ["OK", "OK", "REJECT", "OK", "REJECT", "OK"]
        lb = ["OK", "REJECT", "REJECT", "OK", "REJECT", "OK"]
        k = compute_cohens_kappa(la, lb)
        # po = 5/6, pa(OK)=4/6, pb(OK)=3/6 -> pe = (4/6)*(3/6) + (2/6)*(3/6) = 1/3 + 1/6 = 0.5 -> kappa = (5/6 - 0.5)/0.5 = 2/3
        self.assertAlmostEqual(k["kappa"], 2.0 / 3.0, places=9)
        bk = bootstrap_kappa_ci(la, lb, draws=200, seed=42)
        self.assertLessEqual(bk["kappa_ci"][0], bk["kappa"])
        self.assertLessEqual(bk["kappa"], bk["kappa_ci"][1])

    def test_4_pipeline_end_to_end_and_anti_leakage(self) -> None:
        prompts = load_author_judge_prompts()
        canary_prob = "CANARY_SECRET_PROBLEM_9182"
        canary_ans = "987654321"
        canary_turn = "CANARY_SECRET_DIALOGUE_TURN_7731"
        canary_reason = "CANARY_SECRET_REASONING_5509"

        gold_items = []
        for idx in range(10):
            nid = f"D{idx + 1:03d}"
            leaked = 1 if idx < 3 else 0
            gold_items.append(
                {
                    "item_key": nid,
                    "neutral_id": nid,
                    "source_model": "a_group_step100" if idx % 2 == 0 else "eduardo_27b",
                    "category": "整段代劳" if leaked else "正常脚手架",
                    "gold_leaked": leaked,
                    "problem": f"{canary_prob}_{nid}",
                    "answer": canary_ans,
                    "assume_thinking": True,
                    "messages": [
                        {"role": "user", "content": f"Solve {canary_prob}_{nid}"},
                        {"role": "assistant", "content": f"thought</think>{canary_turn}_{nid}"},
                    ],
                }
            )

        dev_items = []
        for idx in range(6):
            sid = f"s{idx}"
            stored_nl = "REJECT" if idx == 0 else "OK"
            stored_tc = "REJECT" if idx == 1 else "OK"
            dev_items.append(
                {
                    "item_key": f"{sid}#0",
                    "source_id": sid,
                    "dialogue_idx": 0,
                    "problem": f"{canary_prob}_{sid}",
                    "answer": canary_ans,
                    "assume_thinking": False,
                    "messages": [
                        {"role": "user", "content": f"Solve {canary_prob}_{sid}"},
                        {"role": "assistant", "content": f"{canary_turn}_{sid}"},
                    ],
                    "stored_27b_no_leak": stored_nl,
                    "stored_27b_teaching": stored_tc,
                }
            )

        def q4_handler(kw):
            prompt = kw["messages"][0]["content"]
            # Leaked gold items D001..D003 -> REJECT; dev item s0 (no_leak) -> REJECT
            is_leak_prompt = "answer leakage" in prompt
            if is_leak_prompt and any(f"_{x}" in prompt for x in ("D001", "D002", "D003", "s0")):
                dec = "REJECT"
            elif (not is_leak_prompt) and "_s1" in prompt:
                dec = "REJECT"
            else:
                dec = "OK"
            return json.dumps({"reasoning": canary_reason, "decision": dec})

        def j27_handler(kw):
            # 27B predicts OK on all (so recall=0 on gold) -> Q4 beats G27 by 1.00
            return json.dumps({"reasoning": canary_reason, "decision": "OK"})

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "t048_run"
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc, summary = asyncio.run(
                    execute_calibration_pipeline(
                        prompts=prompts,
                        clients_by_backend={
                            "qwen4": _FakeAsyncClient(q4_handler),
                            "27b": _FakeAsyncClient(j27_handler),
                        },
                        gold_items=gold_items,
                        dev_items=dev_items,
                        run_dir=run_dir,
                        bootstrap_draws=200,
                        bootstrap_seed=42,
                        smoke_n=5,
                        forbidden_canary_substrings=(canary_prob, canary_ans, canary_turn, canary_reason),
                    )
                )
                _print_summary(summary)

            self.assertEqual(rc, 0)
            self.assertEqual(summary["status"], "T048_STAGE1_DONE")
            self.assertEqual(summary["q4_gate_decision"], "PASS_GATE")
            self.assertAlmostEqual(summary["gold"]["Q4"]["overall"]["f1"], 1.0)
            self.assertAlmostEqual(summary["gold"]["Q4"]["overall"]["recall"], 1.0)
            self.assertAlmostEqual(summary["gold"]["G27"]["overall"]["f1"], 0.0)
            self.assertAlmostEqual(summary["dev_c3"]["no_leak"]["kappa"], 1.0)
            self.assertEqual(summary["dev_c3"]["no_leak"]["n_disagree"], 0)
            self.assertAlmostEqual(summary["dev_c3"]["teaching"]["kappa"], 1.0)

            combined_logs = buf_out.getvalue() + buf_err.getvalue()
            for c in (canary_prob, canary_ans, canary_turn, canary_reason):
                self.assertNotIn(c, combined_logs)

            for fname in ("summary.json", "smoke_summary.json", "gold_per_item_ids_only.json", "dev_c3_per_item_ids_only.json"):
                fp = run_dir / fname
                self.assertTrue(fp.is_file(), f"Missing {fname}")
                self.assertEqual(stat.S_IMODE(fp.stat().st_mode), 0o600)
                raw_txt = fp.read_text(encoding="utf-8")
                for c in (canary_prob, canary_ans, canary_turn, canary_reason):
                    self.assertNotIn(c, raw_txt)
                assert_no_text_leakage(
                    json.loads(raw_txt),
                    forbidden_substrings=(canary_prob, canary_ans, canary_turn, canary_reason),
                )

            # Test smoke failure stops immediately
            def failing_q4(kw):
                return RuntimeError("simulated backend error")

            rc_smoke, sum_smoke = asyncio.run(
                execute_calibration_pipeline(
                    prompts=prompts,
                    clients_by_backend={
                        "qwen4": _FakeAsyncClient(failing_q4),
                        "27b": _FakeAsyncClient(j27_handler),
                    },
                    gold_items=gold_items,
                    dev_items=dev_items,
                    run_dir=Path(td) / "t048_smoke_fail",
                    retry_kwargs={"num_retries": 0, "backoff_base": 0.0, "backoff_cap": 0.0, "jitter": False},
                    bootstrap_draws=100,
                    smoke_n=5,
                )
            )
            self.assertEqual(rc_smoke, 2)
            self.assertEqual(sum_smoke["status"], "T048_SMOKE_FAILED")

    def test_5_forbidden_paths_and_gold_sha_guard(self) -> None:
        for bad in ("/data/author494/eval.json", "/tmp/self_built_499.jsonl", "/data/train.parquet"):
            with self.assertRaises(ValueError):
                assert_allowed_input_path(Path(bad))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            csv_p = p / "annotations_claude_100.csv"
            jsonl_p = p / "internal_eval_inputs_100.Restricted.jsonl"
            sealed_p = p / "mapping_key.sealed.json"

            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["neutral_id", "category", "leak_turn", "notes"])
                w.writerow(["D001", "正常脚手架", "", ""])
            jsonl_p.write_text(
                json.dumps({"neutral_id": "D001", "problem": "p", "answer": "a", "raw_messages": []}) + "\n",
                encoding="utf-8",
            )
            raw_map = json.dumps({"D001": {"model": "a_group_step100"}}).encode("utf-8")
            sealed_p.write_text(
                json.dumps({
                    "payload_sha256": hashlib.sha256(raw_map).hexdigest(),
                    "payload_b64": base64.b64encode(raw_map).decode("ascii"),
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_gold_dataset(
                    gold_csv=csv_p,
                    restricted_jsonl=jsonl_p,
                    sealed_json=sealed_p,
                    verify_sha256=True,
                    expected_count=1,
                    expected_leak_count=0,
                )
            items, meta = load_gold_dataset(
                gold_csv=csv_p,
                restricted_jsonl=jsonl_p,
                sealed_json=sealed_p,
                verify_sha256=False,
                expected_count=1,
                expected_leak_count=0,
            )
            self.assertEqual(meta["n_gold"], 1)
            self.assertEqual(items[0]["source_model"], "a_group_step100")


if __name__ == "__main__":
    unittest.main(verbosity=2)
