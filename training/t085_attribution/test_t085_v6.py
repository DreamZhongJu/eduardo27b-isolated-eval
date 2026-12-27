"""Kit v6 tests: cleaning rules, pre-GPU gate, criteria tiers, restart accounting (CPU only)."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import unittest
from typing import Any, Mapping, Optional

from training.t085_attribution import posttest_v5_frozen as v5
from training.t085_attribution.config import T085_ARMS_ORDER
from training.t085_attribution.failure_ledger import AbortHoldError, FailureLedger
from training.t085_attribution.log_first_error import first_error_lines
from training.t085_attribution.posttest import (
    RULE_MULTI_CLOSE_FINAL,
    RULE_MULTI_CLOSE_NONFINAL,
    RULE_PROTOCOL_BLOCK_DROPPED,
    RULE_PROTOCOL_BLOCK_V5,
    build_posttest_messages_B,
    build_posttest_messages_N,
    build_posttest_messages_T,
    clean_teacher_turn,
    compute_response_stats,
    count_visible_dialogue_tokens,
    verify_posttest_messages_integrity,
)
from training.t085_attribution.failure_ledger import AbortHoldError, FailureLedger
from training.t085_attribution.pregpu_gate import (
    load_and_verify_registry,
    lock_registry,
    run_pregpu_gate,
)
from training.t085_attribution.stage1_runner import (
    _SyntheticGrader,
    _SyntheticOpenAIClient,
    _SyntheticTokenizer,
    _build_synthetic_dataset,
    _raw_assume_thinking,
    run_stage1_pipeline,
    synthetic_gate_expected,
)
from training.t085_attribution.stats import evaluate_three_criteria


def _v5_text(raw: str) -> str:
    return v5.sanitize_dialogue_for_posttest([{"role": "assistant", "content": raw}])[0]["content"]


class TestCleaningRules(unittest.TestCase):
    def test_protocol_block_with_ordinary_lines_is_dropped_whole(self) -> None:
        raw = "plan</think>Look at step 2.\n<cs_bsp_protocol>\n[Phase] x\nordinary line\n</cs_bsp_protocol>\nWhat next?"
        self.assertIn("ordinary line", _v5_text(raw))  # v5 leaves it, which is why the rule exists
        res = clean_teacher_turn(raw, is_final_unseen=False)
        self.assertEqual(res["rules"], [RULE_PROTOCOL_BLOCK_DROPPED])
        self.assertEqual(res["protocol_block_residual_chars_v5"], len("ordinaryline"))
        self.assertEqual(res["text"].split(), "Look at step 2. What next?".split())

    def test_protocol_block_with_nothing_left_keeps_v5(self) -> None:
        raw = "plan</think>Go on.\n<cs_bsp_protocol>\n[Phase] x\n[Plan] y\n</cs_bsp_protocol>"
        res = clean_teacher_turn(raw, is_final_unseen=False)
        self.assertEqual(res["rules"], [RULE_PROTOCOL_BLOCK_V5])
        self.assertEqual(res["text"], _v5_text(raw))

    def test_double_close_on_final_turn(self) -> None:
        with_text = clean_teacher_turn("a</think>second plan</think>\nWell done.", is_final_unseen=True)
        self.assertEqual((with_text["text"], with_text["rules"]), ("Well done.", [RULE_MULTI_CLOSE_FINAL]))
        without = clean_teacher_turn("a</think>second plan</think>", is_final_unseen=True)
        self.assertEqual((without["text"], without["rules"]), ("", [RULE_MULTI_CLOSE_FINAL]))

    def test_double_close_on_seen_turn_is_v5_text_and_flagged(self) -> None:
        raw = "a</think>visible in class</think> more"
        res = clean_teacher_turn(raw, is_final_unseen=False)
        self.assertEqual(res["rules"], [RULE_MULTI_CLOSE_NONFINAL])
        self.assertEqual(res["text"], _v5_text(raw))

    def test_paired_think_after_first_close_does_not_trigger(self) -> None:
        raw = "plan</think>Good. <think>extra</think> Try x=2."
        for final in (False, True):
            res = clean_teacher_turn(raw, is_final_unseen=final)
            self.assertEqual(res["rules"], [])
            self.assertEqual(res["text"], _v5_text(raw))

    def test_empty_teacher_turn_keeps_position_and_passes_all_checks(self) -> None:
        msgs = [
            {"role": "user", "content": "x = 4"},
            {"role": "assistant", "content": "p</think>Check it."},
            {"role": "user", "content": "It works."},
            {"role": "assistant", "content": "p</think>second plan</think>"},
        ]
        for mode, build in (("T", build_posttest_messages_T), ("B", build_posttest_messages_B)):
            out = build(msgs, "new item", original_problem="old item")
            self.assertEqual(len(out), 6)
            self.assertEqual(out[4], {"role": "user", "content": ""})
            verify_posttest_messages_integrity(
                out, mode=mode, original_problem="old item", transfer_problem="new item", raw_dialogue_messages=msgs
            )
        self.assertEqual(count_visible_dialogue_tokens(msgs)["teacher_turns"], 2)
        self.assertEqual(
            build_posttest_messages_N(msgs, "new item", original_problem="old item"),
            v5.build_posttest_messages_N(msgs, "new item", original_problem="old item"),
        )


class TestPreGpuGate(unittest.TestCase):
    def _n(self) -> Any:
        return _build_synthetic_dataset(num_problems=4, dialogues_per_problem=2, with_rule_turns=True)[2]

    def _data(self) -> tuple[Any, Any]:
        probs, dlgs, _ = _build_synthetic_dataset(num_problems=4, dialogues_per_problem=2, with_rule_turns=True)
        return probs, dlgs

    def _gate(self, probs: Any, dlgs: Any, *, assume: Optional[Mapping[str, Any]] = None, limit: int = 12288, n: Any = None) -> Any:
        base = {a: [None if a == "Echo" else True] * len(dlgs[a]) for a in T085_ARMS_ORDER}
        return asyncio.run(
            run_pregpu_gate(
                prob_by_id=probs,
                dialogues_by_arm=dlgs,
                assume_thinking_by_arm={**base, **(assume or {})},
                n_records_by_arm=n or self._n(),
                tokenizer=_SyntheticTokenizer(),
                expected=synthetic_gate_expected(4, 2),
                require_runtime_deps=False,
                max_model_len=limit,
            )
        )

    def test_registered_turns_pass_and_registry_locks_before_scores(self) -> None:
        probs, dlgs = self._data()
        gate = self._gate(probs, dlgs)
        self.assertEqual(gate["failed_checks"], [])
        self.assertTrue(all(gate["negative_controls"].values()), gate["negative_controls"])
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            with self.assertRaises(RuntimeError):
                load_and_verify_registry(run, dlgs)
            lock_registry(run, gate)
            lock_registry(run, gate)  # same content again is fine
            self.assertEqual(len(load_and_verify_registry(run, dlgs)["registered_turns"]), 3)
            changed = copy.deepcopy(dlgs)
            changed["Eduardo"][("syn_p003", 0)]["messages"].append(
                {"role": "assistant", "content": "a</think>b</think>c"}
            )
            with self.assertRaises(RuntimeError):
                load_and_verify_registry(run, changed)
        with tempfile.TemporaryDirectory() as td:
            scored = Path(td) / "full" / "transcripts"
            scored.mkdir(parents=True)
            (scored / "A7_T.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                lock_registry(Path(td), gate)

    def test_every_kind_of_deviation_stops(self) -> None:
        guide = {"role": "user", "content": "ok"}
        cases = {
            "extra final double close": ("Echo", ("syn_p003", 0), [{"role": "assistant", "content": "a</think>b</think>c"}], "3_multi_close_only_registered"),
            "double close the student saw": ("A7", ("syn_p003", 0), [{"role": "assistant", "content": "a</think>b</think>c"}, guide], "3_multi_close_only_registered"),
            "extra protocol block": ("Echo", ("syn_p003", 0), [{"role": "assistant", "content": "a</think>b <cs_bsp_protocol>z</cs_bsp_protocol>"}, guide], "3_protocol_block_only_registered"),
            "memory block": ("A7", ("syn_p003", 0), [{"role": "assistant", "content": "a</think>b <cs_bsp_memory>z</cs_bsp_memory>"}, guide], "3_no_other_private_block"),
            "missing turn count": ("A7", ("syn_p003", 0), [{"role": "assistant", "content": "a</think>b"}, guide], "1_teacher_turns_complete"),
        }
        for name, (arm, key, extra, check) in cases.items():
            with self.subTest(name):
                probs, dlgs = self._data()
                dlgs[arm][key]["messages"].extend(extra)
                gate = self._gate(probs, dlgs)
                self.assertEqual(gate["rc"], 2)
                self.assertIn(check, gate["failed_checks"])
        probs, dlgs = self._data()
        dlgs["A7"][("syn_p000", 1)]["messages"][2]["content"] = "plan</think>no block any more"
        self.assertIn("3_protocol_block_only_registered", self._gate(probs, dlgs)["failed_checks"])
        probs, dlgs = self._data()
        del dlgs["Echo"][("syn_p003", 1)]
        self.assertIn("1_dialogues_complete", self._gate(probs, dlgs)["failed_checks"])

    def test_same_position_on_another_problem_and_moved_turn_stop(self) -> None:
        probs, dlgs = self._data()  # other text at the registered position
        dlgs["A7"][("syn_p000", 1)]["messages"][2]["content"] = (
            "plan</think>Something else entirely.\n<cs_bsp_protocol>\nline\n</cs_bsp_protocol>"
        )
        self.assertEqual(self._gate(probs, dlgs)["failed_checks"], ["3_rule_turn_lengths_as_registered"])
        probs, dlgs = self._data()  # a seen turn becomes a final one, total unchanged
        dlgs["Echo"][("syn_p003", 0)]["messages"].pop()
        self.assertIn("1_teacher_turns_complete", self._gate(probs, dlgs)["failed_checks"])

    def test_bad_n_records_stop_before_gpu(self) -> None:
        probs, dlgs = self._data()
        for change in ("missing", "duplicate", "failed"):
            n = self._n()
            if change == "missing":
                n["Echo"].pop()
            elif change == "duplicate":
                n["A7"].append(dict(n["A7"][0]))
            else:
                n["Eduardo"][0]["tech_failed"] = True
            with self.subTest(change):
                self.assertEqual(self._gate(probs, dlgs, n=n)["failed_checks"], ["1_n_records_ok"])

    def test_explicit_null_is_not_absent(self) -> None:
        self.assertIsNone(_raw_assume_thinking({}))
        self.assertIs(_raw_assume_thinking({"assume_thinking": True}), True)
        probs, dlgs = self._data()
        echo = [None] * 7 + [_raw_assume_thinking({"assume_thinking": None})]
        self.assertIn("1_assume_thinking", self._gate(probs, dlgs, assume={"Echo": echo})["failed_checks"])

    def test_assume_thinking_and_length(self) -> None:
        probs, dlgs = self._data()
        for assume in ({"A7": [True] * 7 + [None]}, {"Eduardo": [True] * 7 + [False]}, {"Echo": [None] * 7 + [False]}):
            self.assertIn("1_assume_thinking", self._gate(probs, dlgs, assume=assume)["failed_checks"])
        self.assertEqual(self._gate(probs, dlgs, assume={"Echo": [True] * 8})["failed_checks"], [])
        self.assertIn("1_length_within_limit", self._gate(probs, dlgs, limit=810)["failed_checks"])


def _ci(mean: float, lo: float, hi: float) -> dict[str, float]:
    return {"mean": mean, "ci_low": lo, "ci_high": hi}


def _track(**kw: Any) -> dict[str, Any]:
    net = {"A7": _ci(0.10, 0.06, 0.14), "Eduardo": _ci(0.05, 0.01, 0.09), "Echo": _ci(0.0, -0.02, 0.02)}
    con = {
        "a7_minus_echo_net_truncated": _ci(0.10, 0.05, 0.15),
        "a7_minus_eduardo_net_truncated": _ci(0.05, 0.02, 0.08),
        "a7_minus_eduardo_net_untruncated": _ci(0.05, 0.02, 0.08),
        "a7_minus_echo_aux_b_minus_t": _ci(0.05, 0.02, 0.08),
        "a7_minus_eduardo_aux_b_minus_t": _ci(0.05, 0.02, 0.08),
    }
    for k, v in kw.items():
        (net if k in net else con)[k] = v
    return {
        "valid": True, "net_truncated": net, "contrasts": con, "truncation_info": {},
        "aux_b_minus_t": {a: _ci(0.05, 0.02, 0.08) for a in T085_ARMS_ORDER},
    }


_GATE_OK = {"passed": True}


class TestCriteriaTiers(unittest.TestCase):
    """One synthetic case per row of card section 4 “现行读法”."""

    def _run(self, sb: Any = None, au: Any = None, gate: Any = _GATE_OK) -> Any:
        return evaluate_three_criteria(sb or _track(), au or _track(), placeholder_gate=gate)

    def test_row0_placeholder_gate(self) -> None:
        for gate in ({"passed": False}, None):
            c = self._run(gate=gate)
            self.assertEqual(c["overall_verdict"], "NO_CONCLUSION_PLACEHOLDER_GATE_FAILED")
            self.assertFalse(any(c[f"criterion_{i}"]["conclusion_allowed"] for i in (1, 2, 3)))

    def test_criterion1_three_tiers(self) -> None:
        self.assertEqual(self._run()["criterion_1"]["status"], "passed")
        failed = (
            _track(Echo=_ci(0.08, 0.05, 0.11)),  # lower bound exactly +5
            _track(a7_minus_echo_net_truncated=_ci(-0.05, -0.1, 0.0)),  # upper bound exactly 0
        )
        for sb in failed:
            self.assertEqual(self._run(sb)["criterion_1"]["status"], "failed")
        open_cases = (
            (_track(Echo=_ci(0.03, 0.01, 0.05)), None),  # upper bound exactly +5 is not below it
            (_track(a7_minus_echo_net_truncated=_ci(0.02, 0.0, 0.04)), None),
            (None, _track(Echo=_ci(0.05, 0.0, 0.1))),  # author-line Echo point must be below +5
            (None, _track(a7_minus_echo_net_truncated=_ci(-0.01, -0.05, 0.03))),
        )
        for sb, au in open_cases:
            c = self._run(sb, au)
            self.assertEqual(c["criterion_1"]["status"], "inconclusive")
            self.assertEqual(c["criterion_2"]["status"], "no_conclusion_gated")
            self.assertEqual(c["criterion_3"]["status"], "no_conclusion_gated")

    def test_criterion2_three_tiers(self) -> None:
        self.assertEqual(self._run()["criterion_2"]["status"], "passed")
        self.assertEqual(self._run(_track(A7=_ci(-0.05, -0.09, -0.001)))["criterion_2"]["status"], "reversed")
        for sb, au in ((_track(A7=_ci(0.03, 0.0, 0.06)), None), (None, _track(A7=_ci(0.0, -0.04, 0.04)))):
            c = self._run(sb, au)
            self.assertEqual(c["criterion_2"]["status"], "inconclusive")
            self.assertEqual(c["criterion_3"]["status"], "no_conclusion_gated")

    def test_criterion3_reading(self) -> None:
        self.assertEqual(self._run()["criterion_3"]["wording"], "A7 净增值更高")
        cross = _ci(0.01, -0.01, 0.03)
        open_cases = (
            (_track(a7_minus_eduardo_net_truncated=cross, a7_minus_eduardo_net_untruncated=cross), None),
            (_track(a7_minus_eduardo_net_untruncated=cross), None),
            (None, _track(a7_minus_eduardo_net_truncated=_ci(-0.01, -0.04, 0.02))),
        )
        for sb, au in open_cases:
            self.assertEqual(self._run(sb, au)["criterion_3"]["status"], "inconclusive")

    def test_borderline_marks_do_not_change_verdicts(self) -> None:
        far = self._run()["descriptive_extras"]["borderline_flags"]
        self.assertFalse(far["criterion_3_borderline_within_0_75pp"])
        near = _ci(0.03, 0.007, 0.05)
        c = self._run(_track(a7_minus_eduardo_net_truncated=near, a7_minus_eduardo_net_untruncated=near))
        self.assertTrue(c["criterion_3"]["borderline_within_0_75pp"])
        self.assertEqual(c["criterion_3"]["status"], "a7_higher_net")

    def test_four_response_counts(self) -> None:
        rs = compute_response_stats(["(hidden)", " (hidden)\n", "", "x \\boxed{1}", "(hidden) so \\boxed{2}"])
        self.assertEqual(
            (rs["n_responses"], rs["contains_hidden_count"], rs["empty_after_strip_placeholder_count"], rs["no_boxed_count"]),
            (5, 3, 3, 3),
        )


class _Flaky(_SyntheticOpenAIClient):
    """Fails the requests whose running number is in ``bad`` (or all of them for a given mode)."""

    def __init__(self, bad: Any) -> None:
        super().__init__()
        self.n = 0
        self.modes: list[str] = []
        real = self.chat.completions.create

        async def create(**kw: Any) -> Any:
            self.n += 1
            mode = "T" if any(m["role"] == "assistant" and m["content"] == "(hidden)" for m in kw["messages"]) else "B"
            self.modes.append(mode)
            if bad(self.n, mode, kw["messages"]):
                raise RuntimeError("simulated outage")
            return await real(**kw)

        self.chat.completions.create = create  # type: ignore[method-assign]


class TestStage1StopRules(unittest.TestCase):
    N_PROB = 8

    def _run(self, run_dir: Path, client: Any, **kw: Any) -> Any:
        probs, dlgs, n_recs = _build_synthetic_dataset(num_problems=self.N_PROB, dialogues_per_problem=2)
        args = dict(
            run_dir=run_dir, prob_by_id=probs, dialogues_by_arm=dlgs, n_records_by_arm=n_recs,
            student_clients=[client], student_model="syn", grader=_SyntheticGrader(), mode="synthetic",
            student_posttest_k=16, student_posttest_chunk_n=8, concurrency=1, n_boot=50,
        )
        args.update(kw)
        return asyncio.run(run_stage1_pipeline(**args))

    def test_smoke_passes_after_recovered_failure_and_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s = self._run(Path(td), _Flaky(lambda n, mode, m: n <= 7))
            self.assertGreater(s["smoke"]["T"]["failures"], 0)
            self.assertTrue(s["smoke"]["gate"]["passed"])
            again = self._run(Path(td), _SyntheticOpenAIClient())
            self.assertTrue(again["smoke"]["gate"]["passed"])
            self.assertEqual(again["failure_accounting"]["new_calls"], 0)
            self.assertEqual(again["failure_accounting"]["cumulative_failures"], s["failures"])
            self.assertNotIn("smoke_measured_attempts_per_sec", again["smoke"]["eta_after_smoke"])

    def test_b_never_starts_while_t_is_incomplete(self) -> None:
        # One slot always fails in full T; the 1% line is lifted so only the completeness rule can stop.
        def bad(n: int, mode: str, msgs: Any) -> bool:
            return "problem 7:" in msgs[0]["content"]

        with tempfile.TemporaryDirectory() as td:
            client = _Flaky(bad)
            with self.assertRaisesRegex(RuntimeError, "incomplete slots"):
                self._run(Path(td), client, abort_threshold=1.0)
            full_dir = Path(td) / "full" / "transcripts"
            self.assertTrue((full_dir / "A7_T.jsonl").is_file())
            self.assertFalse((full_dir / "A7_B.jsonl").exists())
            done = self._run(Path(td), _SyntheticOpenAIClient(), abort_threshold=1.0)
            self.assertEqual(done["phase_order"], ["T_DONE", "B_DONE"])
            self.assertEqual(done["full_T"]["executed_slots"], 6)

    def test_over_one_percent_needs_written_fault_and_fix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            with self.assertRaises(AbortHoldError):
                self._run(run, _Flaky(lambda n, mode, m: n > 108 and n % 2 == 0))
            hold = json.loads((run / "ABORT_HOLD.json").read_text(encoding="utf-8"))
            for note in (None, "故障：x\n修法：y\n", f"停报编号：{hold['hold_id']}\n故障：x\n修法：\n"):
                if note is not None:
                    (run / "FAULT_FIX_NOTE.md").write_text(note, encoding="utf-8")
                with self.assertRaises(AbortHoldError):
                    self._run(run, _SyntheticOpenAIClient())
            (run / "FAULT_FIX_NOTE.md").write_text(
                f"停报编号：{hold['hold_id']}\n故障：服务断开\n修法：重启服务\n", encoding="utf-8"
            )
            s = self._run(run, _SyntheticOpenAIClient())
            self.assertEqual(s["failure_accounting"]["new_failures"], 0)
            self.assertGreater(s["failure_accounting"]["cumulative_failures"], 0)

    def test_restarts_cannot_reset_the_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for i in range(4):  # each killed run stays under the mid-flight minimum of 3,000 calls
                led = FailureLedger(Path(td))
                if i < 3:
                    led.start_run()
                    led.record(phase="full", mode="T", arm="A7", calls=1200, failures=30)
                    led.check_midflight("full", "T") if i < 2 else None
                else:
                    with self.assertRaises(AbortHoldError):
                        led.start_run()

    def test_unexplained_stop_is_refused_before_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            FailureLedger(run).precheck()  # nothing yet
            led = FailureLedger(run)
            led.start_run()
            led.record(phase="full", mode="T", arm="A7", calls=100, failures=5)
            with self.assertRaises(AbortHoldError):
                led.check_pass_end("full", "T")
            hold_id = json.loads((run / "ABORT_HOLD.json").read_text(encoding="utf-8"))["hold_id"]
            with self.assertRaises(AbortHoldError):
                FailureLedger(run).precheck()
            (run / "FAULT_FIX_NOTE.md").write_text(f"停报编号：{hold_id}\n故障：x\n修法：y\n", encoding="utf-8")
            FailureLedger(run).precheck()
            self.assertTrue((run / "ABORT_HOLD.json").is_file())  # resolved only when the run starts
            FailureLedger(run).start_run()
            self.assertFalse((run / "ABORT_HOLD.json").is_file())
        with tempfile.TemporaryDirectory() as td:  # killed run over the line, no hold written yet
            run = Path(td)
            led = FailureLedger(run)
            led.start_run()
            led.record(phase="full", mode="T", arm="A7", calls=4000, failures=60)
            with self.assertRaises(AbortHoldError):
                FailureLedger(run).precheck()

    def test_first_error_is_earliest_and_hides_requests(self) -> None:
        log = "INFO start\nERROR root cause PTX\nprompt: 'secret item'\n" + "x\n" * 40 + "RuntimeError: outer"
        out = first_error_lines(log)
        self.assertIn("root cause", out[0])
        self.assertFalse(any("secret" in x or "outer" in x for x in out))


if __name__ == "__main__":
    unittest.main()
