"""Comprehensive regression tests for T-090 Stage 0 Round 1 Rework (Audit Section 1 Items 1-10)."""
from __future__ import annotations

import json
import os
import random
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from t090_closed_book.closed_book_eval import (
    ModelMismatchError,
    ResumeBindingError,
    StopLineExceededError,
    plan_chunk_seeds,
    run_closed_book_exam,
)
from t090_closed_book.config import (
    BASE_MODEL_NAME,
    VerdictConfig,
    adapter_name,
)
from t090_closed_book.data_prep import (
    build_training_examples_for_half,
    dedup_within_problem_t069,
    filter_against_all_candidate_originals,
    prep_overlap_key,
    select_and_split_dataset,
    tokenize_student_example,
    verify_post_split_invariants,
)
from t090_closed_book.deps_check import (
    check_pinned_grading_deps,
    validate_isolated_site_dir,
)
from t090_closed_book.stage1_runner import run_smoke_verify
from t090_closed_book.stats import compute_full_stats
from t090_closed_book.train_student_lora import (
    check_existing_adapter_complete,
    main as train_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_STAGE1_SH = REPO_ROOT / "scripts" / "run_stage1.sh"
INSTALL_L2S_SH = REPO_ROOT / "scripts" / "install_l2s154_isolated.sh"


class _FakeTok:
    def __init__(self) -> None:
        self._w2i = {"<pad>": 0}
        self._i2w = {0: "<pad>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list:
        ids = []
        for tok in str(text).split():
            if tok not in self._w2i:
                idx = len(self._w2i)
                self._w2i[tok] = idx
                self._i2w[idx] = tok
            ids.append(self._w2i[tok])
        return ids or [0]

    def decode(self, ids: list, skip_special_tokens: bool = False) -> str:
        return " ".join(self._i2w.get(int(i), "") for i in ids)

    def apply_chat_template(self, messages: list, tokenize: bool = True, add_generation_prompt: bool = False):
        ids = []
        for m in messages:
            ids.extend(self.encode(f"<|start_header_id|>{m['role']}<|end_header_id|>"))
            ids.extend(self.encode(m["content"]))
            ids.extend(self.encode("<|eot_id|>"))
        if add_generation_prompt:
            ids.extend(self.encode("<|start_header_id|>assistant<|end_header_id|>"))
        return {"input_ids": ids}


def _make_fake_env_for_run_stage1(root: Path, *, fail_first_train: bool = False) -> dict:
    """Create fake nvidia-smi, curl, and python shim to execute the ENTIRE scripts/run_stage1.sh."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    run_dir = root / "run"
    shm_dir = root / "shm"
    env_dir = root / "fake_env_pro5000"
    qwen4_dir = root / "fake_env_qwen4"
    l2s_site = root / "isolated_l2s" / "site"
    for d in (env_dir / "bin", qwen4_dir, l2s_site / "latex2sympy2", root / "student", root / "t053tok", root / "eduardo"):
        d.mkdir(parents=True, exist_ok=True)
    (l2s_site / "latex2sympy2" / "__init__.py").write_text("# fake isolated latex2sympy2\n", encoding="utf-8")

    # Fake nvidia-smi returning 6 free GPUs
    nv = bin_dir / "nvidia-smi"
    nv.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"query-compute-apps"* ]]; then exit 0; fi\n'
        "for i in 0 1 2 3 4 5; do echo \"${i}, 0000:0${i}:00.0, 0\"; done\n",
        encoding="utf-8",
    )
    nv.chmod(0o755)

    # Fake curl returning healthy /v1/models immediately
    cu = bin_dir / "curl"
    cu.write_text("#!/usr/bin/env bash\necho '{\"data\":[]}'\nexit 0\n", encoding="utf-8")
    cu.chmod(0o755)

    # Log file recording every stage called
    log_calls = root / "fake_calls.log"
    fake_py = env_dir / "bin" / "python"
    fail_flag = "1" if fail_first_train else "0"
    fake_py.write_text(
        f"""#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
args = sys.argv[1:]
log = Path({str(log_calls)!r})
with log.open("a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\\n")
if "-c" in args:
    print("28001 28002 28003 28004 28005 28006")
    raise SystemExit(0)
if "-" in args:
    # Step 0 stdin deps check
    print("deps_3pkg_ok: True")
    raise SystemExit(0)
if "t090_closed_book.train_student_lora" in args:
    half = args[args.index("--half") + 1]
    ep = args[args.index("--epochs") + 1]
    if {fail_flag!r} == "1" and ep == "1" and half == "A":
        time.sleep(0.2)
        raise SystemExit(7)
    time.sleep(0.4)
    raise SystemExit(0)
if "vllm.entrypoints.openai.api_server" in args:
    time.sleep(30)
    raise SystemExit(0)
if "t090_closed_book.stage1_runner" in args:
    mode = args[args.index("--mode") + 1]
    print(f"FAKE_RUNNER_OK mode={{mode}}")
    raise SystemExit(0)
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    fake_py.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["PRO5000_BASE"] = str(root / "base")
    env["PRO5000_SHM"] = str(shm_dir)
    env["PRO5000_ENV_DIR"] = str(env_dir)
    env["PRO5000_QWEN4_ENV_DIR"] = str(qwen4_dir)
    env["PRO5000_PY"] = str(fake_py)
    env["T090_RUN_DIR"] = str(run_dir)
    env["T090_STUDENT_DIR"] = str(root / "student")
    env["T090_T053_TOKENIZER_DIR"] = str(root / "t053tok")
    env["T090_EDUARDO_REPO"] = str(root / "eduardo")
    env["T090_L2S154_DIR"] = str(l2s_site)
    return {"env": env, "log": log_calls}


class TestT090Rework1(unittest.TestCase):
    # ── Item 1: run_stage1.sh full fake-binary E2E + first-child failure catches rc!=0 ──
    def test_item1_run_stage1_sh_fake_e2e_and_first_child_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ok_env = _make_fake_env_for_run_stage1(Path(td) / "ok", fail_first_train=False)
            p_ok = subprocess.run(
                ["bash", str(RUN_STAGE1_SH), "--confirm-stage1-approved"],
                env=ok_env["env"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_ok.returncode, 0, f"STDOUT={p_ok.stdout}\nSTDERR={p_ok.stderr}")
            self.assertIn("child_done label=train-ep1-A", p_ok.stdout)
            self.assertIn("rc=0", p_ok.stdout)
            self.assertIn("smoke_verify_passed_and_released", p_ok.stdout)
            self.assertIn("full_train_done", p_ok.stdout)
            calls_txt = ok_env["log"].read_text(encoding="utf-8")
            self.assertIn("--mode prep-only", calls_txt)
            self.assertIn("--mode smoke-verify", calls_txt)
            self.assertIn("--mode eval-only", calls_txt)

            # Failure injection: FIRST of 2 parallel training PIDs fails with rc=7, 2nd succeeds (rc=0)
            fail_env = _make_fake_env_for_run_stage1(Path(td) / "fail", fail_first_train=True)
            p_fail = subprocess.run(
                ["bash", str(RUN_STAGE1_SH), "--confirm-stage1-approved"],
                env=fail_env["env"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(p_fail.returncode, 0)
            self.assertIn("child_done label=train-ep1-A", p_fail.stdout)
            self.assertIn("rc=7", p_fail.stdout)
            self.assertIn("child_done label=train-ep1-B", p_fail.stdout)
            self.assertNotIn("full_train_done", p_fail.stdout)

    # ── Item 2: 16 distinct seeds per slot (and across slots) ──
    def test_item2_distinct_16_seeds_per_slot_and_across_slots(self) -> None:
        all_seeds = []
        for slot_idx in range(5):
            chunks = plan_chunk_seeds(base_seed=42, slot_idx=slot_idx, k_attempts=16, chunk_n=8)
            self.assertEqual(len(chunks), 2)
            expanded = [req_seed + i for req_n, req_seed in chunks for i in range(req_n)]
            self.assertEqual(len(expanded), 16)
            self.assertEqual(len(set(expanded)), 16)
            all_seeds.extend(expanded)
        self.assertEqual(len(all_seeds), 80)
        self.assertEqual(len(set(all_seeds)), 80)

    # ── Item 3 & Item 4: Decision A full-candidate anti-collision, intersection, frozen rng.sample, 504 turn filter ──
    def test_item3_item4_decision_a_intersection_frozen_sample_and_turn_filter(self) -> None:
        # Verify Python rng.sample frozen prefix matches audit_data.py@3e7c5236
        big_pool = [f"prob_{i:03d}" for i in range(505)]
        self.assertEqual(
            random.Random(42).sample(big_pool, len(big_pool))[:200],
            random.Random(42).sample(big_pool, 200),
        )

        # Verify intersection counting: homework hitting BOTH own orig AND another candidate orig counted ONCE in union!
        cand_keys = {
            "pA": prep_overlap_key("ALPHA EXACT MATCH PROBLEM TEXT 12345"),
            "pB": prep_overlap_key("ALPHA EXACT MATCH PROBLEM TEXT 12345"),
            "pC": prep_overlap_key("UNSELECTED CANDIDATE PROBLEM TEXT 98765"),
        }
        self_hw = [
            {"variant_id": "v_both", "origin": "self_generated", "problem": "ALPHA EXACT MATCH PROBLEM TEXT 12345", "answer": "1", "key": prep_overlap_key("ALPHA EXACT MATCH PROBLEM TEXT 12345"), "p_pre": 0.3, "n_scored": 16, "n_correct_hybrid": 5},
            {"variant_id": "v_other_only", "origin": "self_generated", "problem": "UNSELECTED CANDIDATE PROBLEM TEXT 98765", "answer": "2", "key": prep_overlap_key("UNSELECTED CANDIDATE PROBLEM TEXT 98765"), "p_pre": 0.3, "n_scored": 16, "n_correct_hybrid": 5},
            {"variant_id": "v_clean", "origin": "self_generated", "problem": "TOTALLY CLEAN DISTINCT HOMEWORK 555", "answer": "3", "key": prep_overlap_key("TOTALLY CLEAN DISTINCT HOMEWORK 555"), "p_pre": 0.3, "n_scored": 16, "n_correct_hybrid": 5},
        ]
        kept_s, kept_a, st = filter_against_all_candidate_originals(
            sid="pA", self_hw=self_hw, author_hw=[], candidate_orig_keys=cand_keys
        )
        self.assertEqual([v["variant_id"] for v in kept_s], ["v_clean"])
        self.assertEqual(st["hit_own_self_total"], 1)
        self.assertEqual(st["hit_other_self_total"], 2)
        self.assertEqual(st["hit_both_self_total"], 1)
        # Union = own(1) + other(2) - both(1) = 2 (NOT 3!)
        self.assertEqual(st["dropped_union_self_total"], 2)
        self.assertEqual(st["dropped_union_all_total"], 2)

        # Full select_and_split_dataset: turn filter actually DROPS failing candidate + wrong expected count stops
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            synth_p = root / "synth.jsonl"
            t023_p = root / "t023.jsonl"
            pre_p = root / "pre.jsonl"
            sl, tl, pl = [], [], []
            for i in range(10):
                sid = f"p{i:02d}"
                orig = f"UNIQUE_ORIG_{i}: Solve equation {i+2}*x + 7 = {3*i+11} now."
                for d in range(2):
                    # p09 d=1 has empty visible text -> must be rejected by T-053 turn filter!
                    t_msg = "think</think>   " if (i == 9 and d == 1) else "think</think>Helpful hint."
                    sl.append(
                        json.dumps(
                            {
                                "source_id": sid,
                                "dialogue_idx": d,
                                "no_leak": "OK",
                                "teaching": "OK",
                                "blanked_turns": 0,
                                "tutor_turns": 3,
                                "ever_solved": True,
                                "worked_boxed_correct": True,
                                "messages": [
                                    {"role": "user", "content": f"This is the problem I am trying to understand: {orig}"},
                                    {"role": "assistant", "content": t_msg},
                                    {"role": "user", "content": "Got it."},
                                ],
                            }
                        )
                    )
                if i == 0:
                    # Only hw collides with p08 (could be same-half OR unselected!) -> emptied under Decision A
                    vs = [{"variant_id": "v0", "origin": "paper_transfer", "problem": "UNIQUE_ORIG_8: Solve equation 10*x + 7 = 35 now.", "answer": "1", "n_correct_hybrid": 5, "n_scored": 16}]
                else:
                    vs = [{"variant_id": "v0", "origin": "self_generated", "problem": f"CLEAN_HW_{i}: Compute {i+5}*y = 20.", "answer": "2", "n_correct_hybrid": 4, "n_scored": 16}]
                tl.append(json.dumps({"source_id": sid, "split": "train", "source_problem": orig, "source_answer": "1", "variants": vs}))
                pl.append(json.dumps({"source_id": sid, "n_correct": 4, "n_scored": 16}))
            synth_p.write_text("\n".join(sl) + "\n", encoding="utf-8")
            t023_p.write_text("\n".join(tl) + "\n", encoding="utf-8")
            pre_p.write_text("\n".join(pl) + "\n", encoding="utf-8")

            # Mismatch expected_candidate_problems (9 != 10) MUST hard-stop!
            with self.assertRaises(ValueError):
                select_and_split_dataset(
                    synth_jsonl=synth_p, t023_jsonl=t023_p, source_pretest_jsonl=pre_p, seed=42, sample_n=6, expected_candidate_problems=10
                )

            ds = select_and_split_dataset(
                synth_jsonl=synth_p, t023_jsonl=t023_p, source_pretest_jsonl=pre_p, seed=42, sample_n=6, expected_candidate_problems=9
            )
            self.assertEqual(ds["summary"]["t053_seg_ge2_problems"], 10)
            self.assertEqual(ds["summary"]["t053_turn_clean_candidate_problems"], 9)
            self.assertEqual(ds["summary"]["problems_emptied_by_collision_drop"], 1)
            self.assertTrue(ds["summary"]["post_split_check"]["ok"])
            chosen_ids = {p["source_id"] for p in ds["half_A"] + ds["half_B"]}
            self.assertNotIn("p09", chosen_ids)
            self.assertNotIn("p00", chosen_ids)

            # Post-split anomaly: original-vs-original collision across halves MUST raise!
            bad_a = [dict(ds["half_A"][0], orig_problem=ds["half_B"][0]["orig_problem"])] + ds["half_A"][1:]
            with self.assertRaises(AssertionError):
                verify_post_split_invariants(half_a=bad_a, half_b=ds["half_B"], sample_n=6, dialogues_per_problem=2)

    # ── Item 5: >4096 hard stop (no silent truncation) & 0 student turns hard stop (no silent skip) ──
    def test_item5_no_silent_truncation_and_no_silent_skip(self) -> None:
        tok = _FakeTok()
        long_probs = [
            {
                "source_id": "p_long",
                "half": "A",
                "orig_problem": "Solve x=1.",
                "dialogues": [
                    {
                        "dialogue_idx": 0,
                        "messages": [
                            {"role": "user", "content": "This is the problem I am trying to understand: Solve x=1."},
                            {"role": "assistant", "content": "t</think>" + " ".join(["word"] * 60)},
                            {"role": "user", "content": "ok"},
                        ],
                    }
                ],
            }
        ]
        with self.assertRaises(ValueError):
            build_training_examples_for_half(long_probs, tokenizer=tok, max_seq_len=32)

        zero_stu_probs = [
            {
                "source_id": "p_zero",
                "half": "A",
                "orig_problem": "Solve x=1.",
                "dialogues": [
                    {
                        "dialogue_idx": 0,
                        "messages": [
                            {"role": "user", "content": "This is the problem I am trying to understand: Solve x=1."},
                            {"role": "assistant", "content": "t</think>Only teacher spoke."},
                        ],
                    }
                ],
            }
        ]
        with self.assertRaises(ValueError):
            build_training_examples_for_half(zero_stu_probs, tokenizer=tok, max_seq_len=512)

    # ── Item 6: smoke-verify formal max_tokens=800, 100% non-empty, exact half IDs, vLLM NLL check ──
    def test_item6_smoke_verify_strict_gates(self) -> None:
        tok = _FakeTok()
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            (rd / "prepared").mkdir(parents=True)
            items = [
                {"item_type": "homework", "line": "self_built", "source_id": f"p{i}", "variant_id": "v0", "half": "A" if i == 0 else "B", "problem": f"Solve {i}+x=3.", "answer": "2"}
                for i in range(2)
            ]
            (rd / "prepared" / "exam_items.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
            for h in ("A", "B"):
                ex = [
                    {
                        "source_id": f"s_{h}",
                        "dialogue_idx": 0,
                        "half": h,
                        "turns": [
                            {"role": "system", "content": "sys", "compute_loss": False, "source_role": "system"},
                            {"role": "user", "content": "hint", "compute_loss": False, "source_role": "teacher"},
                            {"role": "assistant", "content": "reply one two", "compute_loss": True, "source_role": "student_reply"},
                        ],
                    }
                ]
                (rd / "prepared" / f"train_examples_half_{h}.jsonl").write_text(json.dumps(ex[0]) + "\n", encoding="utf-8")
                ad_dir = rd / "adapters" / f"student-ep1-{h}"
                ad_dir.mkdir(parents=True)
                (ad_dir / "adapter_model.safetensors").write_bytes(b"1234")
                (ad_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                (ad_dir / "adapter_manifest.json").write_text(
                    json.dumps(
                        {
                            "adapter_name": f"student-ep1-{h}",
                            "half": h,
                            "epochs": 1,
                            "lr": 1e-4,
                            "lora_r": 16,
                            "lora_alpha": 32,
                            "lora_dropout": 0.0,
                            "batch_size": 8,
                            "max_seq_len": 4096,
                            "save_dtype": "bfloat16",
                            "seed": 42,
                            "train_n_dialogues": 1,
                            "source_ids": [f"s_{h}"],
                            "adapter_bytes": 4,
                            "loss_decreased": True,
                        }
                    ),
                    encoding="utf-8",
                )

            seen_max_tokens = []
            def _ok_call(base, model, msgs, s):
                seen_max_tokens.append(800)
                return "Step by step answer.", model, "stop"
            def _ok_nll(base, model, ids):
                lp = -1.5 if model == BASE_MODEL_NAME else -0.6
                return [None] + [lp] * (len(ids) - 1), model

            _ok_grader = lambda sol, gold: {"acc": 0.0, "incorrect_format": 0 if "\\boxed" in sol else 1}
            res = run_smoke_verify(
                run_dir=rd,
                api_bases=["http://g0/v1", "http://g1/v1"],
                min_tier=1,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                lr=1e-4,
                batch_size=8,
                max_seq_len=4096,
                save_dtype="bfloat16",
                seed=42,
                max_tokens=800,
                tokenizer=tok,
                fetch_models_fn=lambda _: ["student-base", "student-ep1-A", "student-ep1-B"],
                smoke_call_fn=_ok_call,
                nll_call_fn=_ok_nll,
                grader_fn=_ok_grader,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["max_tokens_used"], 800)
            self.assertFalse(res["gain_peeked"])

            # Fail 1: 1 out of 2 replies empty MUST fail!
            call_c = {"n": 0}
            def _one_empty(base, model, msgs, s):
                call_c["n"] += 1
                return ("   " if call_c["n"] == 2 else "ok"), model, "stop"
            with self.assertRaises(RuntimeError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32, lora_dropout=0.0,
                    lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16", seed=42, max_tokens=800,
                    tokenizer=tok, fetch_models_fn=lambda _: ["student-base", "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_one_empty, nll_call_fn=_ok_nll, grader_fn=_ok_grader,
                )

            # Fail 2: adapter NLL >= base NLL (adapter inactive!) MUST fail!
            def _bad_nll(base, model, ids):
                return [None] + [-1.5] * (len(ids) - 1), model
            with self.assertRaises(RuntimeError):
                run_smoke_verify(
                    run_dir=rd, api_bases=["http://g0/v1"], min_tier=1, lora_r=16, lora_alpha=32, lora_dropout=0.0,
                    lr=1e-4, batch_size=8, max_seq_len=4096, save_dtype="bfloat16", seed=42, max_tokens=800,
                    tokenizer=tok, fetch_models_fn=lambda _: ["student-base", "student-ep1-A", "student-ep1-B"],
                    smoke_call_fn=_ok_call, nll_call_fn=_bad_nll, grader_fn=_ok_grader,
                )

    # ── Item 7: raw responses 0600, truncated counts as wrong, missing 'acc' hard-stops, 7-model telemetry ──
    def test_item7_raw_0600_truncation_wrong_missing_acc_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            items = [{"item_type": "homework", "line": "self_built", "source_id": "p0", "variant_id": "v0", "half": "A", "problem": "1+1=?", "answer": "2"}]
            # Mix of: correct stop, truncated (even with \boxed{2} -> MUST be scored 0!), empty, missing boxed
            def _gen(**kw):
                return [
                    ("\\boxed{2}", "stop"),
                    ("\\boxed{2}", "length"),  # truncated -> MUST be wrong!
                    ("   ", "stop"),          # empty
                    ("no box here", "stop"),  # missing boxed
                ][: kw["n"]], 0
            res = run_closed_book_exam(
                exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rd / "exam.jsonl",
                generate_chunk_fn=_gen, k_attempts=4, chunk_n=4, resume=False, progress_every=0,
            )
            rec = res["records"][0]
            self.assertEqual(rec["n_correct"], 1)   # truncated \boxed{2} counted as WRONG!
            self.assertEqual(rec["n_truncated"], 1)
            self.assertEqual(rec["n_empty"], 1)
            self.assertEqual(rec["n_missing_boxed"], 2)  # empty + "no box here"
            raw_p = Path(res["summary"]["raw_responses_jsonl"])
            self.assertTrue(raw_p.is_file())
            self.assertEqual(stat.S_IMODE(raw_p.stat().st_mode), 0o600)

            # Missing 'acc' key from grader MUST raise KeyError!
            with self.assertRaises(KeyError):
                run_closed_book_exam(
                    exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rd / "exam2.jsonl",
                    generate_chunk_fn=_gen, grader_fn=lambda s, g: {"score": 1.0}, k_attempts=4, chunk_n=4, resume=False, progress_every=0,
                )

    # ── Item 8: equal-weight raw scores on UNBALANCED halves + exact taught-untaught==gain + 98.33% CI ──
    def test_item8_equal_weight_raw_scores_and_9833_ci(self) -> None:
        # Unbalanced halves: 2 problems in Half A, 6 problems in Half B, very different base levels!
        items = []
        recs = []
        for i in range(8):
            half = "A" if i < 2 else "B"
            items.append({"item_type": "homework", "line": "self_built", "source_id": f"p{i}", "variant_id": "v0", "half": half, "problem": f"Q{i}", "answer": "1", "p_pre": 0.3, "pre_ge90": False})
            items.append({"item_type": "original", "line": "original", "source_id": f"p{i}", "variant_id": "__orig__", "half": half, "problem": f"O{i}", "answer": "1", "p_pre": 0.3, "pre_ge90": False})
            for it_t, it_l, it_v in (("homework", "self_built", "v0"), ("original", "original", "__orig__")):
                if half == "A":
                    base_acc, a_acc, b_acc = 0.80, 0.90, 0.70
                else:
                    base_acc, a_acc, b_acc = 0.20, 0.25, 0.35
                for m, acc in ((BASE_MODEL_NAME, base_acc), (adapter_name(1, "A"), a_acc), (adapter_name(1, "B"), b_acc)):
                    recs.append({"model_name": m, "item_type": it_t, "line": it_l, "source_id": f"p{i}", "variant_id": it_v, "half": half, "n_attempts": 16, "n_scored": 16, "n_failed": 0, "n_empty": 0, "n_missing_boxed": 0, "n_truncated": 0, "n_correct": int(round(acc * 16)), "accuracy": acc})
        out = compute_full_stats(records=recs, expected_items=items, verdict_cfg=VerdictConfig(tiers=(1,)), n_boot=300, seed=42)
        sb = out["tiers"]["1"]["lines"]["self_built"]
        # Equal weight across halves:
        #   base = 0.5*(0.80+0.20) = 0.50 (NOT pooled 0.35!)
        #   taught = 0.5*(0.90+0.35) = 0.625
        #   untaught = 0.5*(0.70+0.25) = 0.475
        #   gain = 0.5*((0.90-0.70)+(0.35-0.25)) = 0.15 == taught - untaught!
        self.assertAlmostEqual(sb["untrained_mean"], 0.50, places=9)
        self.assertAlmostEqual(sb["taught_mean"], 0.625, places=9)
        self.assertAlmostEqual(sb["untaught_mean"], 0.475, places=9)
        self.assertAlmostEqual(sb["gain"], 0.15, places=9)
        self.assertAlmostEqual(sb["taught_mean"] - sb["untaught_mean"], sb["gain"], places=12)
        self.assertIn("ci_9833_low", sb)
        self.assertIn("ci_9833_high", sb)
        self.assertIn(BASE_MODEL_NAME, out["response_telemetry_by_model"])

    # ── Item 9: strict resume binding (train & exam) + cumulative ledger check BEFORE any call ──
    def test_item9_strict_resume_binding_and_ledger_first(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            ex_p = rd / "train_A.jsonl"
            ex_p.write_text(json.dumps({"source_id": "s1", "dialogue_idx": 0, "half": "A", "turns": []}) + "\n", encoding="utf-8")
            ad_dir = rd / "ad_A"
            rc = train_main(["--mode", "synthetic", "--examples-jsonl", str(ex_p), "--out-dir", str(ad_dir), "--half", "A", "--epochs", "1", "--lr", "1e-4", "--lora-r", "16", "--lora-alpha", "32", "--lora-dropout", "0.0", "--batch-size", "8", "--max-seq-len", "4096", "--seed", "42"])
            self.assertEqual(rc, 0)
            # Changed lr -> MUST raise!
            with self.assertRaises(ValueError):
                check_existing_adapter_complete(ad_dir, expected_name="student-ep1-A", expected_half="A", expected_epochs=1, expected_lora_r=16, expected_seed=42, expected_lr=5e-5, expected_source_ids=["s1"])
            # Changed source_id -> MUST raise!
            with self.assertRaises(ValueError):
                check_existing_adapter_complete(ad_dir, expected_name="student-ep1-A", expected_half="A", expected_epochs=1, expected_lora_r=16, expected_seed=42, expected_lr=1e-4, expected_source_ids=["s_WRONG"])

            # Exam binding mismatch -> MUST raise ResumeBindingError!
            items = [{"item_type": "homework", "line": "self_built", "source_id": "p0", "variant_id": "v0", "half": "A", "problem": "1+1=?", "answer": "2"}]
            run_closed_book_exam(
                exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rd / "exam.jsonl",
                generate_chunk_fn=lambda **kw: ([("\\boxed{2}", "stop")] * kw["n"], 0),
                k_attempts=4, chunk_n=4, temperature=0.6, max_tokens=800, base_seed=42, resume=True, progress_every=0,
            )
            with self.assertRaises(ResumeBindingError):
                run_closed_book_exam(
                    exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rd / "exam.jsonl",
                    generate_chunk_fn=lambda **kw: ([("\\boxed{2}", "stop")] * kw["n"], 0),
                    k_attempts=4, chunk_n=4, temperature=0.9, max_tokens=800, base_seed=42, resume=True, progress_every=0,
                )

            # Pre-seeded cumulative ledger exceeding stop line -> MUST abort with ZERO generator calls!
            rd2 = Path(td) / "ledger_abort"
            rd2.mkdir()
            (rd2 / "exam_attempts_ledger.jsonl").write_text(json.dumps({"n_attempts": 100, "n_failed": 5}) + "\n", encoding="utf-8")
            (rd2 / "exam_run_manifest.json").write_text(
                json.dumps({"exam_item_keys": [["homework", "self_built", "p0", "v0", "A"]], "model_names": [BASE_MODEL_NAME], "k_attempts": 4, "chunk_n": 4, "temperature": 0.6, "max_tokens": 800, "base_seed": 42}),
                encoding="utf-8",
            )
            calls_made = {"n": 0}
            def _should_never_run(**kw):
                calls_made["n"] += 1
                return [], 0
            with self.assertRaises(StopLineExceededError):
                run_closed_book_exam(
                    exam_items=items, model_names=[BASE_MODEL_NAME], records_jsonl=rd2 / "exam.jsonl",
                    generate_chunk_fn=_should_never_run, k_attempts=4, chunk_n=4, temperature=0.6, max_tokens=800, base_seed=42, resume=True, progress_every=0,
                )
            self.assertEqual(calls_made["n"], 0)

    # ── Item 10: isolated latex2sympy2==1.5.4 + hard 3-package check (version, import, source) ──
    def test_item10_three_package_hard_check_and_install_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            site = root / "isolated" / "site"
            env_root = root / "pro5000-fast"
            (site / "latex2sympy2").mkdir(parents=True)
            (env_root / "lib").mkdir(parents=True)
            l2s_file = site / "latex2sympy2" / "__init__.py"
            l2s_file.write_text("# isolated\n", encoding="utf-8")
            outside_file = env_root / "lib" / "latex2sympy2.py"
            outside_file.write_text("# polluted\n", encoding="utf-8")

            good_vers = {"math-verify": "0.8.0", "latex2sympy2-extended": "1.10.2", "latex2sympy2": "1.5.4"}
            good_mods = {
                "math_verify": SimpleNamespace(__file__=str(env_root / "lib" / "mv.py")),
                "latex2sympy2_extended": SimpleNamespace(__file__=str(env_root / "lib" / "l2se.py")),
                "latex2sympy2": SimpleNamespace(__file__=str(l2s_file)),
            }
            res = check_pinned_grading_deps(
                expected_l2s_dir=str(site),
                forbidden_env_roots=(str(env_root),),
                version_fn=lambda p: good_vers[p],
                import_fn=lambda m: good_mods[m],
            )
            self.assertTrue(res["ok"])

            # Wrong version -> stop!
            with self.assertRaises(RuntimeError):
                check_pinned_grading_deps(
                    expected_l2s_dir=str(site),
                    version_fn=lambda p: "1.5.3" if p == "latex2sympy2" else good_vers[p],
                    import_fn=lambda m: good_mods[m],
                )
            # Missing latex2sympy2 -> stop!
            with self.assertRaises(RuntimeError):
                def _missing(p):
                    if p == "latex2sympy2":
                        raise ModuleNotFoundError(p)
                    return good_vers[p]
                check_pinned_grading_deps(expected_l2s_dir=str(site), version_fn=_missing, import_fn=lambda m: good_mods[m])
            # Wrong import source (outside isolated site!) -> stop!
            bad_mods = dict(good_mods, latex2sympy2=SimpleNamespace(__file__=str(outside_file)))
            with self.assertRaises(RuntimeError):
                check_pinned_grading_deps(expected_l2s_dir=str(site), version_fn=lambda p: good_vers[p], import_fn=lambda m: bad_mods[m])
            # Isolated site inside env_root -> stop!
            with self.assertRaises(ValueError):
                validate_isolated_site_dir(env_root / "lib", forbidden_env_roots=(str(env_root),))

            # install script is hard-locked without --confirm-install
            p_inst = subprocess.run(["bash", str(INSTALL_L2S_SH)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(p_inst.returncode, 3)


if __name__ == "__main__":
    unittest.main()
