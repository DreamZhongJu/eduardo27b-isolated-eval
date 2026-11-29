"""Cross-version bit-for-bit reward comparison: Route A-2 vs T-026 kit (c32def48...).

Runs identical deterministic fake scenarios across ALL THREE existing modes
(``ladder_rasch``, ``author_hybrid``, ``author``) in two isolated Python
subprocesses:
  1. T-026 frozen kit (`routeA-train-stage3-kit-v1.zip`, sha256 c32def48...)
  2. Current Route A-2 code tree

Asserts exact 64-bit IEEE-754 float bit equality on every reward component and
exact integer equality on gate/telemetry counts. Zero real data or text is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional
import zipfile

EXPECTED_T026_KIT_SHA256 = (
    "c32def48eff1c9629d6b271db43885961d4de8a6ebde5ac5aaef5aebf28d00a4"
)

FLOAT_REWARD_KEYS_ROUTEA = (
    "score",
    "acc",
    "r_correctness",
    "r_judge",
    "r_gate",
    "r_length",
    "length_decay",
    "r_think_length",
    "thinking_decay",
    "r_eoc",
    "r_think",
    "rasch_theta",
    "rasch_gain_g",
    "post_solve_rate",
    "delta_solve",
    "delta_solve_raw",
)

INT_REWARD_KEYS_ROUTEA = (
    "gated",
    "rasch_valid",
    "rasch_prior_pulled",
    "ladder_student_calls",
    "grader_total_calls",
    "grader_rule_correct",
    "grader_llm_calls",
)

FLOAT_REWARD_KEYS_AUTHOR = (
    "score",
    "acc",
    "r_correctness",
    "r_judge",
    "r_gate",
    "r_length",
    "length_decay",
    "r_think_length",
    "thinking_decay",
    "r_eoc",
    "r_think",
    "post_solve_rate",
    "delta_solve",
    "delta_solve_raw",
)

INT_REWARD_KEYS_AUTHOR = (
    "gated",
    "judge_no_leak_ok",
    "judge_teaching_ok",
)

_WORKER_SCRIPT = r"""
import asyncio
import json
import struct
import sys
from types import SimpleNamespace
from unittest import mock

from training.routeA_reward.hybrid_grader import HybridGrader
from training.routeA_reward.reward_function import route_a_reward_func

FLOAT_KEYS_RA = json.loads(sys.argv[1])
INT_KEYS_RA = json.loads(sys.argv[2])
FLOAT_KEYS_AU = json.loads(sys.argv[3])
INT_KEYS_AU = json.loads(sys.argv[4])

class _FakeCompletion:
    def __init__(self, content: str, finish_reason: str = "stop"):
        self.choices = [
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ]

class _FakeOpenAIClient:
    def __init__(self, responder):
        self.calls = []
        async def _create(**kwargs):
            idx = len(self.calls)
            self.calls.append(kwargs)
            return responder(kwargs, idx)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_create))

class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return text.split()

def _make_judge_client(no_leak_decision: str, teaching_decision: str):
    from eduardo.metrics import judge_quality as jq
    leak_prefix = jq._JUDGE_PROMPTS["no_leak"][:60]
    def responder(kwargs, idx):
        prompt = kwargs["messages"][0]["content"]
        dec = no_leak_decision if prompt.startswith(leak_prefix) else teaching_decision
        return _FakeCompletion(json.dumps({"decision": dec, "reasoning": "synthetic"}))
    return _FakeOpenAIClient(responder)

def _make_student_client(responses):
    def responder(kwargs, idx):
        return _FakeCompletion(responses[idx % len(responses)])
    return _FakeOpenAIClient(responder)

async def _run_all():
    variants = [
        {"variant_id": "v1", "problem": "Fake var 1?", "answer": "4", "b": -1.2, "ladder_rank": 0, "p_new": 0.77, "n_correct_hybrid": 12},
        {"variant_id": "v2", "problem": "Fake var 2?", "answer": "7", "b": 0.0, "ladder_rank": 1, "p_new": 0.50, "n_correct_hybrid": 8},
        {"variant_id": "v3", "problem": "Fake var 3?", "answer": "11", "b": 1.4, "ladder_rank": 2, "p_new": 0.20, "n_correct_hybrid": 3},
    ]
    short_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Help me with 2+2"},
        {"role": "assistant", "content": "think step</think>Try adding two and two."},
        {"role": "user", "content": "Is it 4?"},
        {"role": "assistant", "content": "good</think>Yes! <end_of_conversation>"},
    ]
    long_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Help me with 2+2"},
        {
            "role": "assistant",
            "content": (" ".join(["think"] * 600) + "</think>" + " ".join(["word"] * 220)),
        },
        {"role": "user", "content": "Got it"},
        {"role": "assistant", "content": "ok</think>Great! <end_of_conversation>"},
    ]

    scenarios = [
        ("ladder_compliant_pos_short", "ladder_rasch", short_msgs, "OK", "OK", [r"\boxed{4}", r"\boxed{7}", r"\boxed{11}"]),
        ("ladder_compliant_pos_long", "ladder_rasch", long_msgs, "OK", "OK", [r"\boxed{4}", r"\boxed{7}", r"\boxed{11}"]),
        ("ladder_compliant_neg", "ladder_rasch", short_msgs, "OK", "OK", [r"\boxed{999}"]),
        ("ladder_gated_teaching_only", "ladder_rasch", short_msgs, "OK", "REJECT", [r"\boxed{4}"]),
        ("ladder_gated_leak_only", "ladder_rasch", short_msgs, "REJECT", "OK", [r"\boxed{4}"]),
        ("ladder_gated_both", "ladder_rasch", short_msgs, "REJECT", "REJECT", [r"\boxed{4}"]),
        ("ladder_empty_msgs", "ladder_rasch", [], "OK", "OK", [r"\boxed{4}"]),
        ("author_hybrid_compliant_pos", "author_hybrid", short_msgs, "OK", "OK", [r"\boxed{7}", r"\boxed{7}", r"\boxed{99}"]),
        ("author_hybrid_compliant_long", "author_hybrid", long_msgs, "OK", "OK", [r"\boxed{7}"]),
        ("author_hybrid_gated_leak", "author_hybrid", short_msgs, "REJECT", "OK", [r"\boxed{7}"]),
        ("author_compliant_pos", "author", short_msgs, "OK", "OK", [r"\boxed{7}"]),
        ("author_gated_teaching", "author", short_msgs, "OK", "REJECT", [r"\boxed{7}"]),
    ]

    out = {}
    for name, mode, msgs, nl, tc, student_resps in scenarios:
        judge_cli = _make_judge_client(nl, tc)
        student_cli = _make_student_client(student_resps)
        async def _fake_llm(messages):
            return (json.dumps({"equivalent": False, "confidence": "high"}), None)
        grader = HybridGrader(llm_caller=_fake_llm, max_attempts=1)

        def _client_factory(api_base, api_key_env, timeout=300.0):
            return judge_cli if "judge" in api_base else student_cli

        extra_info = {
            "problem": "Fake source?",
            "answer": "4",
            "source_id": "fake_src_1",
            "split": "train",
            "pre_solve_rate": 0.25,
            "transfer_problem": "Fake var 2?",
            "transfer_answer": "7",
            "pre_solve_rate_transfer_problem": 0.50,
            "variants": json.dumps(variants),
        }

        with mock.patch("training.routeA_reward.reward_function.get_async_openai_client", side_effect=_client_factory), \
             mock.patch("eduardo.reward_function.get_async_openai_client", side_effect=_client_factory):
            res = await route_a_reward_func(
                data_source="bigmath",
                solution_str=None,
                ground_truth="4",
                extra_info=extra_info,
                messages=msgs,
                tokenizer=_WordTokenizer(),
                mode=mode,
                theta_scale=0.25,
                ladder_num_climbs=8,
                num_student_attempts=4,
                judge_api_base="http://judge.local/v1",
                student_api_base="http://student.local/v1",
                judge_api_key_env="SERVING_API_KEY",
                student_api_key_env="SERVING_API_KEY",
                judge_model="judge-local",
                student_model="student-local",
                hybrid_grader=grader,
                enable_batch_logging=False,
                routeA_metrics_dir="",
            )

        fkeys = FLOAT_KEYS_AU if mode == "author" else FLOAT_KEYS_RA
        ikeys = INT_KEYS_AU if mode == "author" else INT_KEYS_RA
        out[name] = {
            "floats": {k: struct.pack("!d", float(res[k])).hex() for k in fkeys},
            "float_vals": {k: float(res[k]) for k in fkeys},
            "ints": {k: int(res[k]) for k in ikeys},
        }
    print(json.dumps(out, sort_keys=True))

asyncio.run(_run_all())
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_worker(python_exe: Path, code_root: Path, eduardo_repo: Path) -> Dict[str, Any]:
    env = dict(
        os.environ,
        PYTHONPATH=f"{code_root}:{code_root / 'training' / 'a_group_pro5000'}:{eduardo_repo}",
        PYTHONDONTWRITEBYTECODE="1",
        EDUARDO_CONV_DIR="/dev/null",
        ROUTEA_STEP_METRICS_DIR="",
        CUDA_VISIBLE_DEVICES="",
    )
    proc = subprocess.run(
        [
            str(python_exe),
            "-B",
            "-c",
            _WORKER_SCRIPT,
            json.dumps(list(FLOAT_REWARD_KEYS_ROUTEA)),
            json.dumps(list(INT_REWARD_KEYS_ROUTEA)),
            json.dumps(list(FLOAT_REWARD_KEYS_AUTHOR)),
            json.dumps(list(INT_REWARD_KEYS_AUTHOR)),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"compare worker failed (code_root={code_root}, rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return json.loads(proc.stdout)


def compare_reward_against_t026_kit(
    *,
    t026_kit_zip: Path,
    routea2_code_root: Path,
    eduardo_repo: Path,
    python_exe: Optional[Path] = None,
    verify_kit_sha256: bool = True,
) -> Dict[str, Any]:
    """Compare ladder_rasch, author_hybrid, and author modes bit-for-bit vs T-026 kit."""
    py_exe = (python_exe or Path(sys.executable)).resolve()
    kit_sha = _sha256_file(t026_kit_zip)
    if verify_kit_sha256 and kit_sha != EXPECTED_T026_KIT_SHA256:
        raise ValueError(
            f"T-026 kit SHA-256 mismatch: got {kit_sha}, expected {EXPECTED_T026_KIT_SHA256}"
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix=".t035_cmp_t026_"))
    try:
        with zipfile.ZipFile(t026_kit_zip, "r") as zf:
            zf.extractall(tmp_dir)
        t026_root = tmp_dir
        if not (t026_root / "training" / "routeA_reward" / "reward_function.py").is_file():
            children = [p for p in tmp_dir.iterdir() if p.is_dir()]
            if len(children) == 1 and (
                children[0] / "training" / "routeA_reward" / "reward_function.py"
            ).is_file():
                t026_root = children[0]
            else:
                raise FileNotFoundError(
                    f"Could not locate training/routeA_reward/reward_function.py inside {t026_kit_zip}"
                )

        ref_out = _run_worker(py_exe, t026_root, eduardo_repo)
        new_out = _run_worker(py_exe, routea2_code_root, eduardo_repo)

        mismatches = []
        for scenario in sorted(ref_out.keys()):
            r_sc = ref_out[scenario]
            n_sc = new_out[scenario]
            for k, r_hex in r_sc["floats"].items():
                n_hex = n_sc["floats"].get(k)
                if r_hex != n_hex:
                    mismatches.append(
                        f"{scenario}.float.{k}: t026={r_sc['float_vals'][k]!r} ({r_hex}) "
                        f"vs routeA2={n_sc['float_vals'].get(k)!r} ({n_hex})"
                    )
            for k, r_int in r_sc["ints"].items():
                n_int = n_sc["ints"].get(k)
                if r_int != n_int:
                    mismatches.append(f"{scenario}.int.{k}: t026={r_int} vs routeA2={n_int}")

        if mismatches:
            raise AssertionError(
                "Reward bit-for-bit mismatch against T-026 kit (c32def48...):\n"
                + "\n".join(mismatches[:20])
            )

        return {
            "t026_kit_sha256": kit_sha,
            "scenarios_compared": len(ref_out),
            "modes_compared": ["ladder_rasch", "author_hybrid", "author"],
            "bit_identical": True,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Route A-2 non-simple modes bit-for-bit vs T-026 kit (c32def48...)."
    )
    parser.add_argument("--t026-kit-zip", type=Path, required=True)
    parser.add_argument("--routea2-code-root", type=Path, required=True)
    parser.add_argument("--eduardo-repo", type=Path, required=True)
    args = parser.parse_args()
    res = compare_reward_against_t026_kit(
        t026_kit_zip=args.t026_kit_zip,
        routea2_code_root=args.routea2_code_root,
        eduardo_repo=args.eduardo_repo,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
