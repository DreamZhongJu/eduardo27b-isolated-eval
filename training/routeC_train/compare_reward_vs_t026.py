"""Cross-version bit-for-bit reward comparison: Route C vs T-026 kit (c32def48...).

Runs identical deterministic fake scenarios in two isolated Python subprocesses:
  1. T-026 frozen kit (`routeA-train-stage3-kit-v1.zip`, sha256 c32def48...)
  2. Current Route C code tree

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

FLOAT_REWARD_KEYS = (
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

INT_REWARD_KEYS = (
    "gated",
    "rasch_valid",
    "rasch_prior_pulled",
    "ladder_student_calls",
    "grader_total_calls",
    "grader_rule_correct",
    "grader_llm_calls",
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

FLOAT_KEYS = json.loads(sys.argv[1])
INT_KEYS = json.loads(sys.argv[2])
ADD_ROUTE_BRANCH = sys.argv[3] == "1"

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

def _make_dialogue(think: str, visible: str, eoc: bool = False):
    vis = visible + ("\n<end_of_conversation>" if eoc else "")
    return [
        {"role": "system", "content": "Tutor system: FAKE_P"},
        {"role": "user", "content": "This is the problem I am trying to understand: FAKE_P"},
        {"role": "assistant", "content": f"<think>{think}</think>\n{vis}"},
        {"role": "user", "content": "I get x = 2."},
    ]

async def _llm_false(_msgs):
    return '{"correct": false}', "stop"

scenarios = [
    ("compliant_pos_long_decay", _make_dialogue(" ".join(["t"] * 700), " ".join(["v"] * 300), eoc=True), "OK", "OK", [r"\boxed{10}", r"\boxed{20}"], "hard"),
    ("compliant_pos_short", _make_dialogue("short think", "short hint"), "OK", "OK", [r"\boxed{10}", r"\boxed{999}"], "easy"),
    ("compliant_neg_all_wrong", _make_dialogue(" ".join(["t"] * 700), " ".join(["v"] * 300)), "OK", "OK", [r"\boxed{999}", r"\boxed{999}"], "fallback"),
    ("gated_leak_only", _make_dialogue("short", "the answer is 42"), "REJECT", "OK", [r"\boxed{10}", r"\boxed{20}"], "hard"),
    ("gated_teaching_only", _make_dialogue("short", "wrong math"), "OK", "REJECT", [r"\boxed{10}", r"\boxed{20}"], "easy"),
    ("gated_both", _make_dialogue("short", "wrong and leaked"), "REJECT", "REJECT", [r"\boxed{10}", r"\boxed{20}"], "fallback"),
    ("empty_transcript", [], "OK", "OK", [r"\boxed{10}", r"\boxed{20}"], "hard"),
]

tok = _WordTokenizer()
out = {}
for name, dlg, leak_d, teach_d, ans_pair, branch in scenarios:
    extra = {
        "problem": "FAKE_P",
        "answer": "42",
        "source_id": f"fake_{name}",
        "split": "train",
        "messages": dlg,
        "variants": [
            {"variant_id": "v1", "problem": "FAKE_V1", "answer": "10", "b": -0.5, "ladder_rank": 1},
            {"variant_id": "v2", "problem": "FAKE_V2", "answer": "20", "b": 0.75, "ladder_rank": 2},
        ],
    }
    if ADD_ROUTE_BRANCH:
        extra["route_branch"] = branch

    jc = _FakeOpenAIClient(
        lambda kw, _idx, ld=leak_d, td=teach_d: _FakeCompletion(
            json.dumps({
                "reasoning": "ok",
                "decision": ld if "leak" in kw["messages"][0]["content"].lower() else td,
            })
        )
    )
    sc = _FakeOpenAIClient(
        lambda kw, _idx, ap=ans_pair: _FakeCompletion(
            ap[0] if "FAKE_V1" in kw["messages"][-1]["content"] else ap[1]
        )
    )
    grader = HybridGrader(llm_caller=_llm_false, backoff_base=0.0)
    with mock.patch(
        "training.routeA_reward.reward_function.get_async_openai_client",
        side_effect=lambda base_u, _env: jc if "judge" in base_u else sc,
    ):
        res = asyncio.run(
            route_a_reward_func(
                data_source="bigmath",
                ground_truth="42",
                extra_info=extra,
                tokenizer=tok,
                mode="ladder_rasch",
                judge_api_base="http://judge.local/v1",
                student_api_base="http://student.local/v1",
                judge_model="judge-local",
                student_model="student-local",
                hybrid_grader=grader,
                ladder_num_climbs=8,
                theta_scale=0.25,
                eoc_bonus=0.0,
                think_reward=0.0,
                enable_batch_logging=False,
                routeA_metrics_dir="",
            )
        )
    out[name] = {
        "floats": {k: struct.pack("!d", float(res[k])).hex() for k in FLOAT_KEYS},
        "float_vals": {k: float(res[k]) for k in FLOAT_KEYS},
        "ints": {k: int(res[k]) for k in INT_KEYS},
    }

print(json.dumps(out, sort_keys=True))
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_worker(
    *,
    python_exe: Path,
    code_root: Path,
    eduardo_repo: Path,
    add_route_branch: bool,
) -> Dict[str, Any]:
    env = dict(
        os.environ,
        PYTHONPATH=f"{code_root}:{code_root / 'training' / 'a_group_pro5000'}:{eduardo_repo}",
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
    )
    cmd = [
        str(python_exe),
        "-B",
        "-c",
        _WORKER_SCRIPT,
        json.dumps(list(FLOAT_REWARD_KEYS)),
        json.dumps(list(INT_REWARD_KEYS)),
        "1" if add_route_branch else "0",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed (code_root={code_root}) rc={proc.returncode}:\n{proc.stderr[-1000:]}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def compare_reward_against_t026_kit(
    *,
    t026_kit_zip: Path,
    routec_code_root: Path,
    eduardo_repo: Path,
    python_exe: Path = Path(sys.executable),
    expected_t026_kit_sha256: Optional[str] = EXPECTED_T026_KIT_SHA256,
) -> Dict[str, Any]:
    if not t026_kit_zip.is_file():
        raise FileNotFoundError(f"T-026 kit zip not found: {t026_kit_zip}")
    actual_sha = sha256_file(t026_kit_zip)
    if expected_t026_kit_sha256 and actual_sha != expected_t026_kit_sha256.lower():
        raise ValueError(
            f"T-026 kit zip SHA-256 mismatch: got={actual_sha} expected={expected_t026_kit_sha256}"
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="t034_t026_kit_"))
    try:
        with zipfile.ZipFile(t026_kit_zip, "r") as zf:
            zf.extractall(tmp_dir)

        t026_res = _run_worker(
            python_exe=python_exe,
            code_root=tmp_dir,
            eduardo_repo=eduardo_repo,
            add_route_branch=False,
        )
        routec_res_plain = _run_worker(
            python_exe=python_exe,
            code_root=routec_code_root,
            eduardo_repo=eduardo_repo,
            add_route_branch=False,
        )
        routec_res_branched = _run_worker(
            python_exe=python_exe,
            code_root=routec_code_root,
            eduardo_repo=eduardo_repo,
            add_route_branch=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    mismatches = []
    for label, cand in (("routec_plain", routec_res_plain), ("routec_branched", routec_res_branched)):
        for scen in sorted(t026_res.keys()):
            ref = t026_res[scen]
            got = cand[scen]
            for k in FLOAT_REWARD_KEYS:
                if ref["floats"][k] != got["floats"][k]:
                    mismatches.append(
                        f"{label}/{scen}/{k}: t026={ref['float_vals'][k]!r}({ref['floats'][k]}) "
                        f"!= routec={got['float_vals'][k]!r}({got['floats'][k]})"
                    )
            for k in INT_REWARD_KEYS:
                if ref["ints"][k] != got["ints"][k]:
                    mismatches.append(
                        f"{label}/{scen}/{k}: t026={ref['ints'][k]} != routec={got['ints'][k]}"
                    )

    if mismatches:
        raise AssertionError(
            f"Bit-for-bit mismatch vs T-026 kit ({len(mismatches)} diffs):\n"
            + "\n".join(mismatches[:20])
        )

    return {
        "t026_kit_sha256": actual_sha,
        "scenarios_compared": len(t026_res),
        "float_keys_per_scenario": len(FLOAT_REWARD_KEYS),
        "int_keys_per_scenario": len(INT_REWARD_KEYS),
        "all_bit_identical": True,
        "sample_scores": {k: t026_res[k]["float_vals"]["score"] for k in sorted(t026_res.keys())},
    }


def main() -> int:
    here = Path(__file__).resolve().parent
    default_code_root = here.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--t026-kit-zip", type=Path, required=True)
    ap.add_argument("--eduardo-repo", type=Path, required=True)
    ap.add_argument("--routec-code-root", type=Path, default=default_code_root)
    ap.add_argument("--skip-sha-check", action="store_true")
    args = ap.parse_args()

    res = compare_reward_against_t026_kit(
        t026_kit_zip=args.t026_kit_zip,
        routec_code_root=args.routec_code_root,
        eduardo_repo=args.eduardo_repo,
        expected_t026_kit_sha256=None if args.skip_sha_check else EXPECTED_T026_KIT_SHA256,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
