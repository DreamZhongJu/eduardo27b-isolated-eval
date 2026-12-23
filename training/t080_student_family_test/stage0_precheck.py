"""T-080 Stage 0 pure-CPU precheck: freezes config manifest, verifies hashes, zero GPU/model/test-data access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types


def _ensure_cpu_host_optional_stubs() -> None:
    """Stub unrelated openai/eduardo imports on bare CPU hosts (e.g., cu04) so real simple_reward.py runs verbatim."""
    try:
        import training.routeA_reward.simple_reward  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    if "openai" not in sys.modules:
        oa = types.ModuleType("openai")
        for attr in ("AsyncClient", "AsyncOpenAI", "APITimeoutError", "APIConnectionError", "RateLimitError", "InternalServerError", "APIStatusError"):
            setattr(oa, attr, type(attr, (Exception,), {}))
        sys.modules["openai"] = oa
    if "eduardo" not in sys.modules:
        class _DummyMod(types.ModuleType):
            def __getattr__(self, name: str):
                return None
        ed = _DummyMod("eduardo")
        ed_m = _DummyMod("eduardo.metrics")
        ed_u = _DummyMod("eduardo.utils")
        ed_u.grade_math_answer = lambda *a, **kw: {"acc": False, "incorrect_format": 1}
        ed_u.strip_teacher_controls = lambda s, **kw: s
        ed.metrics = ed_m
        ed.utils = ed_u
        for name, mod in (
            ("eduardo", ed),
            ("eduardo.metrics", ed_m),
            ("eduardo.metrics.correctness", _DummyMod("eduardo.metrics.correctness")),
            ("eduardo.metrics.judge_quality", _DummyMod("eduardo.metrics.judge_quality")),
            ("eduardo.metrics.judge_leakage", _DummyMod("eduardo.metrics.judge_leakage")),
            ("eduardo.utils", ed_u),
            ("eduardo.reward_function", _DummyMod("eduardo.reward_function")),
        ):
            sys.modules[name] = mod


_ensure_cpu_host_optional_stubs()

from training.t075_student_family.templates import get_template_config_hashes
from training.t080_student_family_test.specs import (
    export_t080_locked_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="T-080 Stage 0 pure-CPU manifest & budget exporter")
    parser.add_argument(
        "--out-json",
        default="",
        help="Optional output path for the frozen Stage 0 manifest JSON",
    )
    args = parser.parse_args()

    template_hashes = get_template_config_hashes()
    manifest = export_t080_locked_manifest(template_hashes)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    counts = manifest["counts"]
    res = manifest["resources"]
    print(f"status: OK")
    print(f"rc: 0")
    print(f"calls: 0")
    print(f"failures: 0")
    print(f"config_sha256: {manifest['config_sha256']}")
    print(f"grading_version_hash: {manifest['grading_version_hash']}")
    print(f"mistral_template_hash: {template_hashes['mistral_7b_v03']}")
    print(f"qwen25_template_hash: {template_hashes['qwen25_7b']}")
    print(f"full_classrooms_total: {counts['classrooms_both_students']}")
    print(f"full_posttest_attempts_total: {counts['posttest_attempts_both_students']}")
    print(f"full_pretest_attempts_total: {counts['pretest_attempts_both_students']}")
    print(f"estimated_wall_hours_8gpu: {res['stage2_full_test']['estimated_wall_hours_8gpu']}")
    print(f"estimated_data_artifacts_gib: {res['disk_budget']['estimated_t080_data_artifacts_mib']['total_gib']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
