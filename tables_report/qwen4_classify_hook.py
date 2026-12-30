"""Local Qwen4 (thinking OFF) in-machine classification prompts and ID-only record writers
for J-002 Section 6 Table 7 (error category & addressed?) and Table 8 (worst-20 attribution).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from t093_error_explanation.isolation import assert_not_test_set_path

ERROR_CATEGORIES: tuple[str, ...] = ("算错", "漏条件", "概念错", "方法错", "其他")
ERROR_CODE_MAP: dict[str, str] = {
    "CALC_ERROR": "算错",
    "MISSED_CONDITION": "漏条件",
    "CONCEPT_ERROR": "概念错",
    "METHOD_ERROR": "方法错",
    "OTHER": "其他",
}
BACKFIRE_REASONS: tuple[str, ...] = ("没讲到错点", "讲解本身有错", "讲太多", "学生没理会", "其他")
BACKFIRE_CODE_MAP: dict[str, str] = {
    "MISSED_ERROR": "没讲到错点",
    "WRONG_EXPLANATION": "讲解本身有错",
    "TOO_VERBOSE": "讲太多",
    "STUDENT_IGNORED": "学生没理会",
    "OTHER": "其他",
}


def build_table7_prompt(*, example_problem: str, ref_solution: str, wrong_attempts: Sequence[str], explanation: str) -> list[dict[str, str]]:
    joined_att = "\n---\n".join(str(a).strip() for a in wrong_attempts if str(a).strip())
    body = (
        "You classify a student's mistake on a math EXAMPLE and check whether the teacher's short "
        "explanation addressed that mistake.\n"
        "Respond with ONE JSON object ONLY on a single line:\n"
        '{"error_category": "CALC_ERROR|MISSED_CONDITION|CONCEPT_ERROR|METHOD_ERROR|OTHER", "addressed_error": true|false}\n\n'
        f"[EXAMPLE]\n{str(example_problem).strip()}\n\n"
        f"[COMPLETE SOLUTION]\n{str(ref_solution).strip()}\n\n"
        f"[STUDENT WRONG ATTEMPTS]\n{joined_att}\n\n"
        f"[TEACHER EXPLANATION]\n{str(explanation).strip()}"
    )
    return [{"role": "user", "content": body}]


def build_table8_prompt(*, example_problem: str, ref_solution: str, wrong_attempts: Sequence[str], explanation: str) -> list[dict[str, str]]:
    joined_att = "\n---\n".join(str(a).strip() for a in wrong_attempts if str(a).strip())
    body = (
        "The student did WORSE after reading this teacher explanation than after reading only the "
        "complete solution. Pick the SINGLE primary reason.\n"
        "Respond with ONE JSON object ONLY on a single line:\n"
        '{"reason": "MISSED_ERROR|WRONG_EXPLANATION|TOO_VERBOSE|STUDENT_IGNORED|OTHER"}\n\n'
        f"[EXAMPLE]\n{str(example_problem).strip()}\n\n"
        f"[COMPLETE SOLUTION]\n{str(ref_solution).strip()}\n\n"
        f"[STUDENT WRONG ATTEMPTS]\n{joined_att}\n\n"
        f"[TEACHER EXPLANATION]\n{str(explanation).strip()}"
    )
    return [{"role": "user", "content": body}]


def normalize_error_category(raw: Any) -> str:
    s = str(raw or "").strip()
    if s in ERROR_CATEGORIES:
        return s
    return ERROR_CODE_MAP.get(s.upper(), "其他")


def normalize_backfire_reason(raw: Any) -> str:
    s = str(raw or "").strip()
    if s in BACKFIRE_REASONS:
        return s
    return BACKFIRE_CODE_MAP.get(s.upper(), "其他")


def write_id_only_jsonl_excl_0600(path: Path, rows: Sequence[Mapping[str, Any]], allowed_keys: frozenset[str]) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            clean = {k: r[k] for k in r if k in allowed_keys}
            f.write(json.dumps(clean, ensure_ascii=False))
            f.write("\n")
