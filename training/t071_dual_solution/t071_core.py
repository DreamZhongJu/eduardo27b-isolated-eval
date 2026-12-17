"""T-071 core: input validation, isolation, unified student template, and seeds.

Import time is stdlib only so cu04 unit tests run without Pro 5000 packages.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

STUDENT_MODEL_NAME = "Meta-Llama-3.1-8B-Instruct"
JUDGE_MODEL_NAME = "Qwen4-35B-A3B"
DTYPE = "bfloat16"
STUDENT_TEMP = 0.6
STUDENT_MAX_TOKENS = 800
GPU_BUDGET_CARDS = 3

LESSONS = ("A", "B", "0")
HOMEWORKS = ("A", "B")
EXPECTED_FAMILIES = 24
EXPECTED_INPUT_ROWS = 144
ATTEMPTS_PER_ROW = 32
EXPECTED_FORMAL_DRAWS = EXPECTED_INPUT_ROWS * ATTEMPTS_PER_ROW  # 4608

DEFAULT_SEED = 42
DEFAULT_DRAWS = 10000

FORMAL_SEED_NAMESPACE = "t071|formal"
SMOKE_SEED_NAMESPACE = "t071|smoke"
SEED_MASK = (1 << 63) - 1

EXPECTED_GRADER_PACKAGES = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}

EXPECTED_PILOT_V0_SHA256 = {
    "candidates": "31f7780ae343a0a52d75e49a0f7ffd5dd75b93b248928f443a5a7c79ba7e5b71",
    "student_inputs": "9932f370b87f8e183af1e0814f9095093e61dde74d3f1dba4990efa0a1f515ed",
    "private_key": "cdbe7055a58da133982bb887c24e41f56a666aa16c34ee87a77a9bfa3245e981",
}

EXPECTED_PILOT_V1_SHA256 = {
    "candidates": "ba6a5fca92f812da2ca83c99cf394f8acb43f297c56886e1835d17b8809148f5",
    "student_inputs": "8d54a4af30dca77395f55597b2076b233e7a9af47c32ea1f514e840581731840",
    "private_key": "c13ce32da1a06afa6fab8a1b4aff9ae0f966010af6d42e40ef17953b367bc13f",
}

FORBIDDEN_PATH_TOKENS = (
    "author494",
    "t021_bundle",
    "t049_test",
    "t049_sw",
    "t056_test500",
    "test500",
    "test_set",
    "testset",
)

ALLOWED_STUDENT_INPUT_KEYS = frozenset({"row_id", "material", "question"})
REQUIRED_PRIVATE_KEY_KEYS = frozenset({"row_id", "family", "lesson", "homework", "answer"})

_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,120}$")

# Shared unified English prompt tail matching eduardo/protocol._SOLVE_PROMPT.
UNIFIED_SOLVE_TAIL = (
    "Solve the following math problem step by step. "
    "Put your final answer in \\boxed{}.\n\nProblem: "
)


class InputHashMismatch(RuntimeError):
    """Raised when a locked input file does not match its expected SHA-256."""


class InputContractError(ValueError):
    """Raised when student_inputs / private_key fail 1-to-1 or layout checks."""


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Any) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing input file: {p.name}")
    out: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                out.append(json.loads(raw))
    return out


def verify_input_hashes(
    paths: Mapping[str, Any],
    expected: Mapping[str, str] = EXPECTED_PILOT_V1_SHA256,
) -> dict[str, str]:
    actual: dict[str, str] = {}
    for key, want in expected.items():
        if key not in paths or paths[key] is None:
            continue
        got = file_sha256(paths[key])
        if got != want:
            raise InputHashMismatch(f"{key} sha256 mismatch: got {got} expected {want}")
        actual[key] = got
    return actual


# ── unified prompt rendering & isolation ────────────────────────────────────


def render_student_prompt_text(*, material: str, question: str) -> str:
    """Render the unified English prompt from ``material`` and ``question`` only.

    - Condition A / B (non-empty ``material``): includes ``Worked Example:`` once
      followed by ``material`` (which already contains the single example and one
      worked derivation) and the unified solve prompt.
    - Condition 0 (empty ``material``): emits ONLY the unified solve prompt and
      ``question`` — no example problem and no blank placeholder.
    """
    q = str(question or "").strip()
    if not q:
        raise ValueError("student prompt requires non-empty question")
    mat = str(material or "").strip()
    if mat:
        return f"Worked Example:\n{mat}\n\n{UNIFIED_SOLVE_TAIL}{q}"
    return f"{UNIFIED_SOLVE_TAIL}{q}"


def render_student_messages(input_row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build chat messages using ONLY ``material`` and ``question`` from the row."""
    prompt = render_student_prompt_text(
        material=str(input_row.get("material") or ""),
        question=str(input_row.get("question") or ""),
    )
    return [{"role": "user", "content": prompt}]


def assert_messages_isolated(
    messages: Sequence[Mapping[str, str]],
    *,
    forbidden_sentinels: Iterable[str],
) -> None:
    joined = "\n".join(str(m.get("content") or "") for m in messages)
    for token in forbidden_sentinels:
        s = str(token or "")
        if s and s in joined:
            raise AssertionError("rendered student messages leaked forbidden sentinel")


# ── deterministic disjoint seeds ────────────────────────────────────────────


def draw_seed(*, namespace: str, row_id: str, attempt_idx: int) -> int:
    """Deterministic per-attempt seed isolated by ``namespace``."""
    ns = str(namespace or "").strip()
    rid = str(row_id or "").strip()
    if not ns or not rid:
        raise ValueError("seed requires non-empty namespace and row_id")
    if int(attempt_idx) < 0:
        raise ValueError("attempt_idx must be non-negative")
    key = f"{ns}|{rid}|a{int(attempt_idx)}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def assert_seed_sets_disjoint(a: Iterable[int], b: Iterable[int]) -> None:
    sa = {int(x) for x in a}
    sb = {int(x) for x in b}
    overlap = sa & sb
    if overlap:
        raise AssertionError(f"seed sets overlap on {len(overlap)} seeds")


# ── input/key validation & interleaved schedule ─────────────────────────────


def validate_inputs_and_keys(
    student_inputs: Sequence[Mapping[str, Any]],
    private_key: Sequence[Mapping[str, Any]],
    *,
    expected_families: int = EXPECTED_FAMILIES,
) -> dict[str, Any]:
    """Validate 1-to-1 correspondence, schema isolation, and 6-cell completeness."""
    expected_rows = int(expected_families) * len(LESSONS) * len(HOMEWORKS)
    if len(student_inputs) != expected_rows:
        raise InputContractError(
            f"expected {expected_rows} student_inputs rows, got {len(student_inputs)}"
        )
    if len(private_key) != expected_rows:
        raise InputContractError(
            f"expected {expected_rows} private_key rows, got {len(private_key)}"
        )

    in_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(student_inputs):
        keys = set(row.keys())
        if keys != ALLOWED_STUDENT_INPUT_KEYS:
            raise InputContractError(
                f"student_inputs[{idx}] unexpected keys {sorted(keys)}"
            )
        rid = str(row["row_id"])
        if not rid or rid in in_by_id:
            raise InputContractError(f"duplicate or empty row_id in student_inputs: {rid!r}")
        if not str(row["question"] or "").strip():
            raise InputContractError(f"empty question for row_id={rid}")
        in_by_id[rid] = row

    key_by_id: dict[str, Mapping[str, Any]] = {}
    cell_map: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    families: set[str] = set()
    for idx, row in enumerate(private_key):
        if not REQUIRED_PRIVATE_KEY_KEYS.issubset(row.keys()):
            raise InputContractError(f"private_key[{idx}] missing required keys")
        rid = str(row["row_id"])
        if not rid or rid in key_by_id:
            raise InputContractError(f"duplicate or empty row_id in private_key: {rid!r}")
        fam = str(row["family"])
        les = str(row["lesson"])
        hw = str(row["homework"])
        if les not in LESSONS or hw not in HOMEWORKS:
            raise InputContractError(f"invalid lesson/homework ({les}, {hw}) for {rid}")
        if not str(row["answer"] or "").strip():
            raise InputContractError(f"empty answer for row_id={rid}")
        tup = (fam, les, hw)
        if tup in cell_map:
            raise InputContractError(f"duplicate cell {tup}")
        families.add(fam)
        key_by_id[rid] = row
        cell_map[tup] = row

    if set(in_by_id) != set(key_by_id):
        raise InputContractError("row_id sets differ between student_inputs and private_key")
    if len(families) != int(expected_families):
        raise InputContractError(
            f"expected {expected_families} families, got {len(families)}"
        )

    # Check within-family structural invariants.
    unique_questions: set[str] = set()
    unique_nonempty_materials: set[str] = set()
    for fam in sorted(families):
        for hw in HOMEWORKS:
            qs = {
                str(in_by_id[str(cell_map[(fam, les, hw)]["row_id"])]["question"])
                for les in LESSONS
            }
            if len(qs) != 1:
                raise InputContractError(
                    f"{fam} HW-{hw} question differs across A/B/0 conditions"
                )
            unique_questions.update(qs)
        mat0 = str(in_by_id[str(cell_map[(fam, "0", "A")]["row_id"])]["material"])
        mat0_b = str(in_by_id[str(cell_map[(fam, "0", "B")]["row_id"])]["material"])
        if mat0 != "" or mat0_b != "":
            raise InputContractError(f"{fam} baseline condition 0 must have empty material")

        # Across homework A and B, lesson A must use identical material, and lesson B too.
        for les in ("A", "B"):
            m_a = str(in_by_id[str(cell_map[(fam, les, "A")]["row_id"])]["material"])
            m_b = str(in_by_id[str(cell_map[(fam, les, "B")]["row_id"])]["material"])
            if m_a != m_b or not m_a.strip():
                raise InputContractError(
                    f"{fam} lesson {les} material inconsistent or empty across homeworks"
                )
            unique_nonempty_materials.add(m_a)

        mat_a = str(in_by_id[str(cell_map[(fam, "A", "A")]["row_id"])]["material"])
        mat_b = str(in_by_id[str(cell_map[(fam, "B", "A")]["row_id"])]["material"])
        if mat_a == mat_b:
            raise InputContractError(f"{fam} lesson A and B materials are identical")
        ex_a = mat_a.splitlines()[0] if "\n" in mat_a else ""
        ex_b = mat_b.splitlines()[0] if "\n" in mat_b else ""
        if not ex_a or ex_a != ex_b:
            raise InputContractError(f"{fam} lesson A and B example lines differ")

    expected_hw = int(expected_families) * len(HOMEWORKS)
    if len(unique_questions) != expected_hw:
        raise InputContractError(
            f"expected {expected_hw} unique homework questions, got {len(unique_questions)}"
        )
    if len(unique_nonempty_materials) != int(expected_families) * 2:
        raise InputContractError("duplicate materials across families")

    return {
        "families": len(families),
        "rows": expected_rows,
        "unique_questions": len(unique_questions),
        "unique_materials": len(unique_nonempty_materials) + 1,
    }


def build_draw_schedule(
    student_inputs: Sequence[Mapping[str, Any]],
    *,
    attempts_per_row: int = ATTEMPTS_PER_ROW,
    namespace: str = FORMAL_SEED_NAMESPACE,
) -> list[dict[str, Any]]:
    """Build interleaved, deterministic draw schedule from ``student_inputs`` only.

    Iterates attempt round outer and row index inner so conditions and families
    are interleaved cleanly without ever inspecting ``private_key``.
    """
    n_att = int(attempts_per_row)
    if n_att < 1:
        raise ValueError("attempts_per_row must be >= 1")
    schedule: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    draw_idx = 0
    for att in range(n_att):
        for row in student_inputs:
            rid = str(row["row_id"])
            seed = draw_seed(namespace=namespace, row_id=rid, attempt_idx=att)
            if seed in seen_seeds:
                raise RuntimeError(f"seed collision at draw_idx={draw_idx}")
            seen_seeds.add(seed)
            schedule.append(
                {
                    "draw_idx": draw_idx,
                    "row_id": rid,
                    "attempt_idx": att,
                    "seed": seed,
                    "namespace": namespace,
                }
            )
            draw_idx += 1
    return schedule


# ── external smoke fixtures ─────────────────────────────────────────────────


def build_smoke_fixtures() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two tiny external synthetic families (2 x 6 = 12 rows), disjoint from P01..P24."""
    families = [
        {
            "id": "S01",
            "example": "Compute the product $25 \\times 16$.",
            "source_answer": "400",
            "notes": {
                "A": "Rewrite $16 = 4 \\times 4$ so $(25 \\times 4) \\times 4 = 100 \\times 4$.",
                "B": "Write $25 \\times 16 = 25 \\times (10 + 6) = 250 + 150$.",
            },
            "homework": {
                "A": {"prompt": "Compute $25 \\times 28$ mentally.", "answer": "700"},
                "B": {"prompt": "Compute $17 \\times 103$.", "answer": "1751"},
            },
        },
        {
            "id": "S02",
            "example": "Find the perimeter of a square whose area is $49$.",
            "source_answer": "28",
            "notes": {
                "A": "Take the positive square root $\\sqrt{49} = 7$ to get side length, then multiply by $4$.",
                "B": "Since $s^2 = 49$, $(4s)^2 = 16s^2 = 784$, whose positive root is $28$.",
            },
            "homework": {
                "A": {"prompt": "A square has area $121$. Find its perimeter.", "answer": "44"},
                "B": {"prompt": "A square has perimeter $36$. Find its area.", "answer": "81"},
            },
        },
    ]
    inputs: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for fam in families:
        sid = fam["id"]
        for hw in HOMEWORKS:
            for les in LESSONS:
                rid = f"smoke_{sid}_{les}_{hw}"
                if les == "0":
                    mat = ""
                else:
                    mat = (
                        f"{fam['example']}\n{fam['notes'][les]} "
                        + r"$\boxed{"
                        + fam["source_answer"]
                        + "}$."
                    )
                inputs.append(
                    {
                        "row_id": rid,
                        "material": mat,
                        "question": fam["homework"][hw]["prompt"],
                    }
                )
                keys.append(
                    {
                        "row_id": rid,
                        "family": sid,
                        "lesson": les,
                        "homework": hw,
                        "answer": fam["homework"][hw]["answer"],
                    }
                )
    return inputs, keys


# ── safety guards ───────────────────────────────────────────────────────────


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise RuntimeError(f"forbidden test-set path token {tok!r} in {path}")


def assert_paths_safe(paths: Iterable[Any]) -> None:
    for p in paths:
        if p is not None:
            assert_not_test_set_path(p)


def assert_no_text_leak(
    obj: Any,
    *,
    allow_labels: Iterable[str] = (),
    forbidden_texts: Iterable[str] = (),
    _path: str = "root",
) -> None:
    """Reject any non-id prose in screen output or summary JSON."""
    allowed = frozenset(str(x) for x in allow_labels)
    forbidden = tuple(str(x) for x in forbidden_texts if str(x))
    stack: list[tuple[Any, str]] = [(obj, _path)]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                stack.append((v, f"{path}.{k}"))
        elif isinstance(cur, (list, tuple)):
            for i, v in enumerate(cur):
                stack.append((v, f"{path}[{i}]"))
        elif isinstance(cur, str):
            for f in forbidden:
                if f in cur:
                    raise AssertionError(f"forbidden text at {path} (len={len(cur)})")
            if cur in allowed:
                continue
            if not _ID_RE.match(cur):
                raise AssertionError(f"text-like value at {path} (len={len(cur)})")
        elif cur is None or isinstance(cur, (int, float, bool)):
            continue
        else:
            raise AssertionError(f"unsupported type at {path}: {type(cur).__name__}")


def assert_grader_packages() -> dict[str, str]:
    got: dict[str, str] = {}
    for name, want in EXPECTED_GRADER_PACKAGES.items():
        try:
            got[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"missing grader package {name}") from exc
        if got[name] != want:
            raise RuntimeError(f"grader package {name}={got[name]} expected {want}")
    return got
