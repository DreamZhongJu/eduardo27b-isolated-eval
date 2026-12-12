"""T-064 core: inputs, seeds, cross-line picks and guards for the same-batch
comparison of the T-063 explanations against the T-053 dialogue teachers.

Import time is stdlib only.  Kit-v19 / T-063 / T-053 / eduardo imports happen
inside functions, so the cu04 unit tests never need the Pro 5000 environment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent

SFT_ARM = "CS-BSP-27B-SFT"
C3_ARM = "C3_think"
PICK_A_ARM = "EX-pickA"
PICK_S_ARM = "EX-pickS"
EX_1_ARM = "EX-1"
PA0_ARM = "PA-0"
PA3_ARM = "PA-3"

DIALOGUE_ARMS = (SFT_ARM, C3_ARM)
EX_ARMS = tuple(f"EX-{j}" for j in range(1, 9))
ARMS = (PICK_A_ARM, PICK_S_ARM, EX_1_ARM, SFT_ARM, C3_ARM, PA0_ARM, PA3_ARM)
NOTE_ARMS = (PICK_A_ARM, PICK_S_ARM, EX_1_ARM, PA0_ARM, PA3_ARM)

DIALOGUES_PER_PROBLEM = 4
TOTAL_ATTEMPTS = 16
LINES = ("self_built", "author")
DEFAULT_SEED = 42
DEFAULT_DRAWS = 10000
POSITIVE_CONTROL_THRESHOLD = 0.20

SEED_PREFIX = "t064"
SEED_MASK = (1 << 63) - 1

# The dialogue arms must reuse the T-053 stage-3 construction verbatim.  The
# file below is shipped inside the T-053 kit v5 (same bytes as the branch tip);
# both hashes are locked so the T-064 kit cannot drift onto another copy.
T053_BATCH_N_CLIENTS_REL = "training/cs_bsp_t052/batch_n_clients.py"
T053_BATCH_N_CLIENTS_SHA256 = (
    "947a39c670a1ad5fdbea022551e33d8a0472cbd9d073ff7cc02fcb86f47e39ce"
)
T053_KIT_V5_SHA256 = (
    "5b30d5c4e59c415f8d130be4277ca616f60c1e22eaf8ae46d7ba4b7624bf5aa9"
)

INPUT_KEYS = (
    "val_parquet",
    "ref_solutions",
    "author_lookup",
    "t063_rejudge",
    "t063_posttest",
    "t053_sft",
    "t053_c3",
)

# Two pins come from the T-063 stage-0 receipt; the other five were pinned from
# the user's CPU-only count command (12-13).  The entry script refuses to start
# while any pin is None (card stop line "input hash mismatch").
EXPECTED_INPUT_SHA256 = {
    "val_parquet": "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f",
    "ref_solutions": "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279",
    "author_lookup": "4747764f1ed578b712d67093ebbbb6b1a55f8d7497fb05580c334293a95bdbe9",
    "t063_rejudge": "2c1b630ef6fd9daa7b6247eb1ad1ddabb446212cb47ec19159a66bba7e408a11",
    "t063_posttest": "77b16f27485ab887427c0a1b7bd50bcc0f585c8e29e6097ca4dd8b82b8008490",
    "t053_sft": "e0e45baec2fae6c03b9be29286cd560803e4ed44cb2511756e15c3d85170de1e",
    "t053_c3": "50994cb4509cefaab2e651515d7deac59cb34082c72a2445730dda0007b86577",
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

class InputPinMissing(RuntimeError):
    """An input file has no pinned sha256 yet; the run must not start."""


class InputHashMismatch(RuntimeError):
    """An input file does not match its pinned sha256."""


class DialogueLayoutError(RuntimeError):
    """A T-053 transcript file does not hold the expected dialogues."""


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Any) -> list:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing input file: {p.name}")
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                out.append(json.loads(raw))
    return out


# ── post-test seeds ─────────────────────────────────────────────────────────


def posttest_seed(
    *,
    line: str,
    arm: str,
    source_id: str,
    dialogue_idx: int,
    variant_id: str,
    attempt_idx: int,
) -> int:
    """Deterministic per-answer seed.

    The ``t064|`` prefix keeps every seed away from T-063 (``t063|``); the
    dialogue index keeps the four SFT / C3 dialogues on disjoint seeds.
    """
    key = (
        f"{SEED_PREFIX}|{line}|{arm}|{source_id}|d{int(dialogue_idx)}"
        f"|{variant_id}|{int(attempt_idx)}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def assert_seed_sets_disjoint(a: Iterable[int], b: Iterable[int]) -> None:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    overlap = sa & sb
    if overlap:
        raise AssertionError(f"post-test seed sets overlap on {len(overlap)} seeds")


def assert_seeds_disjoint_from_t063(
    *,
    source_ids: Sequence[str],
    variant_id: str = "v1",
    attempt_idx: int = 0,
) -> int:
    """Assert this card's seeds never collide with T-063's on the same tuples."""
    from training.t063_example_homework.t063_core import posttest_seed as t063_seed

    n = 0
    for sid in source_ids:
        for line in LINES:
            for arm in ARMS:
                a = posttest_seed(
                    line=line,
                    arm=arm,
                    source_id=sid,
                    dialogue_idx=0,
                    variant_id=variant_id,
                    attempt_idx=attempt_idx,
                )
                b = t063_seed(
                    line=line,
                    arm=arm,
                    source_id=sid,
                    variant_id=variant_id,
                    attempt_idx=attempt_idx,
                )
                if a == b:
                    raise AssertionError("t064 seed equals a t063 seed")
                n += 1
    return n


# ── T-063 picks (EX-pickA / EX-pickS) ────────────────────────────────────────


def load_t063_line_scores(
    records: Sequence[Mapping[str, Any]],
    *,
    score_fn: Any = None,
) -> dict:
    """Per problem -> arm -> {self, author, p_pre, n_variants}.

    Delegates to the T-063 compare loader so the pick inputs are exactly the
    ones the T-063 contrast used.
    """
    from training.t063_example_homework.t063_sft_compare import load_t063_scores

    return load_t063_scores(records, score_fn=score_fn)


def compute_picks(
    t063_scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    ex_arms: Sequence[str] = EX_ARMS,
) -> dict:
    """Per problem: the arg-max explanation on each line (ties -> lowest index).

    Uses T-063's own ``pick_arm`` so the choice is the same one its compare
    script made: the author-line pick scores on the self-built line (EX-pickA)
    and the self-built pick scores on the author line (EX-pickS).
    """
    from training.t063_example_homework.t063_sft_compare import pick_arm

    out: dict = {}
    for sid, per_arm in t063_scores.items():
        author_scores = {
            a: ((per_arm.get(a) or {}).get("author")) for a in ex_arms
        }
        self_scores = {a: ((per_arm.get(a) or {}).get("self")) for a in ex_arms}
        out[str(sid)] = {
            "author_pick": pick_arm(author_scores, ex_arms),
            "self_pick": pick_arm(self_scores, ex_arms),
        }
    return out


def same_pick_problems(picks: Mapping[str, Mapping[str, Optional[str]]]) -> int:
    return sum(
        1
        for p in picks.values()
        if p.get("author_pick") is not None
        and p.get("author_pick") == p.get("self_pick")
    )


# ── T-053 dialogue transcripts ──────────────────────────────────────────────


def load_t053_dialogues(
    rows: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = DIALOGUE_ARMS,
    dialogues_per_problem: int = DIALOGUES_PER_PROBLEM,
) -> dict:
    """Per arm -> problem -> [{dialogue_idx, messages}], validated.

    Only the requested arms are kept; records of other arms are ignored.  A
    problem must carry exactly ``dialogues_per_problem`` dialogues with unique
    indices and a non-empty message list, otherwise the run stops.
    """
    want = set(str(a) for a in arms)
    acc: dict = {a: {} for a in want}
    for rec in rows:
        arm = str(rec.get("arm_id"))
        if arm not in want:
            continue
        sid = str(rec.get("source_id"))
        d_idx = int(rec.get("dialogue_idx"))
        messages = rec.get("messages")
        if not isinstance(messages, list) or not messages:
            raise DialogueLayoutError(
                f"{arm} {sid} dialogue {d_idx} has no message list"
            )
        per = acc[arm].setdefault(sid, {})
        if d_idx in per:
            raise DialogueLayoutError(f"{arm} {sid} repeats dialogue {d_idx}")
        per[d_idx] = list(messages)
    out: dict = {}
    for arm, per_sid in acc.items():
        out[arm] = {}
        for sid, by_idx in per_sid.items():
            idxs = sorted(by_idx)
            if len(idxs) != int(dialogues_per_problem):
                raise DialogueLayoutError(
                    f"{arm} {sid} has {len(idxs)} dialogues, "
                    f"expected {int(dialogues_per_problem)}"
                )
            if idxs != list(range(int(dialogues_per_problem))):
                raise DialogueLayoutError(f"{arm} {sid} dialogue indices are {idxs}")
            out[arm][sid] = [
                {"dialogue_idx": i, "messages": by_idx[i]} for i in idxs
            ]
    return out


def dialogue_counts(dialogues: Mapping[str, Mapping[str, Sequence[Any]]]) -> dict:
    """Counts only: per arm, problems / records / per-problem distribution."""
    out: dict = {}
    for arm, per_sid in dialogues.items():
        sizes = [len(v) for v in per_sid.values()]
        out[arm] = {
            "problems": len(per_sid),
            "dialogues_total": int(sum(sizes)),
            "min_per_problem": (min(sizes) if sizes else 0),
            "max_per_problem": (max(sizes) if sizes else 0),
            "problems_not_4": sum(1 for s in sizes if s != DIALOGUES_PER_PROBLEM),
        }
    return out


# ── author-line p_pre ───────────────────────────────────────────────────────


def assert_shared_author_p_pre(
    records: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-9,
) -> int:
    """Every arm on a problem must carry the same author-line ``p_pre``.

    That is what lets the two-line subtraction cancel the author-line baseline.
    Returns the number of problems checked.
    """
    by_sid: dict = {}
    for rec in records:
        auth = rec.get("author")
        if auth is None:
            continue
        pp = auth.get("p_pre")
        if pp is None:
            continue
        by_sid.setdefault(str(rec.get("sid")), []).append(float(pp))
    for sid, vals in by_sid.items():
        lo, hi = min(vals), max(vals)
        if hi - lo > float(tol):
            raise AssertionError(
                f"author p_pre differs across arms on {len(vals)} records"
            )
    return len(by_sid)


# ── input hash pins ────────────────────────────────────────────────────────


def verify_input_hashes(
    paths: Mapping[str, Any],
    *,
    expected: Optional[Mapping[str, Optional[str]]] = None,
) -> dict:
    """sha256 of every input; stop when a pin is missing or does not match."""
    pins = dict(EXPECTED_INPUT_SHA256 if expected is None else expected)
    got: dict = {}
    for key in INPUT_KEYS:
        path = Path(paths[key])
        sha = file_sha256(path)
        want = pins.get(key)
        if want is None:
            raise InputPinMissing(f"input {key} has no pinned sha256 yet")
        if sha != want:
            raise InputHashMismatch(f"input {key} sha256 mismatch")
        got[key] = sha
    return got


# ── reading rule ───────────────────────────────────────────────────────────


def read_delta_sft(result: Mapping[str, Any], *, positive_control_passed: bool) -> str:
    """Card reading rule; only the pre-registered main judge decides."""
    if not positive_control_passed:
        return "not_read_positive_control_failed"
    main = result or {}
    if main.get("mean") is None:
        return "not_read_no_valid_problems"
    if main.get("ci_lo") is not None and float(main["ci_lo"]) > 0.0:
        return "go"
    if float(main["mean"]) > 0.0:
        return "conditional"
    return "no_go"


# ── guards ─────────────────────────────────────────────────────────────────


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise RuntimeError(f"forbidden test-set path token {tok!r} in {path}")


def assert_paths_safe(paths: Iterable[Any]) -> None:
    for p in paths:
        assert_not_test_set_path(p)


def assert_no_text_leak(obj: Any) -> None:
    """Reuse the T-063 sentinel so receipts cannot carry prose."""
    from training.t063_example_homework.t063_core import assert_no_text_leak as _guard

    _guard(obj)
