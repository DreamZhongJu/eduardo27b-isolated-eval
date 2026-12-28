"""T-076 frozen-pretest evidence (Inbox #16, owner decision 2026-12-28), read-only, zero hashing.

One accepted mode, `raw_and_report`: all three checks must match, any mismatch stops the run (rc=2).
  1. raw_keys     items/ originals, the pretest file and the frozen problem list hold the same 278 keys.
  2. raw_answers  16 answers per item (4,448, 0 failed); recounted scores and 12 common fields are equal.
  3. report       the pretest file reproduces the numbers of the T-051 report.
The mode is still an explicit parameter: unset or any other value (including `legacy_report`) stops.

Even a full match does NOT prove which student weights and tokenizer produced the pretest.

Checks mirror `t076_pretest_readonly_1228.sh` (`all`). Results carry numbers and fixed names only:
never problem text, answers, or problem IDs. Unreadable input is INCOMPLETE and also stops.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable, Iterator, Optional

MODE_RAW_AND_REPORT = "raw_and_report"

PRETEST_CKPT_REL = "runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl"
FROZEN_VAL_REL = "data/routeA_t026/val.parquet"

PRETEST_CKPT_BYTES = 122151
FROZEN_VAL_BYTES = 109104
N_PROBLEMS = 100
N_SELFBUILT = 178
N_AUTHOR = 100
N_KEYS = N_SELFBUILT + N_AUTHOR
K_SAMPLES = 16

COMMON_FIELDS: tuple[str, ...] = (
    "source_id", "variant_id", "line", "tier", "k_samples", "n_scored", "n_correct",
    "n_correct_hybrid", "p_pre", "old_p_pre", "b", "w",
)

SAME_SOURCE_GAP = (
    "即使全部对上也证明不了当时用的是哪份学生权重和分词器；T-078 查出的 12 项旁证仍缺。"
)
BLIND_SPOTS: tuple[str, ...] = (
    "items/ 与前测文件由同一进程先后写出，不是独立副本；两边一致地改且汇总不变时查不出",
    "调用数和失败数只核总和，逐题挪动查不出",
    "items/ 文件名与题号的对应未核（需算哈希，按规定不做）",
    "作者线 100 键由题单推出（每题一个 author_transfer）",
)
UNVERIFIED_FIELDS: tuple[str, ...] = (
    "old_n_correct", "student_calls(逐题)", "grader_llm_calls(逐题)", "grader_llm_unknown",
)


class _Bad(Exception):
    """Malformed record (details intentionally dropped so that no content can be printed)."""


_BROKEN = (_Bad, ValueError, KeyError, TypeError, AttributeError, RecursionError)


def is_valid_evidence_mode(mode: Any) -> bool:
    return isinstance(mode, str) and mode == MODE_RAW_AND_REPORT


@contextmanager
def _directory(path: Path) -> Iterator[int]:
    """Walk to a directory without following symlinks; parents only need execute permission."""
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read_at(fd: int, name: str, limit: int) -> bytes:
    f = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(f, "rb") as stream:
        st = os.fstat(f)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise _Bad()
        data = stream.read(limit + 1)
        if len(data) != st.st_size:
            raise _Bad()
        return data


def _read(path: Path, limit: int) -> bytes:
    if ".." in path.parts:
        raise _Bad()
    path = Path(os.path.abspath(path))
    with _directory(path.parent) as fd:
        return _read_at(fd, path.name, limit)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    d = dict(items)
    if len(d) != len(items):
        raise _Bad()
    return d


def _nan(_x: str) -> Any:
    raise _Bad()


def _load(raw: bytes) -> dict[str, Any]:
    x = json.loads(raw.decode("utf8"), object_pairs_hook=_pairs, parse_constant=_nan)
    if not isinstance(x, dict):
        raise _Bad()
    return x


def _key_of(x: dict[str, Any]) -> tuple[str, str]:
    k = (x["source_id"], x["variant_id"])
    if not all(isinstance(a, str) and a and a.strip() == a for a in k):
        raise _Bad()
    if x["line"] not in ("selfbuilt", "author"):
        raise _Bad()
    if (x["line"] == "author") != (k[1] == "author_transfer"):
        raise _Bad()
    return k


def _integer(x: dict[str, Any], k: str, lo: int, hi: int) -> None:
    if type(x[k]) is not int or not lo <= x[k] <= hi:
        raise _Bad()


def _common_ok(x: dict[str, Any]) -> None:
    _integer(x, "k_samples", K_SAMPLES, K_SAMPLES)
    _integer(x, "n_scored", K_SAMPLES, K_SAMPLES)
    _integer(x, "n_correct", 0, K_SAMPLES)
    _integer(x, "n_correct_hybrid", 0, K_SAMPLES)
    for k in ("p_pre", "old_p_pre", "b", "w"):
        if type(x[k]) not in (int, float) or not math.isfinite(x[k]):
            raise _Bad()
    if not isinstance(x["tier"], str) or not x["tier"].strip():
        raise _Bad()


def read_frozen_dev100_keys(val_parquet: Path) -> dict[str, Any]:
    """Decode only the ID-bearing leaves of the frozen Dev-100 parquet (no hashing)."""
    raw = _read(Path(val_parquet), 4_000_000)
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(pa.BufferReader(raw)).read(
        columns=["extra_info.source_id", "extra_info.variants"], use_threads=False
    )
    sids: list[str] = []
    keys: list[tuple[str, str]] = []
    for row in table.column("extra_info").to_pylist():
        sid = row["source_id"]
        variants = json.loads(row["variants"], object_pairs_hook=_pairs)
        if not isinstance(sid, str) or not sid or not isinstance(variants, list):
            raise _Bad()
        sids.append(sid)
        for v in variants:
            vid = v["variant_id"]
            if not isinstance(vid, str) or vid in ("", "author_transfer"):
                raise _Bad()
            keys.append((sid, vid))
    return {
        "file_bytes": len(raw),
        "source_ids": set(sids),
        "variant_keys": set(keys),
        "duplicates": len(sids) - len(set(sids)) + len(keys) - len(set(keys)),
        "all_keys": set(keys) | {(s, "author_transfer") for s in sids},
    }


def verify_pretest_evidence(
    mode: Any,
    *,
    pretest_ckpt: Path,
    val_parquet: Path,
    expected_ckpt: Optional[Path] = None,
) -> dict[str, Any]:
    """Run all three checks. `ok` is True only when every check matched and every input was readable."""
    if not is_valid_evidence_mode(mode):
        return {
            "ok": False,
            "status": "MODE_NOT_SELECTED",
            "mode": None,
            "errors": [
                f"pretest evidence mode must be given explicitly and must be {MODE_RAW_AND_REPORT} (all three checks)"
            ],
            "checks": [],
            "groups": {},
        }

    ckpt = Path(pretest_ckpt)
    items_dir = ckpt.parent / "items"
    checks: list[dict[str, Any]] = []
    unread: list[str] = []
    problems: list[str] = []

    def check(group: str, name: str, got: Any, want: Any) -> None:
        checks.append({"group": group, "name": name, "got": got, "want": want, "ok": got == want})

    if expected_ckpt is not None:
        same = os.path.abspath(ckpt) == os.path.abspath(expected_ckpt)
        check("base", "ckpt_path", "t051_path" if same else "other_path", "t051_path")

    def checkpoint() -> dict[tuple[str, str], dict[str, Any]]:
        raw = _read(ckpt, 2_000_000)
        rows = bad = dup = 0
        recs: dict[tuple[str, str], dict[str, Any]] = {}
        for line in raw.splitlines():
            if not line.strip():
                continue
            rows += 1
            try:
                x = _load(line)
                k = _key_of(x)
                _common_ok(x)
                _integer(x, "student_calls", K_SAMPLES, K_SAMPLES)
                for f in ("student_failed", "grader_tech_failed", "grader_llm_calls", "grader_llm_unknown"):
                    _integer(x, f, 0, K_SAMPLES)
                if x["n_correct"] != x["n_correct_hybrid"] or x["p_pre"] != x["n_correct"] / K_SAMPLES:
                    raise _Bad()
            except _BROKEN:
                bad += 1
                continue
            if k in recs:
                dup += 1
            else:
                recs[k] = x
        check("base", "ckpt_bytes", len(raw), PRETEST_CKPT_BYTES)
        check("base", "ckpt_rows", rows, N_KEYS)
        check("base", "ckpt_unique_keys", len(recs), N_KEYS)
        check("base", "ckpt_selfbuilt", sum(k[1] != "author_transfer" for k in recs), N_SELFBUILT)
        check("base", "ckpt_author", sum(k[1] == "author_transfer" for k in recs), N_AUTHOR)
        check("base", "ckpt_duplicate", dup, 0)
        check("base", "ckpt_bad_rows", bad, 0)
        return recs

    def t051_report(recs: dict[tuple[str, str], dict[str, Any]]) -> None:
        sb = [x for x in recs.values() if x["line"] == "selfbuilt"]
        au = [x for x in recs.values() if x["line"] == "author"]

        def rate(x: dict[str, Any]) -> float:
            return x["n_correct"] / x["n_scored"]

        check("report", "t051_calls", sum(x["student_calls"] + x["grader_llm_calls"] for x in recs.values()), 7384)
        check("report", "t051_failures", sum(x["student_failed"] + x["grader_tech_failed"] for x in recs.values()), 0)
        for name, part, mean, same in (("selfbuilt", sb, "0.3929", 48), ("author", au, "0.2925", 31)):
            got_mean = "%.4f" % (sum(map(rate, part)) / len(part)) if part else "none"
            check("report", f"t051_new_mean_{name}", got_mean, mean)
            check("report", f"t051_same_as_old_{name}", sum(abs(rate(x) - x["old_p_pre"]) < 1e-9 for x in part), same)
        easy = sum(rate(x) >= 0.625 for x in sb)
        hard = sum(rate(x) < 0.25 for x in sb)
        check("report", "t051_easy", easy, 53)
        check("report", "t051_moderate", len(sb) - easy - hard, 50)
        check("report", "t051_hard", hard, 75)

    def frozen() -> set[tuple[str, str]]:
        fz = read_frozen_dev100_keys(Path(val_parquet))
        check("raw_keys", "frozen_bytes", fz["file_bytes"], FROZEN_VAL_BYTES)
        check("raw_keys", "frozen_problems", len(fz["source_ids"]), N_PROBLEMS)
        check("raw_keys", "frozen_variants", len(fz["variant_keys"]), N_SELFBUILT)
        check("raw_keys", "frozen_duplicate", fz["duplicates"], 0)
        return fz["all_keys"]

    def items() -> dict[tuple[str, str], dict[str, Any]]:
        docs: dict[tuple[str, str], dict[str, Any]] = {}
        bad = dup = other = 0
        with _directory(Path(os.path.abspath(items_dir))) as fd:
            leaf = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                names = os.listdir(leaf)
            finally:
                os.close(leaf)
            if len(names) > 5000:
                raise _Bad()
            for name in names:
                if not re.fullmatch("[0-9a-f]{24}[.]json", name):
                    other += 1
                    continue
                try:
                    x = _load(_read_at(fd, name, 4_000_000))
                    k = _key_of(x)
                    _common_ok(x)
                    if not isinstance(x["responses"], list):
                        raise _Bad()
                except (*_BROKEN, OSError):
                    bad += 1
                    continue
                if k in docs:
                    dup += 1
                else:
                    docs[k] = x
        check("raw_keys", "items_valid", len(docs), N_KEYS)
        check("raw_keys", "items_selfbuilt", sum(k[1] != "author_transfer" for k in docs), N_SELFBUILT)
        check("raw_keys", "items_author", sum(k[1] == "author_transfer" for k in docs), N_AUTHOR)
        check("raw_keys", "items_duplicate", dup, 0)
        check("raw_keys", "items_bad_files", bad, 0)
        check("raw_keys", "items_other_entries", other, 0)
        return docs

    def answers(docs: dict[tuple[str, str], dict[str, Any]], recs: dict[tuple[str, str], dict[str, Any]]) -> None:
        total = failed = broken = short = recount = diff = 0
        for k, x in docs.items():
            right = scored = 0
            seen: list[Any] = []
            for r in x["responses"]:
                total += 1
                try:
                    seen.append(r["idx"])
                    state, ok, text = r["status"], r["correct"], r["text"]
                    if state in ("student_failed", "grader_failed"):
                        failed += 1
                        continue
                    if (state, ok) not in (("correct", 1), ("incorrect", 0)) or type(ok) is not int or not isinstance(text, str):
                        raise _Bad()
                    scored += 1
                    right += ok
                except _BROKEN:
                    broken += 1
            if len(seen) != K_SAMPLES or any(type(i) is not int for i in seen) or sorted(seen) != list(range(K_SAMPLES)):
                short += 1
            for y in (x, recs.get(k)):
                if y is None:
                    continue
                recount += (
                    (y["n_scored"] != scored)
                    + (y["n_correct"] != right)
                    + (y["p_pre"] != (right / scored if scored else 0.0))
                )
            if k in recs:
                diff += sum(type(x[f]) is not type(recs[k][f]) or x[f] != recs[k][f] for f in COMMON_FIELDS)
        check("raw_answers", "answers_total", total, N_KEYS * K_SAMPLES)
        check("raw_answers", "answers_failed", failed, 0)
        check("raw_answers", "answers_malformed", broken, 0)
        check("raw_answers", "items_not_16", short, 0)
        check("raw_answers", "items_compared", len(set(docs) & set(recs)), N_KEYS)
        check("raw_answers", "recount_differences", recount, 0)
        check("raw_answers", "common_field_differences", diff, 0)

    def step(group: str, name: str, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except _BROKEN:
            problems.append(f"{name} malformed")
            check(group, f"{name}_readable", "malformed", "ok")
        except Exception as exc:
            problems.append(f"{name} unread errno={int(getattr(exc, 'errno', 0) or 0)}")
            unread.append(group)
        return None

    recs = step("base", "ckpt", checkpoint)
    if recs is None:
        unread.append("report")
    else:
        step("report", "t051", t051_report, recs)
    want = step("raw_keys", "frozen_list", frozen)
    docs = step("raw_keys", "items", items)
    for name, got in (("ckpt", recs), ("items", docs)):
        if want is None or got is None:
            unread.append("raw_keys")
        else:
            check("raw_keys", f"{name}_missing_keys", len(want - set(got)), 0)
            check("raw_keys", f"{name}_extra_keys", len(set(got) - want), 0)
    if docs is None or recs is None:
        unread.append("raw_answers")
    else:
        step("raw_answers", "answers", answers, docs, recs)

    group_status: dict[str, str] = {}
    for g in ("base", "raw_keys", "raw_answers", "report"):
        if any(not c["ok"] for c in checks if c["group"] == g):
            group_status[g] = "MISMATCH"
        elif g in unread:
            group_status[g] = "INCOMPLETE"
        else:
            group_status[g] = "ok"
    mismatches = [c for c in checks if not c["ok"]]
    status = "MISMATCH" if mismatches else "INCOMPLETE" if unread else "PASS"
    errors = [f"pretest_evidence:{c['name']}: got {c['got']}, expected {c['want']}" for c in mismatches]
    errors += [f"pretest_evidence:{p}" for p in problems]
    return {
        "ok": status == "PASS",
        "status": status,
        "mode": mode,
        "pretest_path": str(ckpt),
        "groups": group_status,
        "checks": checks,
        "errors": errors,
        "computed_file_hash": False,
        "same_source_proven": False,
        "same_source_gap": SAME_SOURCE_GAP,
        "blind_spots": list(BLIND_SPOTS),
        "unverified_fields": list(UNVERIFIED_FIELDS),
    }


def print_pretest_evidence(res: dict[str, Any]) -> None:
    """Fixed names and numbers only."""
    print(f"pretest_evidence_mode: {res.get('mode') or 'NOT_SELECTED'}")
    print(f"pretest_evidence_status: {res['status']}")
    for g, st in res.get("groups", {}).items():
        print(f"pretest_evidence_{g}: {st}")
    for c in res.get("checks", []):
        print(f"  {c['name']}: {c['got']} expect {c['want']} {'ok' if c['ok'] else 'MISMATCH'}")
    if res.get("mode"):
        print("pretest_same_source_proven: False")
        print(f"pretest_same_source_gap: {res['same_source_gap']}")
        print(f"pretest_blind_spots: {'；'.join(res['blind_spots'])}")
        print(f"pretest_unverified_fields: {','.join(res['unverified_fields'])}")
