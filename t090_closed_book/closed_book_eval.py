"""T-090 closed-book exam evaluator (NO lesson notes, NO judge, strict model/seed/resume checks).

Round 1 rework (Audit T-090_阶段0.md Items 2, 7, 9):
  - Item 2: ``req_seed = base_seed + slot_idx * k_attempts + c_idx * chunk_n`` so vLLM 0.19.1's
    ``seed + i`` gives ALL 16 distinct seeds per slot (hard-asserted!).
  - Item 7: Save raw exam responses (mode ``0600``, Pro 5000 only) to ``exam_raw_responses.jsonl``
    including ``finish_reason``, ``is_empty``, ``is_truncated``, ``missing_boxed``, ``acc``.
    Truncated responses (``finish_reason == 'length'``) count as WRONG (``acc = 0.0``).
    Missing ``acc`` key from grader raises hard error (NEVER defaults to 0.0!).
  - Item 9: Write ``exam_run_manifest.json`` binding exact ``exam_item_keys``, ``model_names``,
    ``k_attempts``, ``chunk_n``, ``temperature``, ``max_tokens``, ``base_seed`` (NO file hashes!).
    On ``--resume``: verify manifest FIRST, then check cumulative ``exam_attempts_ledger.jsonl``
    against stop line BEFORE issuing a single new request!
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import (
    CLOSED_BOOK_EXAM_TEMPLATE,
    DEFAULT_EXAM_CHUNK_N,
    DEFAULT_EXAM_K,
    DEFAULT_EXAM_MAX_TOKENS,
    DEFAULT_EXAM_TEMP,
    TECH_FAIL_ABORT_RATE,
    assert_no_private_tags,
)
from .train_student_lora import verify_manifest_matches_binding


class ModelMismatchError(RuntimeError):
    """Raised when a wrong student/adapter is loaded or returned by the server."""


class StopLineExceededError(RuntimeError):
    """Raised when final failures exceed max(1, calls * 1%)."""


class ResumeBindingError(ValueError):
    """Raised when --resume manifest or records do not match current run settings."""


def build_closed_book_messages(problem_text: str) -> List[Dict[str, str]]:
    prob = str(problem_text or "").strip()
    if not prob:
        raise ValueError("Empty exam problem text")
    msg = [{"role": "user", "content": CLOSED_BOOK_EXAM_TEMPLATE.format(problem=prob)}]
    assert_closed_book_no_notes(msg)
    return msg


def assert_closed_book_no_notes(
    messages: Sequence[Mapping[str, Any]],
    *,
    forbidden_lesson_snippets: Sequence[str] = (),
) -> None:
    if len(messages) != 1 or str(messages[0].get("role", "")) != "user":
        raise AssertionError(
            f"Closed-book exam must have exactly 1 user message, got {len(messages)} messages"
        )
    content = str(messages[0].get("content", ""))
    assert_no_private_tags(content, context="closed_book_exam")
    forbidden_markers = (
        "(hidden)",
        "This is the problem I am trying to understand:",
        "The conversation with the teacher will be about",
        "The conversation with the teacher has ended.",
    )
    for m in forbidden_markers:
        if m in content:
            raise AssertionError(f"Lesson/tutoring marker {m!r} leaked into closed-book exam input!")
    for snip in forbidden_lesson_snippets:
        s = str(snip or "").strip()
        if len(s) >= 12 and s in content:
            raise AssertionError("Classroom lesson snippet leaked into closed-book exam input!")


def verify_adapter_manifest_for_eval(
    adapter_dir: Path,
    *,
    expected_name: str,
    expected_half: str,
    expected_epochs: int,
    expected_lora_r: int,
    expected_seed: int,
    expected_lr: Optional[float] = None,
    expected_lora_alpha: Optional[int] = None,
    expected_lora_dropout: Optional[float] = None,
    expected_batch_size: Optional[int] = None,
    expected_max_seq_len: Optional[int] = None,
    expected_save_dtype: Optional[str] = None,
    expected_source_ids: Optional[Sequence[str]] = None,
    expected_n_dialogues: Optional[int] = None,
) -> Dict[str, Any]:
    manifest_p = adapter_dir / "adapter_manifest.json"
    weights_p = adapter_dir / "adapter_model.safetensors"
    cfg_p = adapter_dir / "adapter_config.json"
    if not (manifest_p.is_file() and weights_p.is_file() and cfg_p.is_file()):
        raise ModelMismatchError(f"Missing adapter files in {adapter_dir}")
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    try:
        verify_manifest_matches_binding(
            m,
            expected_name=expected_name,
            expected_half=expected_half,
            expected_epochs=expected_epochs,
            expected_lora_r=expected_lora_r,
            expected_seed=expected_seed,
            expected_lr=expected_lr,
            expected_lora_alpha=expected_lora_alpha,
            expected_lora_dropout=expected_lora_dropout,
            expected_batch_size=expected_batch_size,
            expected_max_seq_len=expected_max_seq_len,
            expected_save_dtype=expected_save_dtype,
            expected_source_ids=expected_source_ids,
            expected_n_dialogues=expected_n_dialogues,
            weights_path=weights_p,
        )
    except ValueError as exc:
        raise ModelMismatchError(str(exc)) from exc
    return m


def verify_server_models(
    api_bases: Sequence[str],
    expected_models: Sequence[str],
    *,
    fetch_fn: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, List[str]]:
    def _default_fetch(base_url: str) -> List[str]:
        url = base_url.rstrip("/") + "/models"
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(item.get("id", "")) for item in (data.get("data") or [])]

    fn = fetch_fn or _default_fetch
    exp_set = set(expected_models)
    found: Dict[str, List[str]] = {}
    for base in api_bases:
        ids = fn(base)
        missing = sorted(exp_set - set(ids))
        if missing:
            raise ModelMismatchError(
                f"Server {base} missing expected model IDs: {missing} (found={sorted(ids)})"
            )
        found[base] = sorted(ids)
    return found


def check_response_model_identity(requested_model: str, returned_model: Optional[str]) -> None:
    if not returned_model or str(returned_model) != str(requested_model):
        raise ModelMismatchError(
            f"Server model mismatch: requested={requested_model!r} returned={returned_model!r}"
        )


def plan_chunk_seeds(
    *,
    base_seed: int,
    slot_idx: int,
    k_attempts: int,
    chunk_n: int,
) -> List[Tuple[int, int]]:
    """Plan ``[(req_n, req_seed), ...]`` guaranteeing ``k_attempts`` DISTINCT seeds under vLLM ``seed + i``.

    Item 2: stride across chunks is ``chunk_n`` and stride across slots is ``k_attempts``,
    so expanded seeds ``[req_seed + i for req_n, req_seed in chunks for i in range(req_n)]``
    are strictly disjoint both within a slot AND across all slots!
    """
    chunks: List[Tuple[int, int]] = []
    remaining = int(k_attempts)
    offset = 0
    slot_base = int(base_seed) + int(slot_idx) * int(k_attempts)
    while remaining > 0:
        req_n = min(int(chunk_n), remaining)
        chunks.append((req_n, slot_base + offset))
        offset += req_n
        remaining -= req_n
    expanded = [s + i for rn, s in chunks for i in range(rn)]
    if len(expanded) != int(k_attempts) or len(set(expanded)) != int(k_attempts):
        raise AssertionError(f"Duplicate seeds planned for slot {slot_idx}: {expanded}")
    return chunks


def make_rule_grader(*, allow_simple_fallback: bool = False) -> Callable[[str, str], Dict[str, Any]]:
    try:
        from eduardo.utils import grade_math_answer

        def _edu_grade(sol: str, gold: str) -> Dict[str, Any]:
            res = grade_math_answer(str(sol or ""), str(gold or ""))
            if not isinstance(res, Mapping) or "acc" not in res:
                raise KeyError("eduardo.utils.grade_math_answer result missing required 'acc' key!")
            return {
                "acc": float(res["acc"]),
                "pred": str(res.get("pred", "")),
                "incorrect_format": int(res.get("incorrect_format", 0)),
            }

        return _edu_grade
    except Exception:
        if not allow_simple_fallback:
            raise

    _BOX_RE = re.compile(r"\\boxed\{([^{}]+)\}")

    def _simple_grade(sol: str, gold: str) -> Dict[str, Any]:
        ms = _BOX_RE.findall(str(sol or ""))
        if not ms:
            return {"acc": 0.0, "pred": "", "incorrect_format": 1}
        pred = ms[-1].strip()
        ok = pred == str(gold or "").strip()
        return {"acc": 1.0 if ok else 0.0, "pred": pred, "incorrect_format": 0}

    return _simple_grade


class FailureLedger:
    def __init__(self, *, max_rate: float = TECH_FAIL_ABORT_RATE) -> None:
        self.calls: int = 0
        self.failures: int = 0
        self.max_rate: float = float(max_rate)

    def check_midrun(self) -> None:
        limit = max(1.0, self.calls * self.max_rate)
        if self.failures > limit:
            raise StopLineExceededError(
                f"Mid-run stop line exceeded: failures={self.failures} > max(1, {self.calls}*{self.max_rate})={limit:.2f}"
            )

    def record(self, *, n_attempts: int, n_failed: int) -> None:
        self.calls += int(n_attempts)
        self.failures += int(n_failed)
        self.check_midrun()

    def assert_final_ok(self) -> None:
        rate = (self.failures / self.calls) if self.calls > 0 else 0.0
        if rate > self.max_rate:
            raise StopLineExceededError(
                f"Final stop line exceeded: failures={self.failures}/{self.calls} ({rate:.6f} > {self.max_rate})"
            )


def load_existing_records(path: Path) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            key = (
                str(rec["model_name"]),
                str(rec["item_type"]),
                str(rec["source_id"]),
                str(rec["variant_id"]),
            )
            if key in out:
                raise ValueError(f"Duplicate exam record key in {path}: {key}")
            out[key] = rec
    return out


def _rewrite_records_atomic(path: Path, records: Mapping[Tuple[str, str, str, str], Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _write_json_0600(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _load_cumulative_ledger(ledger_path: Path, ledger: FailureLedger) -> None:
    if not ledger_path.is_file():
        return
    with ledger_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            ev = json.loads(raw)
            ledger.calls += int(ev.get("n_attempts", 0))
            ledger.failures += int(ev.get("n_failed", 0))


def _canonical_item_keys(exam_items: Sequence[Mapping[str, Any]]) -> List[List[str]]:
    return sorted(
        [str(it["item_type"]), str(it["line"]), str(it["source_id"]), str(it["variant_id"]), str(it["half"])]
        for it in exam_items
    )


def _build_exam_binding(
    *,
    exam_items: Sequence[Mapping[str, Any]],
    model_names: Sequence[str],
    k_attempts: int,
    chunk_n: int,
    temperature: float,
    max_tokens: int,
    base_seed: int,
) -> Dict[str, Any]:
    return {
        "exam_item_keys": _canonical_item_keys(exam_items),
        "model_names": sorted(str(m) for m in model_names),
        "k_attempts": int(k_attempts),
        "chunk_n": int(chunk_n),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "base_seed": int(base_seed),
        "hash_computed": False,
    }


def _verify_exam_binding(manifest_path: Path, expected: Mapping[str, Any]) -> None:
    actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    diffs = []
    for k in ("exam_item_keys", "model_names", "k_attempts", "chunk_n", "temperature", "max_tokens", "base_seed"):
        if actual.get(k) != expected.get(k):
            diffs.append(f"{k} mismatch")
    if diffs:
        raise ResumeBindingError(
            f"Exam resume manifest mismatch in {manifest_path}: {', '.join(diffs)}"
        )


_THREAD_LOCAL = threading.local()


def _get_thread_openai_client(api_base: str, timeout: float = 180.0) -> Any:
    import openai

    cache = getattr(_THREAD_LOCAL, "clients", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.clients = cache
    key = (str(api_base), float(timeout))
    if key not in cache:
        cache[key] = openai.OpenAI(
            base_url=api_base,
            api_key="EMPTY",
            timeout=timeout,
            max_retries=2,
        )
    return cache[key]


def _normalize_chunk_items(raw_items: Sequence[Any]) -> List[Tuple[str, str]]:
    """Accept either ``List[str]`` (legacy test fake) or ``List[(text, finish_reason)]``."""
    out: List[Tuple[str, str]] = []
    for item in raw_items:
        if isinstance(item, tuple) and len(item) == 2:
            out.append((str(item[0] or ""), str(item[1] or "")))
        elif isinstance(item, Mapping):
            out.append((str(item.get("text", "") or ""), str(item.get("finish_reason", "") or "")))
        else:
            out.append((str(item or ""), "stop"))
    return out


def _call_openai_chunk(
    *,
    api_base: str,
    model_name: str,
    messages: List[Dict[str, str]],
    n: int,
    temperature: float,
    max_tokens: int,
    seed: int,
    timeout: float = 180.0,
) -> Tuple[List[Tuple[str, str]], int]:
    client = _get_thread_openai_client(api_base, timeout=timeout)
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            n=int(n),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            seed=int(seed),
        )
        check_response_model_identity(model_name, getattr(resp, "model", None))
        items = [
            (
                str((c.message.content if c.message else "") or ""),
                str(getattr(c, "finish_reason", "") or ""),
            )
            for c in (resp.choices or [])
        ]
        if len(items) != int(n):
            return items, int(n) - len(items)
        return items, 0
    except ModelMismatchError:
        raise
    except Exception:
        return [], int(n)


def run_closed_book_exam(
    *,
    exam_items: Sequence[Mapping[str, Any]],
    model_names: Sequence[str],
    records_jsonl: Path,
    api_bases: Sequence[str] = (),
    generate_chunk_fn: Optional[Callable[..., Tuple[Sequence[Any], int]]] = None,
    grader_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
    k_attempts: int = DEFAULT_EXAM_K,
    chunk_n: int = DEFAULT_EXAM_CHUNK_N,
    temperature: float = DEFAULT_EXAM_TEMP,
    max_tokens: int = DEFAULT_EXAM_MAX_TOKENS,
    base_seed: int = 42,
    resume: bool = True,
    max_failure_rate: float = TECH_FAIL_ABORT_RATE,
    lesson_snippets_by_sid: Optional[Mapping[str, Sequence[str]]] = None,
    progress_every: int = 100,
    concurrency_per_gpu: int = 4,
    raw_responses_jsonl: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run closed-book exam with distinct 16 seeds, raw 0600 logging, strict resume & stop line."""
    records_jsonl.parent.mkdir(parents=True, exist_ok=True)
    grader = grader_fn or make_rule_grader(allow_simple_fallback=(generate_chunk_fn is not None))
    gen_fn = generate_chunk_fn or _call_openai_chunk
    ledger = FailureLedger(max_rate=max_failure_rate)

    manifest_path = records_jsonl.parent / "exam_run_manifest.json"
    ledger_path = records_jsonl.parent / "exam_attempts_ledger.jsonl"
    raw_path = raw_responses_jsonl or (records_jsonl.parent / "exam_raw_responses.jsonl")
    expected_binding = _build_exam_binding(
        exam_items=exam_items,
        model_names=model_names,
        k_attempts=k_attempts,
        chunk_n=chunk_n,
        temperature=temperature,
        max_tokens=max_tokens,
        base_seed=base_seed,
    )

    # Item 9: verify binding & cumulative ledger FIRST before issuing ANY request!
    existing: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if resume and manifest_path.is_file():
        _verify_exam_binding(manifest_path, expected_binding)
    elif resume and records_jsonl.is_file():
        raise ResumeBindingError(
            f"Found existing {records_jsonl} without {manifest_path}; refusing blind resume!"
        )
    else:
        _write_json_0600(manifest_path, expected_binding)

    if resume:
        existing = load_existing_records(records_jsonl)
        exp_key_set = {
            (str(m), str(it["item_type"]), str(it["source_id"]), str(it["variant_id"]))
            for m in model_names
            for it in exam_items
        }
        foreign = set(existing.keys()) - exp_key_set
        if foreign:
            raise ResumeBindingError(
                f"Existing {records_jsonl} contains {len(foreign)} foreign keys not in current exam set!"
            )
        if ledger_path.is_file():
            _load_cumulative_ledger(ledger_path, ledger)
            # Check cumulative stop line BEFORE making ANY new call!
            ledger.check_midrun()
        elif existing:
            for rec in existing.values():
                n_att = int(rec.get("n_attempts", rec.get("n_scored", 0) + rec.get("n_failed", 0)))
                n_fail = int(rec.get("n_failed", 0))
                ledger.calls += n_att
                ledger.failures += n_fail
            ledger.check_midrun()

    # Build pending slots deterministically with Item 2 distinct seed planning
    pending_slots: List[Dict[str, Any]] = []
    slot_idx = 0
    for m_name in model_names:
        for it in exam_items:
            sid = str(it["source_id"])
            vid = str(it["variant_id"])
            it_type = str(it["item_type"])
            key = (m_name, it_type, sid, vid)
            if (
                key in existing
                and int(existing[key].get("n_scored", 0)) == int(k_attempts)
                and int(existing[key].get("n_failed", 0)) == 0
            ):
                slot_idx += 1
                continue
            msgs = build_closed_book_messages(str(it["problem"]))
            if lesson_snippets_by_sid and sid in lesson_snippets_by_sid:
                assert_closed_book_no_notes(msgs, forbidden_lesson_snippets=lesson_snippets_by_sid[sid])
            seed_plan = plan_chunk_seeds(
                base_seed=base_seed,
                slot_idx=slot_idx,
                k_attempts=k_attempts,
                chunk_n=chunk_n,
            )
            chunks: List[Tuple[int, int, str]] = []
            for c_idx, (req_n, req_seed) in enumerate(seed_plan):
                api_base = api_bases[(slot_idx + c_idx) % len(api_bases)] if api_bases else "http://synthetic/v1"
                chunks.append((req_n, req_seed, api_base))
            pending_slots.append(
                {
                    "key": key,
                    "model_name": m_name,
                    "it": it,
                    "msgs": msgs,
                    "chunks": chunks,
                    "was_existing": key in existing,
                    "responses": [],  # list of (text, finish_reason, req_seed)
                    "slot_failed": 0,
                    "chunks_done": 0,
                    "chunks_total": len(chunks),
                }
            )
            slot_idx += 1

    t0 = time.monotonic()
    total_slots = len(model_names) * len(exam_items)
    done_before = len(existing)
    ran_slots = 0
    failed_slots = 0
    updated_existing_slot = False
    n_workers = max(1, (len(api_bases) if api_bases else 1) * max(1, int(concurrency_per_gpu)))
    if generate_chunk_fn is not None and not api_bases:
        n_workers = 1

    raw_mode = "a" if (resume and raw_path.is_file()) else "w"
    with ledger_path.open("a" if resume else "w", encoding="utf-8") as f_led, raw_path.open(raw_mode, encoding="utf-8") as f_raw:
        os.chmod(ledger_path, 0o600)
        os.chmod(raw_path, 0o600)

        def _finalize_slot(slot: Dict[str, Any]) -> None:
            nonlocal ran_slots, failed_slots, updated_existing_slot
            it = slot["it"]
            key = slot["key"]
            responses = slot["responses"]
            slot_failed = int(slot["slot_failed"])
            n_correct = 0
            n_incorrect_fmt = 0
            n_empty = 0
            n_missing_boxed = 0
            n_truncated = 0
            gold = str(it["answer"])
            for att_idx, (txt, finish_reason, att_seed) in enumerate(responses):
                is_empty = not txt.strip()
                is_truncated = str(finish_reason).lower() == "length"
                g = grader(txt, gold)
                # Item 7: missing 'acc' key MUST raise immediately — NEVER default to 0!
                if not isinstance(g, Mapping) or "acc" not in g:
                    raise KeyError(
                        f"Grader output missing required 'acc' key for {key} attempt {att_idx}!"
                    )
                raw_acc = float(g["acc"])
                inc_fmt = int(g.get("incorrect_format", 0))
                missing_boxed = bool(inc_fmt)
                # Item 7: truncated responses count as WRONG (acc = 0.0)
                final_acc = 0.0 if is_truncated else raw_acc
                if final_acc >= 0.5:
                    n_correct += 1
                if inc_fmt:
                    n_incorrect_fmt += 1
                if is_empty:
                    n_empty += 1
                if missing_boxed:
                    n_missing_boxed += 1
                if is_truncated:
                    n_truncated += 1
                # Raw response saved ONLY on Pro 5000 (mode 0600); never exported to 组织/
                f_raw.write(
                    json.dumps(
                        {
                            "model_name": slot["model_name"],
                            "item_type": str(it["item_type"]),
                            "line": str(it["line"]),
                            "source_id": str(it["source_id"]),
                            "variant_id": str(it["variant_id"]),
                            "half": str(it["half"]),
                            "attempt_idx": att_idx,
                            "seed": int(att_seed),
                            "finish_reason": str(finish_reason),
                            "is_empty": is_empty,
                            "is_truncated": is_truncated,
                            "missing_boxed": missing_boxed,
                            "raw_grader_acc": raw_acc,
                            "acc": final_acc,
                            "pred": str(g.get("pred", "")),
                            "response_text": txt,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f_raw.flush()
            n_scored = len(responses)
            acc = (n_correct / n_scored) if n_scored > 0 else 0.0
            rec = {
                "model_name": slot["model_name"],
                "item_type": str(it["item_type"]),
                "line": str(it["line"]),
                "source_id": str(it["source_id"]),
                "variant_id": str(it["variant_id"]),
                "half": str(it["half"]),
                "n_attempts": int(k_attempts),
                "n_scored": n_scored,
                "n_failed": slot_failed,
                "n_correct": n_correct,
                "n_incorrect_format": n_incorrect_fmt,
                "n_empty": n_empty,
                "n_missing_boxed": n_missing_boxed,
                "n_truncated": n_truncated,
                "accuracy": acc,
            }
            existing[key] = rec
            if slot["was_existing"]:
                updated_existing_slot = True
                _rewrite_records_atomic(records_jsonl, existing)
            else:
                with records_jsonl.open("a", encoding="utf-8") as fout:
                    os.chmod(records_jsonl, 0o600)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
            ran_slots += 1
            if slot_failed > 0:
                failed_slots += 1
            if progress_every > 0 and ran_slots % progress_every == 0:
                print(
                    f"[exam] progress slots={len(existing)}/{total_slots} "
                    f"calls={ledger.calls} failures={ledger.failures} "
                    f"elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

        if n_workers == 1:
            for slot in pending_slots:
                for req_n, req_seed, api_base in slot["chunks"]:
                    raw_items, n_fail = gen_fn(
                        api_base=api_base,
                        model_name=slot["model_name"],
                        messages=slot["msgs"],
                        n=req_n,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        seed=req_seed,
                    )
                    norm_items = _normalize_chunk_items(raw_items)
                    f_led.write(json.dumps({"key": list(slot["key"]), "n_attempts": req_n, "n_failed": int(n_fail), "seed_start": int(req_seed)}) + "\n")
                    f_led.flush()
                    ledger.record(n_attempts=req_n, n_failed=n_fail)
                    for i_item, (txt, fr) in enumerate(norm_items):
                        slot["responses"].append((txt, fr, int(req_seed) + i_item))
                    slot["slot_failed"] += int(n_fail)
                    slot["chunks_done"] += 1
                _finalize_slot(slot)
        else:
            all_tasks: List[Tuple[Dict[str, Any], int, int, str]] = [
                (slot, req_n, req_seed, api_base)
                for slot in pending_slots
                for (req_n, req_seed, api_base) in slot["chunks"]
            ]
            max_in_flight = n_workers * 2
            task_iter = iter(all_tasks)
            in_flight: Dict[concurrent.futures.Future, Tuple[Dict[str, Any], int, int]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                def _submit_more() -> None:
                    while len(in_flight) < max_in_flight:
                        try:
                            slot, req_n, req_seed, api_base = next(task_iter)
                        except StopIteration:
                            break
                        fut = pool.submit(
                            gen_fn,
                            api_base=api_base,
                            model_name=slot["model_name"],
                            messages=slot["msgs"],
                            n=req_n,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            seed=req_seed,
                        )
                        in_flight[fut] = (slot, req_n, req_seed)

                _submit_more()
                try:
                    while in_flight:
                        done, _ = concurrent.futures.wait(
                            list(in_flight.keys()),
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        for fut in done:
                            slot, req_n, req_seed = in_flight.pop(fut)
                            raw_items, n_fail = fut.result()
                            norm_items = _normalize_chunk_items(raw_items)
                            f_led.write(json.dumps({"key": list(slot["key"]), "n_attempts": req_n, "n_failed": int(n_fail), "seed_start": int(req_seed)}) + "\n")
                            f_led.flush()
                            ledger.record(n_attempts=req_n, n_failed=n_fail)
                            for i_item, (txt, fr) in enumerate(norm_items):
                                slot["responses"].append((txt, fr, int(req_seed) + i_item))
                            slot["slot_failed"] += int(n_fail)
                            slot["chunks_done"] += 1
                            if slot["chunks_done"] == slot["chunks_total"]:
                                _finalize_slot(slot)
                        _submit_more()
                except Exception:
                    for fut in in_flight:
                        fut.cancel()
                    raise

    if not records_jsonl.is_file() or (not resume and ran_slots == 0):
        _rewrite_records_atomic(records_jsonl, existing)

    ledger.assert_final_ok()
    return {
        "records": list(existing.values()),
        "summary": {
            "total_slots": total_slots,
            "resumed_slots": done_before,
            "ran_slots": ran_slots,
            "failed_slots": failed_slots,
            "retried_existing_slot": updated_existing_slot,
            "calls": ledger.calls,
            "failures": ledger.failures,
            "failure_rate": (ledger.failures / ledger.calls) if ledger.calls > 0 else 0.0,
            "raw_responses_jsonl": str(raw_path),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
    }
