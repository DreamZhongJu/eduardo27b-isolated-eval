"""T-090 closed-book exam evaluator (NO lesson notes, NO judge, strict model verification).

Key guarantees:
  - Closed-book prompt contains ONLY the exam question (zero classroom turns, zero teacher text).
  - Hard-checks adapter_manifest.json before serving and GET /v1/models on every vLLM server.
  - Verifies returned ``response.model == requested_model`` on EVERY request (catches wrong student!).
  - Pure CPU rule grading via ``eduardo.utils.grade_math_answer`` (key ``acc``, main thread for SIGALRM).
  - Attempt-level failure ledger: hard-stops mid-run if failures > max(1, calls * 1%), strict <= 1% at end.
  - Checkpointed JSONL output supporting --resume and rejecting duplicate keys.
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
    BASE_MODEL_NAME,
    CLOSED_BOOK_EXAM_TEMPLATE,
    DEFAULT_EXAM_CHUNK_N,
    DEFAULT_EXAM_K,
    DEFAULT_EXAM_MAX_TOKENS,
    DEFAULT_EXAM_TEMP,
    TECH_FAIL_ABORT_RATE,
    assert_no_private_tags,
)


class ModelMismatchError(RuntimeError):
    """Raised when a wrong student/adapter is loaded or returned by the server."""


class StopLineExceededError(RuntimeError):
    """Raised when final failures exceed max(1, calls * 1%)."""


def build_closed_book_messages(problem_text: str) -> List[Dict[str, str]]:
    """Build single-turn closed-book exam messages (zero lesson context)."""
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
    """Assert closed-book exam input contains NO lesson notes, tutoring prompt, or tags."""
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
) -> Dict[str, Any]:
    manifest_p = adapter_dir / "adapter_manifest.json"
    weights_p = adapter_dir / "adapter_model.safetensors"
    cfg_p = adapter_dir / "adapter_config.json"
    if not (manifest_p.is_file() and weights_p.is_file() and cfg_p.is_file()):
        raise ModelMismatchError(f"Missing adapter files in {adapter_dir}")
    m = json.loads(manifest_p.read_text(encoding="utf-8"))
    checks = {
        "adapter_name": (m.get("adapter_name"), expected_name),
        "half": (m.get("half"), expected_half),
        "epochs": (int(m.get("epochs", -1)), int(expected_epochs)),
        "lora_r": (int(m.get("lora_r", -1)), int(expected_lora_r)),
        "seed": (int(m.get("seed", -1)), int(expected_seed)),
        "adapter_bytes": (int(m.get("adapter_bytes", -1)), int(weights_p.stat().st_size)),
    }
    for k, (got, exp) in checks.items():
        if got != exp:
            raise ModelMismatchError(
                f"Wrong adapter loaded in {adapter_dir}: field {k}={got!r} != expected {exp!r}"
            )
    return m


def verify_server_models(
    api_bases: Sequence[str],
    expected_models: Sequence[str],
    *,
    fetch_fn: Optional[Callable[[str], List[str]]] = None,
) -> Dict[str, List[str]]:
    """Verify every vLLM server exposes ALL expected model IDs (base + all LoRA adapters)."""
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
    """Fail immediately if the server responded with a different student/adapter model ID."""
    if not returned_model or str(returned_model) != str(requested_model):
        raise ModelMismatchError(
            f"Server model mismatch: requested={requested_model!r} returned={returned_model!r}"
        )


def make_rule_grader(*, allow_simple_fallback: bool = False) -> Callable[[str, str], Dict[str, Any]]:
    """Return CPU-only rule grader ``(solution_text, gold_answer) -> {acc, pred, incorrect_format}``.

    In live mode uses upstream ``eduardo.utils.grade_math_answer`` (which uses ``math-verify==0.8.0``
    and ``latex2sympy2-extended==1.10.2`` and returns ``acc`` key; must be called in main thread).
    """
    try:
        from eduardo.utils import grade_math_answer

        def _edu_grade(sol: str, gold: str) -> Dict[str, Any]:
            res = grade_math_answer(str(sol or ""), str(gold or ""))
            return {
                "acc": float(res.get("acc", 0.0)),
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
    """Attempt-level failure stop-line tracker matching Card v1 / T-088 rule."""

    def __init__(self, *, max_rate: float = TECH_FAIL_ABORT_RATE) -> None:
        self.calls: int = 0
        self.failures: int = 0
        self.max_rate: float = float(max_rate)

    def record(self, *, n_attempts: int, n_failed: int) -> None:
        self.calls += int(n_attempts)
        self.failures += int(n_failed)
        limit = max(1.0, self.calls * self.max_rate)
        if self.failures > limit:
            raise StopLineExceededError(
                f"Mid-run stop line exceeded: failures={self.failures} > max(1, {self.calls}*{self.max_rate})={limit:.2f}"
            )

    def assert_final_ok(self) -> None:
        rate = (self.failures / self.calls) if self.calls > 0 else 0.0
        if rate > self.max_rate:
            raise StopLineExceededError(
                f"Final stop line exceeded: failures={self.failures}/{self.calls} ({rate:.6f} > {self.max_rate})"
            )


def load_existing_records(path: Path) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    """Load checkpointed exam records, rejecting duplicate keys."""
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
) -> Tuple[List[str], int]:
    """Call OpenAI-compatible vLLM /v1/chat/completions with strict model identity check."""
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
        texts = [str((c.message.content if c.message else "") or "") for c in (resp.choices or [])]
        if len(texts) != int(n):
            return texts, int(n) - len(texts)
        return texts, 0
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
    generate_chunk_fn: Optional[Callable[..., Tuple[List[str], int]]] = None,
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
) -> Dict[str, Any]:
    """Run closed-book exam over all (model, item) slots with concurrent multi-GPU HTTP requests.

    Generation chunks execute concurrently across all ``api_bases`` (``max_workers = n_bases * concurrency_per_gpu``);
    CPU rule grading (``SIGALRM``), ``FailureLedger``, and JSONL checkpointing run strictly on the main thread.
    """
    records_jsonl.parent.mkdir(parents=True, exist_ok=True)
    grader = grader_fn or make_rule_grader(allow_simple_fallback=(generate_chunk_fn is not None))
    gen_fn = generate_chunk_fn or _call_openai_chunk
    ledger = FailureLedger(max_rate=max_failure_rate)

    ledger_path = records_jsonl.parent / "exam_attempts_ledger.jsonl"
    existing = load_existing_records(records_jsonl) if resume else {}
    if resume and ledger_path.is_file():
        _load_cumulative_ledger(ledger_path, ledger)
    elif resume:
        for rec in existing.values():
            n_att = int(rec.get("n_attempts", rec.get("n_scored", 0) + rec.get("n_failed", 0)))
            n_fail = int(rec.get("n_failed", 0))
            ledger.calls += n_att
            ledger.failures += n_fail

    # Build pending slot list deterministically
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
            chunks: List[Tuple[int, int, str]] = []
            remaining = int(k_attempts)
            c_idx = 0
            while remaining > 0:
                req_n = min(int(chunk_n), remaining)
                api_base = api_bases[(slot_idx + c_idx) % len(api_bases)] if api_bases else "http://synthetic/v1"
                req_seed = int(base_seed) + (slot_idx * 17) + c_idx
                chunks.append((req_n, req_seed, api_base))
                remaining -= req_n
                c_idx += 1
            pending_slots.append(
                {
                    "key": key,
                    "model_name": m_name,
                    "it": it,
                    "msgs": msgs,
                    "chunks": chunks,
                    "was_existing": key in existing,
                    "responses": [],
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
        n_workers = 1  # Keep custom single-thread test fakes strictly deterministic

    with ledger_path.open("a" if resume else "w", encoding="utf-8") as f_led:
        os.chmod(ledger_path, 0o600)

        def _finalize_slot(slot: Dict[str, Any]) -> None:
            nonlocal ran_slots, failed_slots, updated_existing_slot
            it = slot["it"]
            key = slot["key"]
            responses = slot["responses"]
            slot_failed = int(slot["slot_failed"])
            n_correct = 0
            n_incorrect_fmt = 0
            gold = str(it["answer"])
            for txt in responses:
                g = grader(txt, gold)
                if float(g.get("acc", 0.0)) >= 0.5:
                    n_correct += 1
                if int(g.get("incorrect_format", 0)):
                    n_incorrect_fmt += 1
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
                    texts, n_fail = gen_fn(
                        api_base=api_base,
                        model_name=slot["model_name"],
                        messages=slot["msgs"],
                        n=req_n,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        seed=req_seed,
                    )
                    f_led.write(json.dumps({"key": list(slot["key"]), "n_attempts": req_n, "n_failed": int(n_fail)}) + "\n")
                    f_led.flush()
                    ledger.record(n_attempts=req_n, n_failed=n_fail)
                    slot["responses"].extend(texts)
                    slot["slot_failed"] += int(n_fail)
                    slot["chunks_done"] += 1
                _finalize_slot(slot)
        else:
            # Bounded in-flight window so StopLineExceededError cancels promptly
            all_tasks: List[Tuple[Dict[str, Any], int, int, str]] = [
                (slot, req_n, req_seed, api_base)
                for slot in pending_slots
                for (req_n, req_seed, api_base) in slot["chunks"]
            ]
            max_in_flight = n_workers * 2
            task_iter = iter(all_tasks)
            in_flight: Dict[concurrent.futures.Future, Tuple[Dict[str, Any], int]] = {}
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
                        in_flight[fut] = (slot, req_n)

                _submit_more()
                try:
                    while in_flight:
                        done, _ = concurrent.futures.wait(
                            list(in_flight.keys()),
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        for fut in done:
                            slot, req_n = in_flight.pop(fut)
                            texts, n_fail = fut.result()
                            f_led.write(json.dumps({"key": list(slot["key"]), "n_attempts": req_n, "n_failed": int(n_fail)}) + "\n")
                            f_led.flush()
                            ledger.record(n_attempts=req_n, n_failed=n_fail)
                            slot["responses"].extend(texts)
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
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        },
    }
