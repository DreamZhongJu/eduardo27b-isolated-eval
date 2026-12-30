"""Screen the 235 verified new homework items against the already-running Qwen4 (19110) service.

Inbox #45 (2026-12-30):
- Uses the EXISTING local OpenAI-compatible Qwen4-35B-A3B `/v1/completions` service
  (e.g., http://127.0.0.1:19110). NEVER calls `/v1/chat/completions` (Inbox #46: the live
  Qwen4 tokenizer rejects chat/completions with HTTP 400 requiring native chat encoding).
  NEVER starts, stops, probes GPUs, or modifies any running server.
- Reuses J-002's verified Qwen4 non-thinking framing verbatim (`clients.py:complete_chat_via_completions`):
  neutralizes `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, frames as
  `<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
  and passes `stop=["<|im_end|>", "<|endoftext|>"]`.
  Equivalence boundary: protocol/template framing matches J-002's live-verified 19110 calls
  (`t093-20261230-221608`, `221637`); the original 94+94 calibration itself ran on the earlier
  `/v1/chat/completions` Qwen4 server and has NOT been re-run over `/v1/completions`.
- Uses the frozen `v1` calibration prompt snapshot (`calib_prompt_frozen.txt`) verified against
  `calib_lock.json` (`passed=True`, `expected_denom=94`, `min_pass=85`, `is_mock=False`, `is_smoke=False`).
- Original sampling parameters: `temperature=0.6`, `top_p=0.95`, `max_tokens=4096`,
  `chat_template_kwargs={"enable_thinking": False}`, 3 votes/pair, max 1 parse-failure retry/vote.
- Exact prefilter: `<NUM>` digit normalization + char 5-gram Jaccard >= 0.8 (`5*inter >= 4*union`).
  Prefilter hits DO NOT forge votes (`vote_tickets=[]`, `calls=0`).
- Blinded judge payload: ONLY `{example, example_solution, homework, homework_solution}`.
- Stores server-local 0600 per-homework records with vote tickets, ticket IDs, seeds, vote counts,
  bucket, parsed failing_step/copy_works, and raw judge response text (`judge_rationales`).
  Stdout and summary JSON are strictly counts-only (`assert_no_text_leak_in_summary`).
- NEVER re-judges or modifies old items! Joins the existing 55 qualified old training C/D items
  read-only as slot-1 priority; if a problem has no qualified old C/D, two distinct qualified new
  C/D items may fill `main_exam_1` and `main_exam_2`. Locks the 2 main-exam items deterministically
  WITHOUT reading student scores, and preserves ALL distinct qualified C/D items in full inventory.
- Reports truthfully if `< 100` two-homework problems qualify (`T092_NEW235_DONE_BELOW_100`);
  never expands pool or drafts more problems.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_core import (
    CALIB_DENOM,
    CALIB_MIN_PASS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    KEEP_LABELS,
    LABELS,
    MAX_PARSE_RETRIES_PER_VOTE,
    MAX_TOKENS,
    VOTES_PER_PAIR,
    SecurityBoundaryError,
    aggregate_votes,
    append_jsonl_0600,
    assert_no_score_keys_in_judge_payload,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    build_judge_prompt,
    check_prefilter_similar,
    classify_origin,
    difficulty_bucket,
    format_machine_summary,
    is_answer_only_solution,
    normalize_t023_text,
    parse_judge_vote,
    read_jsonl,
    validate_prompt_template,
    write_json_0600,
    write_jsonl_0600,
)

NEAR_LABELS: Set[str] = {"A", "B", "prefilter_dropped"}
FAR_LABELS: Set[str] = {"C", "D"}
TRAIN_MIN_TWO_HW = 100
TRAIN_TARGET_CAP = 150
NEW235_DEFAULT_WALL_S = 3600
QWEN4_STOP_TOKENS: Tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
QWEN4_DEFAULT_MODEL = "Qwen4-35B-A3B"
FATAL_HTTP_CODES: Set[int] = {400, 401, 403, 404, 422}


LOOPBACK_HOSTS: Set[str] = {"127.0.0.1", "localhost", "::1"}
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen_loopback_safe(req_or_url: Any, *, timeout: int):
    """Bypass external proxies strictly for loopback hosts without mutating env vars."""
    url_s = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
    host = (urllib.parse.urlparse(url_s).hostname or "").strip().lower()
    if host in LOOPBACK_HOSTS:
        return _DIRECT_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


class FatalEndpointError(RuntimeError):
    """Raised on deterministic HTTP/model/endpoint errors (e.g., 400/404, wrong model casing)."""


def frame_qwen4_completions_prompt(prompt: str, *, enable_thinking: bool = False) -> str:
    """Exact reuse of J-002 `clients.py:complete_chat_via_completions` Qwen4 framing."""
    content = (
        str(prompt)
        .replace("<|im_start|>", "[im_start]")
        .replace("<|im_end|>", "[im_end]")
        .replace("<|endoftext|>", "[endoftext]")
    )
    suffix = "" if enable_thinking else "<think>\n\n</think>\n\n"
    return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n{suffix}"


class VLLMCompletionsClient:
    """Minimal stdlib HTTP client calling ONLY `/v1/completions` (never `/v1/chat/completions`)."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_tokens: int = MAX_TOKENS,
        enable_thinking: bool = False,
        stop: Sequence[str] = QWEN4_STOP_TOKENS,
        timeout_s: int = 180,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        if not self.base_url:
            raise ValueError("base_url_required")
        self.model = str(model).strip()
        if not self.model:
            raise ValueError("model_required")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.stop = list(stop)
        self.timeout_s = int(timeout_s)

    def build_payload(self, prompt: str, *, seed: Optional[int] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": frame_qwen4_completions_prompt(prompt, enable_thinking=self.enable_thinking),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stop": list(self.stop),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        assert_no_score_keys_in_judge_payload(payload)
        return payload

    def complete(self, prompt: str, *, seed: Optional[int] = None) -> str:
        url = f"{self.base_url}/v1/completions"
        payload = self.build_payload(prompt, seed=seed)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _urlopen_loopback_safe(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_snip = ""
            try:
                err_snip = exc.read().decode("utf-8", "replace")[:160]
            except Exception:
                pass
            if exc.code in FATAL_HTTP_CODES:
                raise FatalEndpointError(f"fatal_http_{exc.code}:{err_snip}") from exc
            raise RuntimeError(f"http_{exc.code}:{err_snip}") from exc
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise RuntimeError("empty_choices_from_vllm_completions")
        text = choices[0].get("text")
        if not isinstance(text, str):
            raise RuntimeError("missing_text_in_vllm_completions_choice")
        return text


def _load_id_union(csv_paths: Optional[str], *, required: bool = False) -> Set[str]:
    if not csv_paths or not str(csv_paths).strip():
        if required:
            raise SecurityBoundaryError("exclude_sids_required")
        return set()
    parts = [p.strip() for p in str(csv_paths).split(",") if p.strip()]
    if not parts:
        if required:
            raise SecurityBoundaryError("exclude_sids_empty")
        return set()
    out: Set[str] = set()
    for part in parts:
        p = Path(part)
        assert_not_test_path(p)
        if not p.exists():
            raise FileNotFoundError(f"exclude_file_missing:{p}")
        if p.suffix.lower() == ".jsonl":
            for r in read_jsonl(p):
                sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
                if sid:
                    out.add(sid)
        elif p.suffix.lower() == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(obj, list):
                raise ValueError(f"exclude_json_must_be_list:{p}")
            for it in obj:
                if isinstance(it, str) and it.strip():
                    out.add(it.strip())
                elif isinstance(it, dict):
                    sid = str(it.get("source_id") or it.get("problem_id") or "").strip()
                    if sid:
                        out.add(sid)
        else:
            raise ValueError(f"unsupported_exclude_format:{p.suffix}")
    if required and not out:
        raise SecurityBoundaryError("exclude_sids_loaded_empty")
    return out


def _load_verified_t065_ref_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    assert_not_test_path(path)
    if not path.exists():
        raise FileNotFoundError(f"t065_ref_missing:{path}")
    out: Dict[str, str] = {}
    for r in read_jsonl(path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid or r.get("verified") is not True:
            continue
        payload = r.get("_solution_payload") if isinstance(r.get("_solution_payload"), Mapping) else {}
        sol = str(r.get("ref_solution") or payload.get("ground_truth_solution") or r.get("selected_solution") or r.get("solution") or "").strip()
        ans = r.get("source_answer") or r.get("answer")
        if sol and not is_answer_only_solution(sol, ans):
            out[sid] = sol
    return out


def _verify_and_load_locked_prompt(
    calib_lock_path: Path,
    prompt_file_path: Optional[Path] = None,
    *,
    expected_prompt_version: str = "v1",
    allow_mock_calib: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    assert_not_test_path(calib_lock_path)
    if not calib_lock_path.exists():
        raise SecurityBoundaryError("calib_lock_missing")
    lock = json.loads(calib_lock_path.read_text(encoding="utf-8"))
    if lock.get("passed") is not True:
        raise SecurityBoundaryError("calib_lock_not_passed")
    if not allow_mock_calib:
        if lock.get("is_mock") is True:
            raise SecurityBoundaryError("calib_lock_is_mock_refused")
        if lock.get("is_smoke") is True:
            raise SecurityBoundaryError("calib_lock_is_smoke_refused")
        if int(lock.get("expected_denom", 0)) != CALIB_DENOM or int(lock.get("min_pass", 0)) != CALIB_MIN_PASS:
            raise SecurityBoundaryError("calib_lock_formal_threshold_mismatch")
    if str(lock.get("prompt_version") or "") != str(expected_prompt_version):
        raise SecurityBoundaryError(f"calib_prompt_version_mismatch:{lock.get('prompt_version')}!={expected_prompt_version}")
    snap_name = str(lock.get("prompt_snapshot_file") or "").strip()
    if not snap_name:
        raise SecurityBoundaryError("calib_prompt_snapshot_name_missing")
    snap_path = calib_lock_path.parent / snap_name
    assert_not_test_path(snap_path)
    if not snap_path.exists():
        raise SecurityBoundaryError(f"calib_prompt_snapshot_missing:{snap_path}")
    tpl = snap_path.read_text(encoding="utf-8")
    validate_prompt_template(tpl)
    if prompt_file_path is not None:
        assert_not_test_path(prompt_file_path)
        if not prompt_file_path.exists():
            raise FileNotFoundError(f"prompt_file_missing:{prompt_file_path}")
        if prompt_file_path.read_text(encoding="utf-8") != tpl:
            raise SecurityBoundaryError("prompt_file_differs_from_calib_snapshot")
    return tpl, dict(lock)


def _discover_served_model(base_url: str, *, requested_model: str = "", timeout_s: int = 10) -> str:
    url = f"{base_url.rstrip('/')}/v1/models"
    with _urlopen_loopback_safe(url, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    data = body.get("data") or []
    ids = [str(it["id"]) for it in data if isinstance(it, Mapping) and it.get("id")]
    if not ids:
        raise FatalEndpointError(f"v1_models_empty_at:{url}")
    req_m = str(requested_model or "").strip()
    if req_m:
        if req_m not in ids:
            raise FatalEndpointError(f"model_name_mismatch_case_sensitive:{req_m}_not_in_{','.join(ids)}")
        return req_m
    return ids[0]


def judge_pair_with_tickets(
    *,
    prompt: str,
    item_ticket_prefix: str,
    complete_fn: Callable[[str, Optional[int]], str],
    base_seed: int,
    votes_per_pair: int = VOTES_PER_PAIR,
    max_parse_retries: int = MAX_PARSE_RETRIES_PER_VOTE,
    vote_concurrency: int = 3,
) -> Dict[str, Any]:
    """Run 3 votes with max 1 parse-failure retry/vote, keeping full per-ticket rationale text."""

    def _one_vote(v_idx: int) -> Dict[str, Any]:
        calls = 0
        tech_failures = 0
        parse_failures = 0
        retries = 0
        fatal_error = ""
        attempt = 0
        last_pv = None
        tickets: List[Dict[str, Any]] = []
        while attempt <= max_parse_retries:
            if attempt > 0:
                retries += 1
            calls += 1
            seed = int(base_seed) + v_idx * 1009 + attempt * 9176
            ticket_id = f"{item_ticket_prefix}|v{v_idx}|a{attempt}"
            try:
                raw = str(complete_fn(prompt, seed=seed))
            except FatalEndpointError as exc:
                tech_failures += 1
                fatal_error = str(exc)[:160]
                last_pv = None
                tickets.append({
                    "ticket_id": ticket_id,
                    "v_idx": v_idx,
                    "attempt": attempt,
                    "seed": seed,
                    "parse_ok": False,
                    "valid": False,
                    "label": None,
                    "copy_works": None,
                    "failing_step": "",
                    "reason": f"fatal_endpoint:{fatal_error}",
                    "response_text": "",
                })
                break
            except Exception as exc:
                tech_failures += 1
                last_pv = None
                tickets.append({
                    "ticket_id": ticket_id,
                    "v_idx": v_idx,
                    "attempt": attempt,
                    "seed": seed,
                    "parse_ok": False,
                    "valid": False,
                    "label": None,
                    "copy_works": None,
                    "failing_step": "",
                    "reason": f"tech_failure:{type(exc).__name__}",
                    "response_text": "",
                })
                break
            pv = parse_judge_vote(raw)
            tickets.append({
                "ticket_id": ticket_id,
                "v_idx": v_idx,
                "attempt": attempt,
                "seed": seed,
                "parse_ok": bool(pv.parse_ok),
                "valid": bool(pv.valid),
                "label": pv.label,
                "copy_works": pv.copy_works,
                "failing_step": pv.failing_step,
                "reason": pv.reason,
                "response_text": raw,
            })
            if pv.parse_ok:
                last_pv = pv
                break
            parse_failures += 1
            last_pv = pv
            attempt += 1
        return {
            "v_idx": v_idx,
            "vote": last_pv,
            "tickets": tickets,
            "calls": calls,
            "tech_failures": tech_failures,
            "parse_failures": parse_failures,
            "retries": retries,
            "fatal_error": fatal_error,
        }

    workers = max(1, min(int(vote_concurrency), int(votes_per_pair)))
    if workers > 1 and votes_per_pair > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one_vote, i) for i in range(votes_per_pair)]
            results = sorted((f.result() for f in as_completed(futs)), key=lambda r: r["v_idx"])
    else:
        results = []
        for i in range(votes_per_pair):
            r = _one_vote(i)
            results.append(r)
            if r["fatal_error"]:
                break

    all_tickets = [t for r in results for t in r["tickets"]]
    final_votes = [r["vote"] for r in results if r["vote"] is not None]
    agg = aggregate_votes(final_votes)
    tech_failures = sum(r["tech_failures"] for r in results)
    fatal_errors = [r["fatal_error"] for r in results if r["fatal_error"]]
    if fatal_errors or (tech_failures > 0 and agg["final_label"] is None):
        agg["status"] = "failed"
    return {
        **agg,
        "calls": sum(r["calls"] for r in results),
        "tech_failures": tech_failures,
        "parse_failures": sum(r["parse_failures"] for r in results),
        "retries": sum(r["retries"] for r in results),
        "fatal_error": fatal_errors[0] if fatal_errors else "",
        "vote_tickets": all_tickets,
        "vote_labels": [v.label if v.valid else None for v in final_votes],
        "vote_reasons": [t["reason"] for t in all_tickets],
    }


def _load_old_far_items_readonly(
    *,
    old_train_far_path: Optional[Path],
    old_train_ledger_path: Optional[Path],
    old_train_records_path: Optional[Path],
    exclude_sids: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read-only load of existing qualified old train self-built C/D items (NEVER re-judged!)."""
    meta: Dict[str, Any] = {
        "old_far_source": "",
        "old_far_total_loaded": 0,
        "old_far_excluded_overlap": 0,
        "old_far_dropped_bad_sol": 0,
        "old_far_dropped_bad_origin": 0,
        "old_far_c": 0,
        "old_far_d": 0,
    }
    raw_items: List[Dict[str, Any]] = []
    if old_train_far_path is not None:
        assert_not_test_path(old_train_far_path)
        if not old_train_far_path.exists():
            raise FileNotFoundError(f"old_train_far_missing:{old_train_far_path}")
        meta["old_far_source"] = "j002_train_old_far_self"
        for r in read_jsonl(old_train_far_path):
            raw_items.append({
                "source_id": str(r.get("source_id") or "").strip(),
                "variant_id": str(r.get("variant_id") or "").strip(),
                "origin": str(r.get("origin") or "").strip(),
                "difficulty": str(r.get("difficulty") or "unknown"),
                "difficulty_source": "old_pool_metadata",
                "parent_difficulty": str(r.get("difficulty") or "unknown"),
                "label": str(r.get("judge_label") or "").strip().upper(),
                "example": str(r.get("example") or "").strip(),
                "example_solution": str(r.get("example_solution") or "").strip(),
                "example_answer": "" if r.get("example_answer") is None else str(r.get("example_answer")).strip(),
                "homework": str(r.get("homework") or "").strip(),
                "homework_solution": str(r.get("homework_solution") or "").strip(),
                "homework_answer": "" if r.get("homework_answer") is None else str(r.get("homework_answer")).strip(),
            })
    elif old_train_ledger_path is not None and old_train_records_path is not None:
        assert_not_test_path(old_train_ledger_path)
        assert_not_test_path(old_train_records_path)
        meta["old_far_source"] = "ledger_join_records"
        rec_map: Dict[Tuple[str, str], Mapping[str, Any]] = {}
        for rec in read_jsonl(old_train_records_path):
            k = (str(rec.get("source_id") or "").strip(), str(rec.get("variant_id") or "").strip())
            if k[0] and k[1] and k not in rec_map:
                rec_map[k] = rec
        for row in read_jsonl(old_train_ledger_path):
            if str(row.get("origin") or "") != "self_generated":
                continue
            out = str(row.get("outcome") or "").strip().upper()
            if out not in KEEP_LABELS:
                continue
            if str(row.get("dedup_status") or "") not in ("kept", ""):
                continue
            sid = str(row.get("source_id") or "").strip()
            vid = str(row.get("variant_id") or "").strip()
            rec = rec_map.get((sid, vid))
            if rec is None:
                continue
            raw_items.append({
                "source_id": sid,
                "variant_id": vid,
                "origin": "self_generated",
                "difficulty": str(row.get("difficulty") or "unknown"),
                "difficulty_source": "old_pool_metadata",
                "parent_difficulty": str(row.get("difficulty") or "unknown"),
                "label": out,
                "example": str(rec.get("example") or "").strip(),
                "example_solution": str(rec.get("example_solution") or "").strip(),
                "example_answer": "" if rec.get("example_answer") is None else str(rec.get("example_answer")).strip(),
                "homework": str(rec.get("homework") or "").strip(),
                "homework_solution": str(rec.get("homework_solution") or "").strip(),
                "homework_answer": "" if rec.get("homework_answer") is None else str(rec.get("homework_answer")).strip(),
            })
    else:
        raise ValueError("old_train_far_or_ledger_and_records_required")

    kept: List[Dict[str, Any]] = []
    for it in raw_items:
        sid = it["source_id"]
        vid = it["variant_id"]
        if not sid or not vid:
            raise SecurityBoundaryError("old_far_missing_source_or_variant_id")
        assert_not_test_path(sid)
        if sid in exclude_sids:
            meta["old_far_excluded_overlap"] += 1
            continue
        if it["origin"] != "self_generated":
            meta["old_far_dropped_bad_origin"] += 1
            continue
        if it["label"] not in KEEP_LABELS:
            continue
        if (
            not it["example"]
            or not it["homework"]
            or not it["example_answer"]
            or not it["homework_answer"]
            or is_answer_only_solution(it["example_solution"], it["example_answer"])
            or is_answer_only_solution(it["homework_solution"], it["homework_answer"])
        ):
            meta["old_far_dropped_bad_sol"] += 1
            continue
        if it["label"] == "C":
            meta["old_far_c"] += 1
        elif it["label"] == "D":
            meta["old_far_d"] += 1
        kept.append(it)
    kept.sort(key=lambda x: (x["source_id"], x["variant_id"]))
    meta["old_far_total_loaded"] = len(kept)
    return kept, meta


def _render_new235_table1_markdown(
    *,
    summary: Mapping[str, Any],
    old_meta: Mapping[str, Any],
    old_ledger_dist: Optional[Mapping[str, int]] = None,
) -> str:
    def _cell(n: int) -> str:
        return f"{n}（题少，只看方向）" if 0 < n < 20 else str(n)

    no = summary["new_outcomes"]
    new_tot = int(summary["new_total_records"])
    new_pre = int(no.get("prefilter_dropped", 0))
    new_a = int(no.get("A", 0))
    new_b = int(no.get("B", 0))
    new_c = int(no.get("C", 0))
    new_d = int(no.get("D", 0))
    new_e = int(no.get("E", 0))
    new_nm = int(no.get("no_majority", 0))
    new_fail = int(no.get("failed", 0))
    new_drop_sol = int(no.get("missing_sol_dropped", 0)) + int(no.get("answer_only_dropped", 0))
    new_excl = int(no.get("excluded_overlap_sids", 0)) + int(no.get("excluded_unverified_origin", 0))
    judged_new = int(summary["new_sent_to_judge"])
    near_new = new_pre + new_a + new_b
    far_new = new_c + new_d

    old_line = ""
    if old_ledger_dist:
        op = int(old_ledger_dist.get("prefilter_dropped", 0))
        oa = int(old_ledger_dist.get("A", 0))
        ob = int(old_ledger_dist.get("B", 0))
        oc = int(old_ledger_dist.get("C", 0))
        od = int(old_ledger_dist.get("D", 0))
        oe = int(old_ledger_dist.get("E", 0))
        onm = int(old_ledger_dist.get("no_majority", 0))
        ofail = int(old_ledger_dist.get("failed", 0))
        om = int(old_ledger_dist.get("missing_sol_dropped", 0)) + int(old_ledger_dist.get("answer_only_dropped", 0))
        o_tot = int(old_meta.get("old_ledger_self_total", op + oa + ob + oc + od + oe + onm + om + ofail))
        o_solved = int(old_meta.get("old_ledger_self_solved", o_tot - om))
        o_paper = int(old_meta.get("old_ledger_paper_excluded", 0))
        o_other_excl = int(old_ledger_dist.get("excluded_overlap_sids", 0)) + int(old_ledger_dist.get("excluded_unverified_origin", 0))
        o_excl_str = f"{o_paper}（原论文）" + (f"＋{o_other_excl}" if o_other_excl else "")
        old_line = (
            f"| 训练首批老自建（已锁不重判） | {o_tot}（齐解 {o_solved}） | {op} | {oa} | {ob} | {op+oa+ob} "
            f"| {oc} | {od} | {_cell(oc+od)} | {oe} | {om} | {onm} | {ofail} | {o_excl_str} | {int(summary['old_far_joined'])} |"
        )
    else:
        oc = int(old_meta.get("old_far_c", 0))
        od = int(old_meta.get("old_far_d", 0))
        old_line = (
            f"| 训练首批老合格远作业（只读联接） | {int(summary['old_far_joined'])} | — | — | — | — "
            f"| {oc} | {od} | {_cell(oc+od)} | — | — | — | — | — | {int(summary['old_far_joined'])} |"
        )

    new_line = (
        f"| 训练首批补出新作业（本轮筛） | {new_tot}（送判 {judged_new}） | {new_pre} | {new_a} | {new_b} | {near_new} "
        f"| {new_c} | {new_d} | {_cell(far_new)} | {new_e} | {new_drop_sol} | {new_nm} | {new_fail} | {new_excl} | {_cell(int(summary['new_kept_after_dedup']))} |"
    )

    bd = summary["two_hw_source_breakdown"]
    hist = summary["remaining_cd_per_problem_hist"]
    ge2 = int(summary["two_hw_problems_total"])
    below_note = "（**不足 100 题，如数报出，不扩池、不造题**）" if ge2 < TRAIN_MIN_TWO_HW else ""

    lines = [
        "### 表 1（续）　补出 235 道新作业过锁定 `v1` 裁判与双作业锁定汇总",
        "",
        f"- **裁判口径**：复用已过原双 85 线的锁定 `v1` 提示词快照（原论文 `86/94`、错配 `88/94`）；`temperature=0.6`、`top_p=0.95`、`max_tokens=4096`、关思考、3 票取多数（预筛命中不伪造票）。**未重判任何老作业**。本次经 `/v1/completions`（复刻 J-002 已实测 `19110` 的 Qwen4 关思考模板与停词）调用，等价性边界：协议/模板与 J-002 实测一致，原 `94+94` 校准本身未在 `/v1/completions` 上重跑。",
        f"- **全票一致率（新作业已定档）**：{summary['new_unanimous_rate']:.4f}（`{summary['new_unanimous_count']}/{summary['new_decided_count']}`）。",
        f"- **票数与调用对账**：实投票 `{summary['actual_vote_tickets']}`、有效票 `{summary['valid_vote_count_total']}`、无效 C/D 票 `{summary['invalid_cd_votes_total']}`、解析失败 `{summary['parse_failed_votes_total']}`、重试 `{summary['retries']}`、调用总计（含重试）`{summary['calls']}`、技术失败 `{summary['failures']}`。",
        "",
        "| 批次 | 分母/送判（道） | 规则预筛 | A 换数字 | B 小改 | 近合计 | C 步骤变 | D 换方法 | 远合计 | E 不相关 | 缺解/仅答 | 无多数 | 失败 | 排除 | 去重后合格远 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        old_line,
        new_line,
        "",
        "#### 去重、双题锁定与 J-002 双向验收交接计数",
        "",
        f"- **去重丢掉（同题内 C/D）**：合计 `{summary['dedup_dropped_total']}` 道（`duplicate_variant_id: {summary['dedup_reasons'].get('duplicate_variant_id', 0)}`、`duplicate_normalized_text: {summary['dedup_reasons'].get('duplicate_normalized_text', 0)}`、`prefilter_similar_to_kept: {summary['dedup_reasons'].get('prefilter_similar_to_kept', 0)}`）。",
        f"- **每题合格远作业数分布**（只计联接到的候选例题 `total_eligible_problems={summary['eligible_problems']}`）：" + "、".join(f"{k} 道：{v} 题" for k, v in sorted(hist.items())) + "。",
        f"- **两道齐题数（双向验收交接）**：**{_cell(ge2)} 题**{below_note}，其中：",
        f"  - 老合格作第一道 + 新合格作第二道：**{bd['old_plus_new']}** 题；",
        f"  - 旧不合格时两道新合格：**{bd['new_plus_new']}** 题；",
        f"  - 老合格两道（如有）：**{bd.get('old_plus_old', 0)}** 题。",
        f"- **仅 1 道合格远作业（单列不混双题交接）**：`{summary['single_hw_problems']}` 题。",
        f"- **保留全部不同合格库存（不截断为 2 道）**：`{summary['full_inventory_total_hw']}` 道（覆盖 `{summary['full_inventory_problems']}` 题；恒等核验：`{summary['full_inventory_total_hw']} = 2×{ge2} + {summary['single_hw_problems']} + {summary['extra_inventory_hw']}`，`inventory_balance_ok={summary['inventory_balance_ok']}`）。",
        f"- **训练与开发交集**：`{summary['train_dev_overlap']}`（严核为 0）。",
        (
            f"- **上限 150 封顶名单**：`{summary['capped_150_problems']}` 题（`capped_out_over_150: {summary['capped_out_over_150']}`）。"
            if summary.get("capped_150_written")
            else "- **上限 150 封顶名单**：未生成（不足 100 题，不封顶截取，不扩池、不造题）。"
        ),
        "",
        "> 说明：明细与裁判票号/判据原文仅留服务器本机 `0600` 文件；外部汇总不含原文与题号。",
    ]
    return "\n".join(lines) + "\n"


def run_screen_new235(
    *,
    new_records_path: Path,
    old_train_far_path: Optional[Path],
    old_train_ledger_path: Optional[Path],
    old_train_records_path: Optional[Path],
    calib_lock_path: Path,
    prompt_file_path: Optional[Path],
    exclude_sids: Set[str],
    run_dir: Path,
    complete_fn: Callable[[str, Optional[int]], str],
    t065_ref_path: Optional[Path] = None,
    prompt_version: str = "v1",
    concurrency: int = 8,
    vote_concurrency: int = 3,
    max_wall_seconds: int = NEW235_DEFAULT_WALL_S,
    resume: bool = False,
    allow_mock_calib: bool = False,
    allow_overwrite: bool = False,
    expected_new_count: Optional[int] = None,
    expected_old_c: Optional[int] = None,
    expected_old_d: Optional[int] = None,
    allowed_train_sids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    assert_not_test_path(new_records_path)
    assert_not_test_path(run_dir)
    if not exclude_sids:
        raise SecurityBoundaryError("exclude_sids_cannot_be_empty_for_new235")

    prompt_tpl, calib_lock = _verify_and_load_locked_prompt(
        calib_lock_path,
        prompt_file_path,
        expected_prompt_version=prompt_version,
        allow_mock_calib=allow_mock_calib,
    )
    t065_ref_map = _load_verified_t065_ref_map(t065_ref_path)

    # Read-only load of existing qualified old 55 C/D items (NEVER re-judged!)
    old_far_items, old_meta = _load_old_far_items_readonly(
        old_train_far_path=old_train_far_path,
        old_train_ledger_path=old_train_ledger_path,
        old_train_records_path=old_train_records_path,
        exclude_sids=exclude_sids,
    )
    old_ledger_dist: Optional[Dict[str, int]] = None
    old_ledger_cd_map: Optional[Dict[Tuple[str, str], str]] = None
    old_ledger_train_sids: Optional[Set[str]] = None
    if old_train_ledger_path is not None and old_train_ledger_path.exists():
        c_old: Counter = Counter()
        o_paper_excl = 0
        cd_map: Dict[Tuple[str, str], str] = {}
        t_sids: Set[str] = set()
        for r in read_jsonl(old_train_ledger_path):
            orig_r = str(r.get("origin") or "")
            out_r = str(r.get("outcome") or "").strip()
            sid_r = str(r.get("source_id") or "").strip()
            vid_r = str(r.get("variant_id") or "").strip()
            if orig_r == "self_generated":
                c_old[out_r] += 1
                if sid_r:
                    t_sids.add(sid_r)
                out_up = out_r.upper()
                if out_up in KEEP_LABELS and str(r.get("dedup_status") or "") in ("kept", "") and sid_r not in exclude_sids:
                    if not sid_r or not vid_r:
                        raise SecurityBoundaryError("old_ledger_cd_missing_key")
                    cd_map[(sid_r, vid_r)] = out_up
            elif out_r == "excluded_paper_transfer" or orig_r == "paper_transfer":
                o_paper_excl += 1
        old_ledger_dist = dict(c_old)
        old_ledger_cd_map = cd_map
        old_ledger_train_sids = t_sids
        o_self_tot = sum(old_ledger_dist.values())
        o_miss_ao = int(old_ledger_dist.get("missing_sol_dropped", 0)) + int(old_ledger_dist.get("answer_only_dropped", 0))
        old_meta["old_ledger_self_total"] = o_self_tot
        old_meta["old_ledger_self_solved"] = max(0, o_self_tot - o_miss_ao)
        old_meta["old_ledger_paper_excluded"] = o_paper_excl

    # Strict cross-check: loaded old C/D items MUST match old train ledger keys & C/D labels exactly!
    old_match_ok = True
    if old_ledger_cd_map is not None:
        loaded_cd_map = {(it["source_id"], it["variant_id"]): it["label"] for it in old_far_items}
        if loaded_cd_map != old_ledger_cd_map:
            missing_in_far = len(set(old_ledger_cd_map) - set(loaded_cd_map))
            extra_in_far = len(set(loaded_cd_map) - set(old_ledger_cd_map))
            label_diff = sum(1 for k in (set(loaded_cd_map) & set(old_ledger_cd_map)) if loaded_cd_map[k] != old_ledger_cd_map[k])
            raise SecurityBoundaryError(f"old_far_ledger_mismatch:miss={missing_in_far},extra={extra_in_far},label_diff={label_diff}")
    if expected_old_c is not None and int(old_meta["old_far_c"]) != int(expected_old_c):
        raise SecurityBoundaryError(f"old_far_c_mismatch:{old_meta['old_far_c']}!={expected_old_c}")
    if expected_old_d is not None and int(old_meta["old_far_d"]) != int(expected_old_d):
        raise SecurityBoundaryError(f"old_far_d_mismatch:{old_meta['old_far_d']}!={expected_old_d}")

    # Load new 235 verified records
    new_records = read_jsonl(new_records_path)
    seen_new_keys: Set[Tuple[str, str]] = set()
    effective_allowed_train = allowed_train_sids if allowed_train_sids is not None else old_ledger_train_sids
    for idx, rec in enumerate(new_records):
        sid = str(rec.get("source_id") or "").strip()
        vid = str(rec.get("variant_id") or "").strip()
        if not sid or not vid:
            raise SecurityBoundaryError(f"new_record_missing_id_at_row:{idx}")
        assert_not_test_path(sid)
        if (sid, vid) in seen_new_keys:
            raise SecurityBoundaryError(f"new_records_duplicate_key:{sid}|{vid}")
        if effective_allowed_train is not None and sid not in effective_allowed_train:
            raise SecurityBoundaryError(f"new_record_outside_allowed_train_pool_at_row:{idx}")
        seen_new_keys.add((sid, vid))
    new_count_ok = (expected_new_count is None) or (len(new_records) == int(expected_new_count) and len(seen_new_keys) == int(expected_new_count))
    if not new_count_ok:
        raise SecurityBoundaryError(f"new_records_count_mismatch:{len(new_records)}!={expected_new_count}")
    train_pool_ok = True

    # Prepare fresh run_dir or resume
    ckpt_path = run_dir / "screen_new235_checkpoint.jsonl"
    meta_path = run_dir / "screen_new235_meta.json"
    run_batch_id = uuid.uuid4().hex[:16]
    run_meta = {
        "run_batch_id": run_batch_id,
        "prompt_version": str(prompt_version),
        "new_records_count": len(new_records),
        "old_far_loaded": len(old_far_items),
        "calib_author_ab": int(calib_lock.get("author_ab", 0)),
        "calib_mismatch_e": int(calib_lock.get("mismatch_e", 0)),
        "is_mock": bool(allow_mock_calib),
    }
    done_by_key: Dict[str, Dict[str, Any]] = {}
    if run_dir.exists() and any(run_dir.iterdir()):
        if not resume:
            raise FileExistsError(f"run_dir_not_fresh:{run_dir}")
        if not meta_path.exists():
            raise SecurityBoundaryError("resume_meta_missing")
        old_meta_f = json.loads(meta_path.read_text(encoding="utf-8"))
        for mk in ("prompt_version", "is_mock"):
            if old_meta_f.get(mk) != run_meta.get(mk):
                raise SecurityBoundaryError(f"resume_meta_mismatch:{mk}")
        if old_meta_f.get("run_batch_id"):
            run_batch_id = str(old_meta_f["run_batch_id"])
            run_meta["run_batch_id"] = run_batch_id
        if ckpt_path.exists():
            for crow in read_jsonl(ckpt_path):
                ck = str(crow.get("item_key") or "").strip()
                if ck:
                    done_by_key[ck] = crow
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(run_dir), 0o700)
        write_json_0600(meta_path, run_meta, allow_overwrite=allow_overwrite)

    t_start = time.monotonic()
    ckpt_lock = threading.Lock()
    pending: List[Tuple[int, Mapping[str, Any], str]] = []
    new_decisions_by_key: Dict[str, Dict[str, Any]] = {}
    new_records_by_key: Dict[Tuple[str, str], Mapping[str, Any]] = {}

    for idx, rec in enumerate(new_records):
        sid = str(rec["source_id"]).strip()
        vid = str(rec["variant_id"]).strip()
        new_records_by_key[(sid, vid)] = rec
        ikey = f"new|{sid}|{vid}"
        if ikey in done_by_key:
            d = dict(done_by_key[ikey])
            # Always re-check exclusions on resume!
            if sid in exclude_sids:
                d["outcome"] = "excluded_overlap_sids"
                d["transfer_group"] = "other"
                d["unanimous"] = False
            new_decisions_by_key[ikey] = d
            continue
        pending.append((idx, rec, ikey))

    def _process_one(item: Tuple[int, Mapping[str, Any], str]) -> Dict[str, Any]:
        idx, rec, ikey = item
        sid = str(rec["source_id"]).strip()
        vid = str(rec["variant_id"]).strip()
        orig = classify_origin(rec, sid=sid)
        diff = str(rec.get("difficulty") or "unmeasured")
        diff_src = str(rec.get("difficulty_source") or ("new_hw_unmeasured" if orig == "supplement_self_generated" else "unknown"))
        parent_diff = str(rec.get("parent_difficulty") or "unknown")
        ex_text = str(rec.get("example") or "").strip()
        ex_sol = str(rec.get("example_solution") or "").strip()
        ex_ans = "" if rec.get("example_answer") is None else str(rec.get("example_answer")).strip()
        hw_text = str(rec.get("homework") or "").strip()
        hw_sol = str(rec.get("homework_solution") or "").strip()
        hw_ans = "" if rec.get("homework_answer") is None else str(rec.get("homework_answer")).strip()

        def _save(row: Dict[str, Any]) -> Dict[str, Any]:
            with ckpt_lock:
                append_jsonl_0600(ckpt_path, row)
            return row

        base = {
            "run_batch_id": run_batch_id,
            "item_key": ikey,
            "source_id": sid,
            "variant_id": vid,
            "origin": orig,
            "difficulty": diff,
            "difficulty_source": diff_src,
            "parent_difficulty": parent_diff,
            "is_old_reused": False,
            "judge_prompt_version": "",
            "prefilter_hit": False,
            "prefilter_inter": 0,
            "prefilter_union": 0,
            "prefilter_jaccard": 0.0,
            "vote_tickets": [],
            "vote_labels": [],
            "vote_counts": {},
            "valid_vote_count": 0,
            "invalid_cd_votes": 0,
            "parse_failed_votes": 0,
            "unanimous": False,
            "sent_to_judge": False,
            "calls": 0,
            "tech_failures": 0,
            "parse_failures": 0,
            "retries": 0,
            "fatal_error": "",
        }

        if sid in exclude_sids:
            return _save({**base, "outcome": "excluded_overlap_sids", "transfer_group": "other"})
        if orig != "supplement_self_generated":
            return _save({**base, "outcome": "excluded_unverified_origin", "transfer_group": "other"})
        if not ex_text or not hw_text or not ex_sol or not hw_sol:
            return _save({**base, "outcome": "missing_sol_dropped", "transfer_group": "other"})
        if is_answer_only_solution(ex_sol, ex_ans) or is_answer_only_solution(hw_sol, hw_ans):
            return _save({**base, "outcome": "answer_only_dropped", "transfer_group": "other"})

        # Exact digit-placeholder 5-gram Jaccard >= 0.8 prefilter (NO fake votes!)
        pre = check_prefilter_similar(ex_text, hw_text)
        if pre["prefilter_hit"]:
            return _save({
                **base,
                "outcome": "prefilter_dropped",
                "transfer_group": "near",
                "prefilter_hit": True,
                "prefilter_inter": int(pre["inter"]),
                "prefilter_union": int(pre["union"]),
                "prefilter_jaccard": float(pre["jaccard"]),
            })

        # Strictly blinded 4-field judge prompt
        prompt = build_judge_prompt(
            example=ex_text,
            example_solution=ex_sol,
            homework=hw_text,
            homework_solution=hw_sol,
            prompt_template=prompt_tpl,
        )
        # Verify no forbidden score keys accidentally crept in
        assert_no_score_keys_in_judge_payload({"prompt": prompt})

        res = judge_pair_with_tickets(
            prompt=prompt,
            item_ticket_prefix=f"{run_batch_id}|{sid}|{vid}",
            complete_fn=complete_fn,
            base_seed=100 + idx * 17,
            votes_per_pair=VOTES_PER_PAIR,
            max_parse_retries=MAX_PARSE_RETRIES_PER_VOTE,
            vote_concurrency=vote_concurrency,
        )
        label = res.get("final_label")
        if res.get("fatal_error"):
            outcome = "failed"
            tgroup = "other"
        elif label in LABELS:
            outcome = str(label)
            tgroup = "near" if outcome in NEAR_LABELS else ("far" if outcome in FAR_LABELS else "other")
        else:
            outcome = "failed" if str(res.get("status") or "") == "failed" else "no_majority"
            tgroup = "other"

        return _save({
            **base,
            "outcome": outcome,
            "transfer_group": tgroup,
            "judge_prompt_version": str(prompt_version),
            "prefilter_inter": int(pre["inter"]),
            "prefilter_union": int(pre["union"]),
            "prefilter_jaccard": float(pre["jaccard"]),
            "vote_tickets": res["vote_tickets"],
            "vote_labels": res["vote_labels"],
            "vote_counts": res["vote_counts"],
            "valid_vote_count": int(res["valid_vote_count"]),
            "invalid_cd_votes": int(res["invalid_cd_votes"]),
            "parse_failed_votes": int(res["parse_failed_votes"]),
            "unanimous": bool(res["unanimous"]),
            "sent_to_judge": True,
            "calls": int(res["calls"]),
            "tech_failures": int(res["tech_failures"]),
            "parse_failures": int(res["parse_failures"]),
            "retries": int(res["retries"]),
            "fatal_error": str(res.get("fatal_error") or ""),
        })

    partial = False
    fatal_stop_error = ""
    workers = max(1, int(concurrency))
    wave_size = max(1, workers * 2)
    for start in range(0, len(pending), wave_size):
        if fatal_stop_error:
            partial = True
            break
        if (time.monotonic() - t_start) > max_wall_seconds:
            partial = True
            break
        wave = pending[start : start + wave_size]
        if workers == 1:
            for it in wave:
                row = _process_one(it)
                new_decisions_by_key[row["item_key"]] = row
                if row.get("fatal_error"):
                    fatal_stop_error = str(row["fatal_error"])
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_process_one, it) for it in wave]
                for f in as_completed(futs):
                    row = f.result()
                    new_decisions_by_key[row["item_key"]] = row
                    if row.get("fatal_error") and not fatal_stop_error:
                        fatal_stop_error = str(row["fatal_error"])
                        partial = True

    ordered_new_decisions = [
        new_decisions_by_key[f"new|{str(r['source_id']).strip()}|{str(r['variant_id']).strip()}"]
        for r in new_records
        if f"new|{str(r['source_id']).strip()}|{str(r['variant_id']).strip()}" in new_decisions_by_key
    ]

    # Build combined per-problem candidate list (OLD qualified C/D FIRST -> slot 1 priority!)
    old_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for oit in old_far_items:
        old_by_sid[oit["source_id"]].append(oit)
    new_cd_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for nd in ordered_new_decisions:
        if nd["outcome"] in KEEP_LABELS:
            rec = new_records_by_key[(nd["source_id"], nd["variant_id"])]
            new_cd_by_sid[nd["source_id"]].append({
                "source_id": nd["source_id"],
                "variant_id": nd["variant_id"],
                "origin": nd["origin"],
                "difficulty": nd["difficulty"],
                "difficulty_source": nd["difficulty_source"],
                "parent_difficulty": nd["parent_difficulty"],
                "label": nd["outcome"],
                "example": str(rec.get("example") or "").strip(),
                "example_solution": str(rec.get("example_solution") or "").strip(),
                "example_answer": "" if rec.get("example_answer") is None else str(rec.get("example_answer")).strip(),
                "homework": str(rec.get("homework") or "").strip(),
                "homework_solution": str(rec.get("homework_solution") or "").strip(),
                "homework_answer": "" if rec.get("homework_answer") is None else str(rec.get("homework_answer")).strip(),
                "is_old_reused": False,
                "decision_ref": nd,
            })

    all_candidate_sids = sorted(set(old_by_sid) | {nd["source_id"] for nd in ordered_new_decisions if nd["source_id"] not in exclude_sids})
    dedup_reasons: Counter = Counter()
    kept_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    audit_rows: List[Dict[str, Any]] = []
    # Map decision key -> dedup & slot status for ledger update
    new_dedup_map: Dict[str, Dict[str, str]] = {}

    for sid in all_candidate_sids:
        seen_vids: Set[str] = set()
        seen_norms: Dict[str, str] = {}
        kept_texts: List[Tuple[str, str]] = []  # (vid, raw_hw_text)
        kept_list: List[Dict[str, Any]] = []

        # Strictly old qualified first (slot 1 priority!), then new sorted by variant_id (no student scores!)
        cands: List[Dict[str, Any]] = []
        for oit in sorted(old_by_sid.get(sid, []), key=lambda x: x["variant_id"]):
            cands.append({**oit, "is_old_reused": True, "decision_ref": None})
        for nit in sorted(new_cd_by_sid.get(sid, []), key=lambda x: x["variant_id"]):
            cands.append(nit)

        for cand in cands:
            vid = cand["variant_id"]
            norm_hw = normalize_t023_text(cand["homework"])
            dup_reason = ""
            dup_of = ""
            if vid in seen_vids:
                dup_reason = "duplicate_variant_id"
                dup_of = vid
            elif norm_hw and norm_hw in seen_norms:
                dup_reason = "duplicate_normalized_text"
                dup_of = seen_norms[norm_hw]
            else:
                for prev_vid, prev_raw in kept_texts:
                    if check_prefilter_similar(prev_raw, cand["homework"])["prefilter_hit"]:
                        dup_reason = "prefilter_similar_to_kept"
                        dup_of = prev_vid
                        break

            if dup_reason:
                dedup_reasons[dup_reason] += 1
                if not cand["is_old_reused"]:
                    new_dedup_map[cand["decision_ref"]["item_key"]] = {
                        "dedup_status": "duplicate_dropped",
                        "duplicate_reason": dup_reason,
                        "duplicate_of": dup_of,
                        "slot_role": "",
                    }
                audit_rows.append({
                    "run_batch_id": run_batch_id,
                    "source_id": sid,
                    "variant_id": vid,
                    "origin": cand["origin"],
                    "is_old_reused": cand["is_old_reused"],
                    "label": cand["label"],
                    "dedup_status": "duplicate_dropped",
                    "duplicate_reason": dup_reason,
                    "duplicate_of": dup_of,
                    "slot_role": "",
                })
                continue

            seen_vids.add(vid)
            if norm_hw:
                seen_norms[norm_hw] = vid
            kept_texts.append((vid, cand["homework"]))
            kept_list.append(cand)

        kept_by_sid[sid] = kept_list
        for k_idx, cand in enumerate(kept_list):
            if len(kept_list) >= 2:
                slot_role = "main_exam_1" if k_idx == 0 else ("main_exam_2" if k_idx == 1 else "extra_qualified_inventory")
            else:
                slot_role = "single_hw_only"
            cand["slot_role"] = slot_role
            if not cand["is_old_reused"]:
                new_dedup_map[cand["decision_ref"]["item_key"]] = {
                    "dedup_status": "kept",
                    "duplicate_reason": "",
                    "duplicate_of": "",
                    "slot_role": slot_role,
                }
            audit_rows.append({
                "run_batch_id": run_batch_id,
                "source_id": sid,
                "variant_id": cand["variant_id"],
                "origin": cand["origin"],
                "is_old_reused": cand["is_old_reused"],
                "label": cand["label"],
                "dedup_status": "kept",
                "duplicate_reason": "",
                "duplicate_of": "",
                "slot_role": slot_role,
            })

    # Annotate all 235 new ledger rows with dedup_status & slot_role (prefilter/non-CD get na)
    for nd in ordered_new_decisions:
        info = new_dedup_map.get(nd["item_key"])
        if info is not None:
            nd.update(info)
        else:
            nd["dedup_status"] = "excluded" if nd["outcome"].startswith("excluded_") else "na"
            nd["duplicate_reason"] = ""
            nd["duplicate_of"] = ""
            nd["slot_role"] = ""

    # Build full inventory, two-hw handoff, single-hw list, and capped-150 list
    full_inv_rows: List[Dict[str, Any]] = []
    two_hw_rows: List[Dict[str, Any]] = []
    single_hw_rows: List[Dict[str, Any]] = []
    bd_old_old = 0
    bd_old_new = 0
    bd_new_new = 0
    hist: Counter = Counter()
    extra_inv_hw = 0
    new_kept_after_dedup = 0

    for sid in all_candidate_sids:
        kl = kept_by_sid[sid]
        hist[len(kl)] += 1
        for cand in kl:
            if not cand["is_old_reused"]:
                new_kept_after_dedup += 1
            if cand["slot_role"] == "extra_qualified_inventory":
                extra_inv_hw += 1
            full_inv_rows.append({
                "run_batch_id": run_batch_id,
                "source_id": sid,
                "split": "train",
                "variant_id": cand["variant_id"],
                "origin": cand["origin"],
                "is_old_reused": cand["is_old_reused"],
                "grade_label": cand["label"],
                "slot_role": cand["slot_role"],
                "difficulty": cand["difficulty"],
                "difficulty_source": cand["difficulty_source"],
                "parent_difficulty": cand["parent_difficulty"],
                "example": cand["example"],
                "example_solution": cand["example_solution"],
                "example_answer": cand["example_answer"],
                "homework": cand["homework"],
                "homework_solution": cand["homework_solution"],
                "homework_answer": cand["homework_answer"],
            })

        if not kl:
            continue
        first = kl[0]
        hw_objs: List[Dict[str, Any]] = []
        for cand in kl:
            hw_objs.append({
                "homework_id": cand["variant_id"],
                "problem": cand["homework"],
                "solution": cand["homework_solution"],
                "answer": cand["homework_answer"],
                "grade_label": cand["label"],
                "source_type": "self_built",
                "origin": cand["origin"],
                "is_old_reused": cand["is_old_reused"],
                "slot_role": cand["slot_role"],
                "difficulty": cand["difficulty"],
                "difficulty_source": cand["difficulty_source"],
                "parent_difficulty": cand["parent_difficulty"],
            })
        ex_row: Dict[str, Any] = {
            "run_batch_id": run_batch_id,
            "source_id": sid,
            "split": "train",
            "source_problem": first["example"],
            "source_answer": first["example_answer"],
            "source_solution": first["example_solution"],
            "homeworks": hw_objs,
        }
        ref_val = t065_ref_map.get(sid)
        if ref_val:
            ex_row["ref_solution"] = ref_val
            ex_row["ref_solution_verified"] = True
            ex_row["ref_solution_source"] = "t065_reused"
        if len(kl) >= 2:
            s1_orig = kl[0]["origin"]
            s2_orig = kl[1]["origin"]
            ex_row["main_exam_1_id"] = kl[0]["variant_id"]
            ex_row["main_exam_2_id"] = kl[1]["variant_id"]
            ex_row["main_exam_order"] = [kl[0]["variant_id"], kl[1]["variant_id"]]
            ex_row["main_exam_origins"] = [s1_orig, s2_orig]
            ex_row["has_old_slot1"] = bool(kl[0]["is_old_reused"])
            if kl[0]["is_old_reused"] and kl[1]["is_old_reused"]:
                bd_old_old += 1
            elif kl[0]["is_old_reused"]:
                bd_old_new += 1
            else:
                bd_new_new += 1
            two_hw_rows.append(ex_row)
        else:
            single_hw_rows.append(ex_row)

    # Hard train-dev overlap assertion across EVERY exported problem
    exported_sids = {r["source_id"] for r in two_hw_rows + single_hw_rows + full_inv_rows}
    overlap = len(exported_sids & exclude_sids)
    if overlap != 0:
        raise SecurityBoundaryError(f"train_dev_overlap_detected:{overlap}")

    # Deterministic cap-150 view (only written when >= 100 two-hw problems qualify; NO student scores!)
    capped_rows = sorted(
        two_hw_rows,
        key=lambda r: (0 if r.get("has_old_slot1") else 1, 0 if r.get("ref_solution_source") == "t065_reused" else 1, r["source_id"]),
    )
    capped_out = max(0, len(capped_rows) - TRAIN_TARGET_CAP)
    capped_150 = capped_rows[:TRAIN_TARGET_CAP]
    capped_150_written = len(two_hw_rows) >= TRAIN_MIN_TWO_HW

    # Outcomes & reconciliation for new 235
    new_outcomes: Counter = Counter(str(d["outcome"]) for d in ordered_new_decisions)
    new_decided = sum(1 for d in ordered_new_decisions if d["outcome"] in LABELS)
    new_unanimous = sum(1 for d in ordered_new_decisions if d["outcome"] in LABELS and d.get("unanimous"))
    new_sent = sum(1 for d in ordered_new_decisions if d.get("sent_to_judge"))
    total_calls = sum(int(d.get("calls") or 0) for d in ordered_new_decisions)
    total_failures = sum(int(d.get("tech_failures") or 0) for d in ordered_new_decisions)
    total_parse_fail = sum(int(d.get("parse_failures") or 0) for d in ordered_new_decisions)
    total_retries = sum(int(d.get("retries") or 0) for d in ordered_new_decisions)
    actual_vote_tickets = sum(len(d.get("vote_tickets") or []) for d in ordered_new_decisions)
    valid_vote_count_total = sum(int(d.get("valid_vote_count") or 0) for d in ordered_new_decisions)
    invalid_cd_votes_total = sum(int(d.get("invalid_cd_votes") or 0) for d in ordered_new_decisions)
    parse_failed_votes_total = sum(int(d.get("parse_failed_votes") or 0) for d in ordered_new_decisions)
    inv_balance_ok = (len(full_inv_rows) == 2 * len(two_hw_rows) + len(single_hw_rows) + extra_inv_hw)
    if not inv_balance_ok:
        raise RuntimeError(f"inventory_balance_failed:{len(full_inv_rows)}!=2*{len(two_hw_rows)}+{len(single_hw_rows)}+{extra_inv_hw}")

    reconciled_sum = sum(int(v) for v in new_outcomes.values())
    reconcile_ok = (
        (len(ordered_new_decisions) == len(new_records))
        and (reconciled_sum == len(ordered_new_decisions))
        and (actual_vote_tickets == total_calls)
        and not partial
    )
    below_100 = len(two_hw_rows) < TRAIN_MIN_TWO_HW
    if fatal_stop_error:
        status = "T092_NEW235_ABORTED_FATAL_ENDPOINT"
        rc = 1
    elif partial:
        status = "T092_NEW235_PARTIAL_BUDGET"
        rc = 2
    elif total_failures > 0 and int(new_outcomes.get("failed", 0)) > 0:
        status = "T092_NEW235_DONE_WITH_FAILURES"
        rc = 1
    elif below_100:
        status = "T092_NEW235_DONE_BELOW_100_WITH_VOTE_ERR" if total_failures > 0 else "T092_NEW235_DONE_BELOW_100"
        rc = 0
    else:
        status = "T092_NEW235_DONE_READY_WITH_VOTE_ERR" if total_failures > 0 else "T092_NEW235_DONE_READY"
        rc = 0

    formal_handoff_written = bool(
        rc == 0
        and reconcile_ok
        and not partial
        and not fatal_stop_error
        and overlap == 0
        and int(new_outcomes.get("failed", 0)) == 0
        and new_count_ok
        and old_match_ok
        and train_pool_ok
        and inv_balance_ok
    )

    summary: Dict[str, Any] = {
        "status": status,
        "rc": rc,
        "calls": total_calls,
        "failures": total_failures,
        "actual_vote_tickets": actual_vote_tickets,
        "valid_vote_count_total": valid_vote_count_total,
        "invalid_cd_votes_total": invalid_cd_votes_total,
        "parse_failed_votes_total": parse_failed_votes_total,
        "parse_failures": total_parse_fail,
        "retries": total_retries,
        "run_batch_id": run_batch_id,
        "prompt_version": str(prompt_version),
        "partial": partial,
        "fatal_stop": bool(fatal_stop_error),
        "api_endpoint": "/v1/completions",
        "seed_formula": "100+17*idx+1009*vote_idx+9176*attempt",
        "reconcile_ok": reconcile_ok,
        "formal_handoff_written": formal_handoff_written,
        "inventory_balance_ok": inv_balance_ok,
        "old_ledger_match_ok": old_match_ok,
        "train_pool_ok": train_pool_ok,
        "new_total_records": len(new_records),
        "new_processed_records": len(ordered_new_decisions),
        "new_sent_to_judge": new_sent,
        "new_outcomes": {k: int(new_outcomes.get(k, 0)) for k in sorted(set(new_outcomes) | {"prefilter_dropped", "A", "B", "C", "D", "E", "no_majority", "failed", "missing_sol_dropped", "answer_only_dropped", "excluded_overlap_sids", "excluded_unverified_origin"})},
        "new_decided_count": new_decided,
        "new_unanimous_count": new_unanimous,
        "new_unanimous_rate": round(new_unanimous / new_decided, 6) if new_decided else 0.0,
        "old_far_joined": len(old_far_items),
        "old_far_c": int(old_meta["old_far_c"]),
        "old_far_d": int(old_meta["old_far_d"]),
        "old_far_excluded_overlap": int(old_meta["old_far_excluded_overlap"]),
        "old_far_dropped_bad_sol": int(old_meta["old_far_dropped_bad_sol"]),
        "dedup_dropped_total": int(sum(dedup_reasons.values())),
        "dedup_reasons": {k: int(v) for k, v in sorted(dedup_reasons.items())},
        "new_kept_after_dedup": new_kept_after_dedup,
        "eligible_problems": len(all_candidate_sids),
        "remaining_cd_per_problem_hist": {str(k): int(v) for k, v in sorted(hist.items())},
        "two_hw_problems_total": len(two_hw_rows),
        "two_hw_below_100": below_100,
        "two_hw_source_breakdown": {"old_plus_new": bd_old_new, "new_plus_new": bd_new_new, "old_plus_old": bd_old_old},
        "has_nonfatal_vote_failures": bool(total_failures > 0 and int(new_outcomes.get("failed", 0)) == 0),
        "single_hw_problems": len(single_hw_rows),
        "full_inventory_problems": len({r["source_id"] for r in full_inv_rows}),
        "full_inventory_total_hw": len(full_inv_rows),
        "extra_inventory_hw": extra_inv_hw,
        "capped_150_problems": len(capped_150),
        "capped_150_written": bool(formal_handoff_written and capped_150_written),
        "capped_out_over_150": capped_out,
        "train_dev_overlap": overlap,
    }
    assert_no_text_leak_in_summary(summary)

    # Write outputs: partial/failed/interrupted runs emit ONLY diagnostic summary (NO formal files!)
    ow = True if resume else allow_overwrite
    if not formal_handoff_written:
        write_json_0600(run_dir / "new235_diag_summary.json", summary, allow_overwrite=ow)
        return summary

    write_jsonl_0600(run_dir / "screen_new235_per_item_ledger.jsonl", ordered_new_decisions, allow_overwrite=ow)
    write_jsonl_0600(run_dir / "combined_per_item_audit_server_only.jsonl", audit_rows, allow_overwrite=ow)
    write_jsonl_0600(run_dir / "full_qualified_inventory.jsonl", full_inv_rows, allow_overwrite=ow)
    write_jsonl_0600(run_dir / "j002_train_two_hw_handoff.jsonl", two_hw_rows, allow_overwrite=ow)
    if capped_150_written:
        write_jsonl_0600(run_dir / "j002_train_two_hw_capped150.jsonl", capped_150, allow_overwrite=ow)
    write_jsonl_0600(run_dir / "j002_train_single_hw_only.jsonl", single_hw_rows, allow_overwrite=ow)
    write_json_0600(run_dir / "new235_summary.json", summary, allow_overwrite=ow)

    t1_md = _render_new235_table1_markdown(summary=summary, old_meta=old_meta, old_ledger_dist=old_ledger_dist)
    t1_path = run_dir / "new235_table1_zh.md"
    if t1_path.exists() and not ow:
        raise FileExistsError(f"table1_exists:{t1_path}")
    t1_path.write_text(t1_md, encoding="utf-8")
    os.chmod(str(t1_path), 0o600)

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="t092_screen_new235", description="Screen 235 verified new homework items against running Qwen4 19110 service")
    ap.add_argument("--new-records", required=True)
    ap.add_argument("--old-train-far", default=None)
    ap.add_argument("--old-train-ledger", default=None)
    ap.add_argument("--old-train-records", default=None)
    ap.add_argument("--calib-lock", required=True)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--exclude-sids", required=True)
    ap.add_argument("--t065-ref-solutions", default=None)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--vllm-url", default="http://127.0.0.1:19110")
    ap.add_argument("--model", default="")
    ap.add_argument("--mock-mode", default=None)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--vote-concurrency", type=int, default=3)
    ap.add_argument("--max-wall-seconds", type=int, default=NEW235_DEFAULT_WALL_S)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-mock-calib", action="store_true")
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--expected-new-count", type=int, default=None)
    ap.add_argument("--expected-old-c", type=int, default=None)
    ap.add_argument("--expected-old-d", type=int, default=None)
    ap.add_argument("--allowed-train-sids", default=None)
    args = ap.parse_args(argv)

    try:
        excl = _load_id_union(args.exclude_sids, required=True)
        allowed_train = _load_id_union(args.allowed_train_sids, required=False) if args.allowed_train_sids else None
        if args.mock_mode:
            def _mock_complete(prompt: str, *, seed: Optional[int] = None) -> str:
                if "MOCK_D" in prompt:
                    return '1. Diff method.\n{"label":"D","failing_step":"method does not apply","copy_works":false}'
                if "MOCK_C" in prompt:
                    return '1. New step.\n{"label":"C","failing_step":"must set up new ratio","copy_works":false}'
                if "MOCK_B" in prompt:
                    return '1. Minor edit.\n{"label":"B","failing_step":"","copy_works":true}'
                if "MOCK_E" in prompt:
                    return '1. Unrelated.\n{"label":"E","failing_step":"different concept","copy_works":false}'
                if "MOCK_SPLIT_3" in prompt:
                    pick = ("A", "C", "E")[(int(seed or 0) // 1009) % 3]
                    fs = "new step" if pick == "C" else ("diff" if pick == "E" else "")
                    cw = pick == "A"
                    return f'1. Split.\n{{"label":"{pick}","failing_step":"{fs}","copy_works":{str(cw).lower()}}}'
                if "MOCK_INVALID_C" in prompt:
                    return '1. Bad C.\n{"label":"C","failing_step":"","copy_works":true}'
                return '1. Swap.\n{"label":"A","failing_step":"","copy_works":true}'
            complete_fn: Callable[[str, Optional[int]], str] = _mock_complete
        else:
            model_name = _discover_served_model(args.vllm_url, requested_model=str(args.model or "").strip())
            client = VLLMCompletionsClient(
                args.vllm_url,
                model=model_name,
                temperature=DEFAULT_TEMPERATURE,
                top_p=DEFAULT_TOP_P,
                max_tokens=MAX_TOKENS,
                enable_thinking=False,
                stop=QWEN4_STOP_TOKENS,
            )
            complete_fn = client.complete

        res = run_screen_new235(
            new_records_path=Path(args.new_records),
            old_train_far_path=Path(args.old_train_far) if args.old_train_far else None,
            old_train_ledger_path=Path(args.old_train_ledger) if args.old_train_ledger else None,
            old_train_records_path=Path(args.old_train_records) if args.old_train_records else None,
            calib_lock_path=Path(args.calib_lock),
            prompt_file_path=Path(args.prompt_file) if args.prompt_file else None,
            exclude_sids=excl,
            run_dir=Path(args.run_dir),
            complete_fn=complete_fn,
            t065_ref_path=Path(args.t065_ref_solutions) if args.t065_ref_solutions else None,
            prompt_version=str(args.prompt_version),
            concurrency=max(1, int(args.concurrency)),
            vote_concurrency=max(1, min(3, int(args.vote_concurrency))),
            max_wall_seconds=int(args.max_wall_seconds),
            resume=bool(args.resume),
            allow_mock_calib=bool(args.allow_mock_calib),
            allow_overwrite=bool(args.allow_overwrite),
            expected_new_count=args.expected_new_count,
            expected_old_c=args.expected_old_c,
            expected_old_d=args.expected_old_d,
            allowed_train_sids=allowed_train,
        )
        print(format_machine_summary(res))
        return int(res["rc"])
    except FatalEndpointError as exc:
        print(format_machine_summary({"status": "T092_NEW235_FATAL_ENDPOINT", "rc": 1, "calls": 0, "failures": 1, "reason": str(exc)[:180]}))
        return 1
    except SecurityBoundaryError as exc:
        print(format_machine_summary({"status": "T092_NEW235_SECURITY_BLOCKED", "rc": 4, "calls": 0, "failures": 1, "reason": str(exc)}))
        return 4
    except Exception as exc:
        print(format_machine_summary({"status": "T092_NEW235_ERROR", "rc": 5, "calls": 0, "failures": 1, "error_type": type(exc).__name__, "reason": str(exc)[:160]}))
        return 5


if __name__ == "__main__":
    sys.exit(main())
