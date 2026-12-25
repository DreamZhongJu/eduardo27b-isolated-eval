"""T-084 Stage 1 deterministic 1,080-group pool sampler and real vLLM HTTP transports.

- Pool ordering (单题实测口径.md):
  1,080 unique source_ids with >=1 paper_transfer variant sorted by source_id string ascending,
  shuffled ONCE with random.Random(20261225).shuffle, frozen manifest SHA-256 recorded.
- Teacher HTTP transport:
  Sends raw prompt_ids via vLLM /v1/completions with return_token_ids=True, skip_special_tokens=False,
  temperature=1.15, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=min(662, 10240-len(prompt_ids)).
  Returns raw token_ids verbatim (preserving trailing <|im_end|> without text re-encoding).
- Student & Judge HTTP transports:
  Standard OpenAI /v1/chat/completions with NO extra sampling parameters added.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .v4_runner import SingleVariantSpec, select_single_author_variant

POOL_SHUFFLE_SEED = 20261225
DEFAULT_POOL_IDS_REL = "runs/t061_graph_rl_v1/pool/pool_ids.jsonl"
DEFAULT_T023_MEASURED_REL = "runs/t023_stage2_20261125_163319/routeA_stage2_measured.jsonl"


@dataclass(frozen=True)
class PoolProblemRecord:
    """One frozen single-author training problem ready for 16-lesson collection."""

    source_id: str
    problem: str
    answer: str
    pre_solve_rate_original: float
    variant: SingleVariantSpec

    def manifest_entry(self) -> dict[str, Any]:
        """IDs & numbers ONLY (zero raw problem/answer text)."""
        return {
            "source_id": self.source_id,
            "variant_id": self.variant.variant_id,
            "origin": self.variant.origin,
            "pre_correct": self.variant.pre_correct,
            "pre_denom": self.variant.pre_denom,
            "pre_solve_rate": self.variant.pre_solve_rate,
        }


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_author_single_pool(
    base_dir: Path,
    *,
    pool_ids_path: Path | None = None,
    t023_path: Path | None = None,
    seed: int = POOL_SHUFFLE_SEED,
    expected_author_single: int | None = 1080,
) -> tuple[list[PoolProblemRecord], dict[str, Any]]:
    """Load, filter, sort by source_id asc, and deterministically shuffle the author-single pool."""
    base_dir = Path(base_dir)
    p_ids = Path(pool_ids_path) if pool_ids_path is not None else (base_dir / DEFAULT_POOL_IDS_REL)
    p_t023 = Path(t023_path) if t023_path is not None else (base_dir / DEFAULT_T023_MEASURED_REL)

    if not p_ids.is_file():
        raise FileNotFoundError(f"Missing pool_ids.jsonl: {p_ids}")
    if not p_t023.is_file():
        raise FileNotFoundError(f"Missing T-023 routeA_stage2_measured.jsonl: {p_t023}")

    whitelist: set[str] = set()
    for ln in p_ids.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        sid = obj.get("source_id") or obj.get("id") or obj.get("problem_id")
        if sid is not None and str(sid).strip():
            whitelist.add(str(sid).strip())

    records_by_sid: dict[str, PoolProblemRecord] = {}
    matched_whitelist = 0
    for ln in p_t023.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        sid = str(row.get("source_id") or "").strip()
        if sid not in whitelist:
            continue
        if sid in records_by_sid:
            raise ValueError(f"Duplicate source_id in T-023 measured JSONL: {sid!r}")
        matched_whitelist += 1

        raw_variants = row.get("variants") or []
        paper_specs: list[SingleVariantSpec] = []
        for v in raw_variants:
            origin = str(v.get("origin") or "")
            if origin != "paper_transfer":
                continue
            vid = str(v.get("variant_id") or "").strip()
            tp = v.get("problem") if v.get("problem") is not None else v.get("transfer_problem")
            ta = v.get("answer") if v.get("answer") is not None else v.get("transfer_answer")
            nd_raw = v.get("n_scored")
            nc_raw = v.get("n_correct_hybrid")
            if not vid or not isinstance(tp, str) or not tp.strip() or not isinstance(ta, str) or not ta.strip():
                raise ValueError(f"Incomplete paper_transfer variant metadata for source_id={sid!r}, variant={vid!r}")
            if nd_raw is None or nc_raw is None:
                raise ValueError(f"Missing pretest n_scored/n_correct_hybrid for source_id={sid!r}, variant={vid!r}")
            nd = int(nd_raw)
            nc = int(nc_raw)
            if nd != 16 or not (0 <= nc <= nd):
                raise ValueError(f"Invalid pretest {nc}/{nd} for source_id={sid!r}, variant={vid!r}")
            paper_specs.append(
                SingleVariantSpec(
                    variant_id=vid,
                    origin="paper_transfer",
                    transfer_problem=tp,
                    transfer_answer=ta,
                    pre_correct=nc,
                    pre_denom=nd,
                    pre_solve_rate=nc / nd,
                )
            )

        if not paper_specs:
            continue

        chosen = select_single_author_variant(paper_specs)
        src_prob = row.get("source_problem") if row.get("source_problem") is not None else row.get("problem")
        src_ans = row.get("source_answer") if row.get("source_answer") is not None else row.get("answer")
        if not isinstance(src_prob, str) or not src_prob.strip():
            raise ValueError(f"Missing source problem for source_id={sid!r}")
        if not isinstance(src_ans, str) or not src_ans.strip():
            raise ValueError(f"Missing source answer for source_id={sid!r}")

        orig_rate = 0.0
        for k in ("pre_solve_rate", "source_solve_rate", "solve_rate", "llama8b_solve_rate"):
            if row.get(k) is not None:
                orig_rate = float(row[k])
                break

        records_by_sid[sid] = PoolProblemRecord(
            source_id=sid,
            problem=src_prob,
            answer=src_ans,
            pre_solve_rate_original=orig_rate,
            variant=chosen,
        )

    ordered_sids = sorted(records_by_sid.keys())
    if expected_author_single is not None and len(ordered_sids) != expected_author_single:
        raise ValueError(
            f"Expected {expected_author_single} author-single problems, found {len(ordered_sids)}"
        )

    rng = random.Random(seed)
    rng.shuffle(ordered_sids)
    ordered = [records_by_sid[sid] for sid in ordered_sids]

    entries = [r.manifest_entry() for r in ordered]
    manifest = {
        "seed": seed,
        "whitelist_count": len(whitelist),
        "matched_whitelist": matched_whitelist,
        "total_author_single": len(ordered),
        "pool_manifest_sha256": _canonical_sha256(entries),
        "entries": entries,
    }
    return ordered, manifest


def slice_pool_groups(
    ordered: list[PoolProblemRecord],
    *,
    count: int = 32,
    offset: int = 0,
) -> tuple[list[PoolProblemRecord], dict[str, Any]]:
    """Take a contiguous deterministic slice [offset : offset + count] without replacement."""
    if offset < 0 or count <= 0 or offset + count > len(ordered):
        raise ValueError(f"Invalid slice offset={offset}, count={count} for pool size {len(ordered)}")
    selected = ordered[offset : offset + count]
    entries = [r.manifest_entry() for r in selected]
    return selected, {
        "offset": offset,
        "count": count,
        "slice_manifest_sha256": _canonical_sha256(entries),
        "entries": entries,
    }


def validate_all_group_specs(records: list[PoolProblemRecord]) -> None:
    """Pre-dispatch full check of all planned groups before issuing any model request."""
    if not records:
        raise ValueError("Planned group list is empty")
    seen_sids: set[str] = set()
    for rec in records:
        if not rec.source_id or rec.source_id in seen_sids:
            raise ValueError(f"Duplicate or empty source_id in planned groups: {rec.source_id!r}")
        seen_sids.add(rec.source_id)
        if not isinstance(rec.problem, str) or not rec.problem.strip():
            raise ValueError(f"Empty problem for source_id={rec.source_id!r}")
        if not isinstance(rec.answer, str) or not rec.answer.strip():
            raise ValueError(f"Empty answer for source_id={rec.source_id!r}")
        v = rec.variant
        if v.origin != "paper_transfer":
            raise ValueError(f"Non-paper_transfer variant for {rec.source_id!r}: {v.origin!r}")
        if not v.variant_id or not v.transfer_problem.strip() or not v.transfer_answer.strip():
            raise ValueError(f"Incomplete variant fields for {rec.source_id!r}")
        if v.pre_denom <= 0 or not (0 <= v.pre_correct <= v.pre_denom):
            raise ValueError(f"Invalid pretest fraction {v.pre_correct}/{v.pre_denom} for {rec.source_id!r}")
        if abs(v.pre_solve_rate - (v.pre_correct / v.pre_denom)) > 1e-12:
            raise ValueError(f"Pretest rate mismatch for {rec.source_id!r}")


class VllmTeacherTokenTransport:
    """Token-ID in / token-ID out async HTTP transport for vLLM /v1/completions.

    Preserves exact sampling parameters (temperature=1.15, top_p=1.0, top_k=-1, repetition_penalty=1.0),
    effective max_tokens, and returned token_ids (including trailing <|im_end|>) without re-encoding.
    Retries transient HTTP/network failures up to num_retries times; returns None if exhausted so
    _generate records finish_reason='teacher_failed'. Raises immediately on protocol violations
    (e.g. missing choices[0].token_ids).
    """

    def __init__(
        self,
        api_bases: list[str],
        *,
        served_model: str,
        api_key: str = "EMPTY",
        timeout_s: float = 300.0,
        num_retries: int = 3,
        backoff_base: float = 1.0,
        backoff_cap: float = 15.0,
    ) -> None:
        if not api_bases:
            raise ValueError("VllmTeacherTokenTransport requires at least one api_base")
        self.api_bases = [b.rstrip("/") for b in api_bases]
        self.served_model = served_model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.num_retries = max(0, int(num_retries))
        self.backoff_base = float(backoff_base)
        self.backoff_cap = float(backoff_cap)
        self._rr = 0
        self._client: httpx.AsyncClient | None = None
        self._client_loop: Any = None

    def _get_client(self) -> httpx.AsyncClient:
        import asyncio

        cur_loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not cur_loop:
            self._client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(self.timeout_s, connect=30.0),
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
            )
            self._client_loop = cur_loop
        return self._client

    async def aclose(self) -> None:
        import asyncio

        if self._client is not None and not self._client.is_closed:
            try:
                if self._client_loop is asyncio.get_running_loop():
                    await self._client.aclose()
            except Exception:
                pass
        self._client = None
        self._client_loop = None

    async def __call__(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        import asyncio

        sp = payload.get("sampling_params") or {}
        req_body = {
            "model": self.served_model,
            "prompt": list(payload["prompt_ids"]),
            "max_tokens": int(payload["max_tokens"]),
            "temperature": float(sp.get("temperature", payload["temperature"])),
            "top_p": float(sp.get("top_p", 1.0)),
            "top_k": int(sp.get("top_k", -1)),
            "repetition_penalty": float(sp.get("repetition_penalty", 1.0)),
            "skip_special_tokens": False,
            "return_token_ids": True,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        client = self._get_client()

        for attempt in range(self.num_retries + 1):
            base = self.api_bases[self._rr % len(self.api_bases)]
            self._rr += 1
            try:
                resp = await client.post(f"{base}/completions", json=req_body, headers=headers)
            except (httpx.HTTPError, OSError):
                if attempt < self.num_retries:
                    await asyncio.sleep(min(self.backoff_cap, self.backoff_base * (2**attempt)))
                    continue
                return None

            if resp.status_code != 200:
                if resp.status_code in (408, 429, 500, 502, 503, 504) and attempt < self.num_retries:
                    await asyncio.sleep(min(self.backoff_cap, self.backoff_base * (2**attempt)))
                    continue
                return None

            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None
            ch = choices[0]
            tok_ids = ch.get("token_ids")
            if not isinstance(tok_ids, list):
                raise RuntimeError(
                    "Teacher vLLM /v1/completions did not return choices[0].token_ids; refusing text re-encoding"
                )
            fr = ch.get("finish_reason")
            return {
                "token_ids": [int(x) for x in tok_ids],
                "text": ch.get("text"),
                "finish_reason": fr,
                "truncated": fr == "length",
            }
        return None


class OpenAIChatTransport:
    """Async HTTP transport for Student / Judge /v1/chat/completions with ZERO extra sampling params."""

    def __init__(
        self,
        api_bases: list[str],
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 300.0,
    ) -> None:
        if not api_bases:
            raise ValueError("OpenAIChatTransport requires at least one api_base")
        self.api_bases = [b.rstrip("/") for b in api_bases]
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._rr = 0
        self._client: httpx.AsyncClient | None = None
        self._client_loop: Any = None

    def _get_client(self) -> httpx.AsyncClient:
        import asyncio

        cur_loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not cur_loop:
            self._client = httpx.AsyncClient(
                trust_env=False,
                timeout=httpx.Timeout(self.timeout_s, connect=30.0),
                limits=httpx.Limits(max_connections=256, max_keepalive_connections=64),
            )
            self._client_loop = cur_loop
        return self._client

    async def aclose(self) -> None:
        import asyncio

        if self._client is not None and not self._client.is_closed:
            try:
                if self._client_loop is asyncio.get_running_loop():
                    await self._client.aclose()
            except Exception:
                pass
        self._client = None
        self._client_loop = None

    async def __call__(self, payload: dict[str, Any]) -> list[tuple[int, str | None]]:
        base = self.api_bases[self._rr % len(self.api_bases)]
        self._rr += 1
        req_body: dict[str, Any] = {
            "model": payload["model"],
            "messages": payload["messages"],
            "n": int(payload.get("n", 1)),
        }
        if payload.get("temperature") is not None:
            req_body["temperature"] = float(payload["temperature"])
        if payload.get("max_tokens") is not None:
            req_body["max_tokens"] = int(payload["max_tokens"])
        if payload.get("extra_body"):
            # vLLM OpenAI server accepts chat_template_kwargs at top-level JSON body
            for k, v in payload["extra_body"].items():
                req_body[k] = v
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        client = self._get_client()
        resp = await client.post(f"{base}/chat/completions", json=req_body, headers=headers)
        if resp.status_code != 200:
            raise RuntimeError(f"Chat vLLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        out: list[tuple[int, str | None]] = []
        for c in choices:
            idx = int(c["index"])
            msg = c.get("message") or {}
            content = msg.get("content")
            out.append((idx, None if content is None else str(content)))
        return out
