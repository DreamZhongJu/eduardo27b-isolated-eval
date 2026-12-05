"""Doctor-R1 Experience Repository, multi-stage retrieval, and prompt injection for T-044.

Implements Doctor-R1 (arXiv:2510.04284v2, Sec. 3.3 & Appendix B):
  - State s_t: original problem (+ student's last message on turn >= 2)
  - Action a_t: tutor's visible reply on turn t
  - Reward R_t: dialogue G/W (weighted_norm)
  - Coarse retrieval: S_combined = cos_sim + 0.5 * R(E_i), top N=30
  - Reranking: BAAI/bge-reranker-base cross-encoder
  - Dynamic & novelty filtering:
      R(E_i) >= mu_R + beta * sigma_R  (beta = 0.0; not given in Appendix B)
      and cos_sim < tau_novelty       (tau_novelty = 0.95; not given in Appendix B)
  - Top-k = 2 prepended strictly to tutor input; student input NEVER receives retrieval.

Privacy guarantee: NEVER prints or writes problem text, student turns, or tutor replies
to stdout/stderr or summary JSON files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

ALPHA_REWARD = 0.5
COARSE_TOP_N = 30
RERANK_TOP_K = 2
DEFAULT_BETA_STD = 0.0
DEFAULT_TAU_NOVELTY = 0.95
DEFAULT_TOP_FRAC = 0.30
MAX_STUDENT_EXAMPLE_CHARS = 300

PRIMARY_EMBED_MODEL = "jinaai/jina-embeddings-v3"
FALLBACK_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"

RETRIEVAL_BLOCK_HEADER = "[Retrieved Pedagogical Experience Examples]"
RETRIEVAL_BLOCK_FOOTER = "[End of Retrieved Pedagogical Experience Examples]"
RETRIEVAL_INSTRUCTION = (
    "Note: These are effective tutor replies from other math problems. "
    "Refer ONLY to their pedagogical moves and questioning strategies — "
    "NEVER copy numbers, expressions, or problem details from them."
)


@dataclass(frozen=True)
class ExperienceEntry:
    source_id: str
    dialogue_idx: int
    turn_idx: int
    state: str
    student_last_message: str
    action: str
    reward: float


def format_state_text(problem: str, student_last_message: str, turn_idx: int) -> str:
    """Build state / query string per T-044 card: turn 1 = problem only; turn >=2 = problem + student msg."""
    prob = str(problem).strip()
    if turn_idx <= 1 or not str(student_last_message or "").strip():
        return prob
    return f"{prob}\n\nStudent: {str(student_last_message).strip()}"


def _is_gate_ok(val: Any) -> bool:
    return str(val or "").strip().upper() in {"OK", "ACCEPT"}


def is_both_gates_accepted(rec: Mapping[str, Any]) -> bool:
    """True iff dialogue is valid and passed BOTH no_leak and teaching gates."""
    return bool(rec.get("wnorm_valid")) and _is_gate_ok(rec.get("no_leak")) and _is_gate_ok(rec.get("teaching"))


def select_admitted_dialogues(
    records: Sequence[Mapping[str, Any]],
    *,
    top_frac: float = DEFAULT_TOP_FRAC,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select dialogues passing BOTH gates whose G/W is in the top ``top_frac`` (30%)."""
    if not (0.0 < top_frac <= 1.0):
        raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
    passing = [dict(r) for r in records if is_both_gates_accepted(r)]
    if not passing:
        return [], {
            "total_records": len(records),
            "both_gates_ok_count": 0,
            "gw_mean": None,
            "gw_median": None,
            "top30_threshold": None,
            "admitted_count": 0,
        }

    vals = sorted((float(r["wnorm_g_over_w"]) for r in passing), reverse=True)
    n_pass = len(vals)
    gw_mean = sum(vals) / float(n_pass)
    asc = list(reversed(vals))
    mid = n_pass // 2
    gw_median = asc[mid] if (n_pass % 2 == 1) else (0.5 * (asc[mid - 1] + asc[mid]))

    k_top = max(1, min(n_pass, math.ceil(top_frac * n_pass)))
    threshold = float(vals[k_top - 1])
    admitted = [r for r in passing if float(r["wnorm_g_over_w"]) >= threshold]

    stats = {
        "total_records": len(records),
        "both_gates_ok_count": n_pass,
        "gw_mean": float(gw_mean),
        "gw_median": float(gw_median),
        "top30_threshold": float(threshold),
        "admitted_count": len(admitted),
    }
    return admitted, stats


def extract_experience_entries(
    admitted_records: Sequence[Mapping[str, Any]],
    transcripts_by_key: Mapping[tuple[str, int], Sequence[Mapping[str, str]]],
    problems_by_sid: Mapping[str, str],
    *,
    strip_teacher_controls_fn: Optional[Callable[..., str]] = None,
) -> tuple[list[ExperienceEntry], dict[str, int]]:
    """Extract per-turn (state, action, reward) tuples from admitted dialogues."""
    if strip_teacher_controls_fn is None:
        def _default_strip(text: str, assume_thinking: bool = False) -> str:
            return str(text or "").replace("<end_of_conversation>", "").strip()
        strip_fn = _default_strip
    else:
        strip_fn = strip_teacher_controls_fn

    entries: list[ExperienceEntry] = []
    skipped_empty_action = 0
    missing_transcript = 0

    for rec in admitted_records:
        sid = str(rec["source_id"])
        d_idx = int(rec.get("dialogue_idx", 0))
        reward = float(rec["wnorm_g_over_w"])
        problem = str(problems_by_sid[sid])
        msgs = transcripts_by_key.get((sid, d_idx))
        if not msgs:
            missing_transcript += 1
            continue

        tutor_turn_num = 0
        for msg_idx, msg in enumerate(msgs):
            if msg.get("role") != "assistant":
                continue
            tutor_turn_num += 1
            raw_action = str(msg.get("content") or "")
            visible_action = strip_fn(raw_action, assume_thinking=False).replace("<end_of_conversation>", "").strip()
            if not visible_action:
                skipped_empty_action += 1
                continue

            if tutor_turn_num == 1:
                student_last = ""
            else:
                prev_msg = msgs[msg_idx - 1] if msg_idx > 0 else {}
                student_last = str(prev_msg.get("content") or "").strip() if prev_msg.get("role") == "user" else ""

            state = format_state_text(problem, student_last, tutor_turn_num)
            entries.append(
                ExperienceEntry(
                    source_id=sid,
                    dialogue_idx=d_idx,
                    turn_idx=tutor_turn_num,
                    state=state,
                    student_last_message=student_last,
                    action=visible_action,
                    reward=reward,
                )
            )

    info = {
        "admitted_dialogues": len(admitted_records),
        "entries_extracted": len(entries),
        "unique_problems": len({e.source_id for e in entries}),
        "skipped_empty_action": skipped_empty_action,
        "missing_transcript": missing_transcript,
    }
    return entries, info


def format_retrieved_experiences_block(retrieved: Sequence[ExperienceEntry]) -> str:
    """Format up to top-k retrieved (student utterance + tutor reply) examples."""
    if not retrieved:
        return ""
    lines: list[str] = [
        RETRIEVAL_BLOCK_HEADER,
        RETRIEVAL_INSTRUCTION,
        "",
    ]
    for i, item in enumerate(retrieved, 1):
        stu_txt = item.student_last_message.strip() if item.student_last_message.strip() else "(Opening turn: student just presented the problem)"
        lines.append(f"Example {i}:")
        lines.append(f"Student: {stu_txt}")
        lines.append(f"Tutor: {item.action.strip()}")
        lines.append("")
    lines.append(RETRIEVAL_BLOCK_FOOTER)
    return "\n".join(lines)


def build_c3_or_retrieval_tutor_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    retrieved_experiences: Optional[Sequence[ExperienceEntry]] = None,
) -> list[dict[str, str]]:
    """Construct tutor chat messages.

    When ``retrieved_experiences`` is None or empty (e.g., k=0 or 0 passed filtering),
    returns ``[{"role": "system", "content": teacher_sys}, *transcript]`` —
    byte-for-byte identical to C3.
    """
    if not retrieved_experiences:
        return [{"role": "system", "content": teacher_sys}] + [
            {"role": str(m["role"]), "content": str(m["content"])} for m in transcript
        ]
    block = format_retrieved_experiences_block(retrieved_experiences)
    combined_sys = f"{block}\n\n{teacher_sys}"
    return [{"role": "system", "content": combined_sys}] + [
        {"role": str(m["role"]), "content": str(m["content"])} for m in transcript
    ]


def assert_no_retrieval_in_student_messages(
    student_sys: str,
    student_msgs: Sequence[Mapping[str, str]],
) -> None:
    """Runtime & unit-test guard ensuring retrieval text NEVER enters student input."""
    if RETRIEVAL_BLOCK_HEADER in student_sys or RETRIEVAL_INSTRUCTION in student_sys:
        raise AssertionError("Anti-leakage violation: retrieval block found in student_sys")
    for idx, msg in enumerate(student_msgs):
        content = str(msg.get("content") or "")
        if RETRIEVAL_BLOCK_HEADER in content or RETRIEVAL_INSTRUCTION in content:
            raise AssertionError(
                f"Anti-leakage violation: retrieval block found in student_msgs[{idx}]"
            )


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32, copy=False)


def retrieve_from_arrays(
    *,
    query_text: str,
    query_emb: np.ndarray,
    entries: Sequence[ExperienceEntry],
    lib_embs: np.ndarray,
    rerank_fn: Callable[[str, Sequence[str]], Sequence[float]],
    coarse_top_n: int = COARSE_TOP_N,
    alpha: float = ALPHA_REWARD,
    beta_std: float = DEFAULT_BETA_STD,
    tau_novelty: float = DEFAULT_TAU_NOVELTY,
    top_k: int = RERANK_TOP_K,
) -> tuple[list[ExperienceEntry], dict[str, Any]]:
    """Pure algorithmic two-stage Doctor-R1 retrieval + dynamic reward & novelty filtering."""
    if top_k <= 0 or len(entries) == 0:
        return [], {
            "n_candidates": 0,
            "n_after_filter": 0,
            "n_returned": 0,
            "top1_sim": None,
            "retrieved_source_ids": [],
            "mu_r": None,
            "sigma_r": None,
            "tau_dynamic": None,
        }

    q = np.asarray(query_emb, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    embs = _l2_normalize(np.asarray(lib_embs, dtype=np.float32))
    if embs.shape[0] != len(entries):
        raise ValueError(f"Embedding row count {embs.shape[0]} != entries {len(entries)}")

    sims = embs @ q  # cosine similarity since both are L2-normalized
    rewards = np.asarray([float(e.reward) for e in entries], dtype=np.float32)
    coarse_scores = sims + float(alpha) * rewards

    n_cand = min(int(coarse_top_n), len(entries))
    # Stable descending sort by coarse_score, tie-breaking by smaller index
    cand_indices = sorted(range(len(entries)), key=lambda i: (-float(coarse_scores[i]), i))[:n_cand]

    cand_states = [entries[i].state for i in cand_indices]
    rerank_scores = list(rerank_fn(query_text, cand_states))
    if len(rerank_scores) != len(cand_indices):
        raise ValueError(f"Reranker returned {len(rerank_scores)} scores for {len(cand_indices)} candidates")

    cand_rewards = np.asarray([float(entries[i].reward) for i in cand_indices], dtype=np.float64)
    mu_r = float(np.mean(cand_rewards))
    sigma_r = float(np.std(cand_rewards, ddof=0))
    tau_dynamic = float(mu_r + float(beta_std) * sigma_r)

    reranked_pairs = sorted(
        zip(cand_indices, rerank_scores),
        key=lambda pair: (-float(pair[1]), pair[0]),
    )

    filtered: list[tuple[int, float, float]] = []
    for idx, r_score in reranked_pairs:
        sim_val = float(sims[idx])
        rew_val = float(entries[idx].reward)
        if rew_val >= tau_dynamic and sim_val < float(tau_novelty):
            filtered.append((idx, float(r_score), sim_val))

    chosen = filtered[: int(top_k)]
    selected_entries = [entries[idx] for idx, _, _ in chosen]
    top1_sim = float(chosen[0][2]) if chosen else None

    telemetry = {
        "n_candidates": len(cand_indices),
        "n_after_filter": len(filtered),
        "n_returned": len(selected_entries),
        "top1_sim": top1_sim,
        "retrieved_source_ids": [e.source_id for e in selected_entries],
        "mu_r": mu_r,
        "sigma_r": sigma_r,
        "tau_dynamic": tau_dynamic,
    }
    return selected_entries, telemetry


def truncate_student_tail(text: str, max_chars: int = MAX_STUDENT_EXAMPLE_CHARS) -> str:
    """Keep at most the last ``max_chars`` characters of a student utterance."""
    s = str(text or "").strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    return s[-max_chars:]


def format_v2_state_text(problem: str, student_last_message: str, turn_idx: int) -> str:
    """Stage 3 v2 state/query: turn 1 uses problem only; turn >=2 uses student's last message only."""
    if turn_idx <= 1:
        return str(problem).strip()
    return str(student_last_message or "").strip()


def recompute_v2_entries_from_pruned(
    pruned_entries: Sequence[ExperienceEntry],
) -> list[ExperienceEntry]:
    """Rebuild v2 state strings from Stage 1/2 pruned entries without changing entries."""
    out: list[ExperienceEntry] = []
    for e in pruned_entries:
        if int(e.turn_idx) <= 1:
            new_state = str(e.state).strip()
        else:
            new_state = str(e.student_last_message or "").strip()
        out.append(
            ExperienceEntry(
                source_id=e.source_id,
                dialogue_idx=int(e.dialogue_idx),
                turn_idx=int(e.turn_idx),
                state=new_state,
                student_last_message=e.student_last_message,
                action=e.action,
                reward=float(e.reward),
            )
        )
    return out


def format_retrieved_examples_v2(
    retrieved: Sequence[ExperienceEntry],
    *,
    max_student_chars: int = MAX_STUDENT_EXAMPLE_CHARS,
) -> str:
    """Stage 3 example block: truncated student tail (<=300 chars) + tutor visible reply."""
    if not retrieved:
        return ""
    lines: list[str] = [
        RETRIEVAL_BLOCK_HEADER,
        RETRIEVAL_INSTRUCTION,
        "",
    ]
    for i, item in enumerate(retrieved, 1):
        stu_tail = truncate_student_tail(item.student_last_message, max_chars=max_student_chars)
        stu_txt = stu_tail if stu_tail else "(Opening turn: student just presented the problem)"
        lines.append(f"Example {i}:")
        lines.append(f"Student: {stu_txt}")
        lines.append(f"Tutor: {item.action.strip()}")
        lines.append("")
    lines.append(RETRIEVAL_BLOCK_FOOTER)
    return "\n".join(lines)


def build_r2_tutor_messages(
    teacher_sys: str,
    transcript: Sequence[Mapping[str, str]],
    retrieved_experiences: Optional[Sequence[ExperienceEntry]] = None,
    *,
    max_student_chars: int = MAX_STUDENT_EXAMPLE_CHARS,
) -> list[dict[str, str]]:
    """Stage 3 R2 prompt placement: inject retrieval block ONLY into the final user message.

    ``system`` prompt and all earlier conversation turns stay byte-for-byte identical to C3,
    and retrieval blocks are never persisted into ``transcript`` history.
    """
    msgs = [{"role": "system", "content": teacher_sys}] + [
        {"role": str(m["role"]), "content": str(m["content"])} for m in transcript
    ]
    if not retrieved_experiences or len(msgs) < 2:
        return msgs
    block = format_retrieved_examples_v2(retrieved_experiences, max_student_chars=max_student_chars)
    msgs[-1]["content"] = f"{block}\n\n{msgs[-1]['content']}"
    return msgs


def retrieve_v2_from_arrays(
    *,
    query_turn: int,
    query_text: str,
    query_emb: np.ndarray,
    entries: Sequence[ExperienceEntry],
    lib_embs: np.ndarray,
    rerank_fn: Callable[[str, Sequence[str]], Sequence[float]],
    coarse_top_n: int = COARSE_TOP_N,
    tau_novelty: float = DEFAULT_TAU_NOVELTY,
    top_k: int = RERANK_TOP_K,
) -> tuple[list[ExperienceEntry], dict[str, Any]]:
    """Stage 3 v2 retrieval: turn-bucket routing, pure-similarity coarse rank, rerank,
    novelty filter (< tau_novelty), no dynamic reward threshold, distinct dialogues."""
    if top_k <= 0 or len(entries) == 0:
        return [], {
            "query_turn": int(query_turn),
            "n_eligible": 0,
            "n_candidates": 0,
            "n_after_novelty": 0,
            "n_returned": 0,
            "top1_sim": None,
            "retrieved_source_ids": [],
            "retrieved_dialogue_keys": [],
        }

    is_turn1 = int(query_turn) <= 1
    eligible_indices = [
        i
        for i, e in enumerate(entries)
        if (int(e.turn_idx) <= 1 if is_turn1 else int(e.turn_idx) >= 2)
    ]
    if not eligible_indices:
        return [], {
            "query_turn": int(query_turn),
            "n_eligible": 0,
            "n_candidates": 0,
            "n_after_novelty": 0,
            "n_returned": 0,
            "top1_sim": None,
            "retrieved_source_ids": [],
            "retrieved_dialogue_keys": [],
        }

    q = np.asarray(query_emb, dtype=np.float32).reshape(-1)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    embs = _l2_normalize(np.asarray(lib_embs, dtype=np.float32))
    if embs.shape[0] != len(entries):
        raise ValueError(f"Embedding row count {embs.shape[0]} != entries {len(entries)}")

    sims = embs @ q  # pure cosine similarity ONLY (no reward term)
    n_cand = min(int(coarse_top_n), len(eligible_indices))
    cand_indices = sorted(eligible_indices, key=lambda i: (-float(sims[i]), i))[:n_cand]

    cand_states = [entries[i].state for i in cand_indices]
    rerank_scores = list(rerank_fn(query_text, cand_states))
    if len(rerank_scores) != len(cand_indices):
        raise ValueError(f"Reranker returned {len(rerank_scores)} scores for {len(cand_indices)} candidates")

    reranked_pairs = sorted(
        zip(cand_indices, rerank_scores),
        key=lambda pair: (-float(pair[1]), pair[0]),
    )

    novelty_passed: list[tuple[int, float, float]] = [
        (idx, float(r_score), float(sims[idx]))
        for idx, r_score in reranked_pairs
        if float(sims[idx]) < float(tau_novelty)
    ]

    chosen: list[tuple[int, float, float]] = []
    seen_dialogues: set[tuple[str, int]] = set()
    for idx, r_score, sim_val in novelty_passed:
        d_key = (str(entries[idx].source_id), int(entries[idx].dialogue_idx))
        if d_key in seen_dialogues:
            continue
        seen_dialogues.add(d_key)
        chosen.append((idx, r_score, sim_val))
        if len(chosen) >= int(top_k):
            break

    selected_entries = [entries[idx] for idx, _, _ in chosen]
    top1_sim = float(chosen[0][2]) if chosen else None

    telemetry = {
        "query_turn": int(query_turn),
        "n_eligible": len(eligible_indices),
        "n_candidates": len(cand_indices),
        "n_after_novelty": len(novelty_passed),
        "n_returned": len(selected_entries),
        "top1_sim": top1_sim,
        "retrieved_source_ids": [e.source_id for e in selected_entries],
        "retrieved_dialogue_keys": [f"{e.source_id}::{int(e.dialogue_idx)}" for e in selected_entries],
    }
    return selected_entries, telemetry


class HFEmbeddingEncoder:
    """Dense embedding encoder preferring jinaai/jina-embeddings-v3 with BAAI/bge-m3 fallback."""

    def __init__(
        self,
        *,
        primary_model: str = PRIMARY_EMBED_MODEL,
        fallback_model: str = FALLBACK_EMBED_MODEL,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.fallback_used = False
        self.fallback_reason: Optional[str] = None
        self.model_name = primary_model
        self._is_jina = False
        self._torch = torch

        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        primary_trust_remote = primary_model != FALLBACK_EMBED_MODEL
        try:
            self._tokenizer = None
            self._model = AutoModel.from_pretrained(
                primary_model,
                trust_remote_code=primary_trust_remote,
                torch_dtype=dtype,
            ).to(device)
            self._model.eval()
            if hasattr(self._model, "encode"):
                self._is_jina = True
                try:
                    _ = self._model.encode(["warmup"], task="text-matching")
                except TypeError:
                    _ = self._model.encode(["warmup"])
            else:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    primary_model, trust_remote_code=primary_trust_remote
                )
                _enc = self._tokenizer(["warmup"], return_tensors="pt").to(device)
                with torch.no_grad():
                    _ = self._model(**_enc)
        except Exception as exc:
            self.fallback_used = True
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            self.model_name = fallback_model
            self._is_jina = False
            self._tokenizer = AutoTokenizer.from_pretrained(fallback_model, trust_remote_code=False)
            self._model = AutoModel.from_pretrained(
                fallback_model,
                trust_remote_code=False,
                torch_dtype=dtype,
            ).to(device)
            self._model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        text_list = [str(t) for t in texts]
        chunks: list[np.ndarray] = []
        with self._torch.no_grad():
            for start in range(0, len(text_list), self.batch_size):
                batch = text_list[start : start + self.batch_size]
                if self._is_jina:
                    try:
                        vecs = self._model.encode(batch, task="text-matching")
                    except TypeError:
                        vecs = self._model.encode(batch)
                    arr = np.asarray(vecs, dtype=np.float32)
                else:
                    assert self._tokenizer is not None
                    enc = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    out = self._model(**enc)
                    # BGE-M3 uses CLS pooling; generic fallback uses CLS token
                    cls_emb = out.last_hidden_state[:, 0, :]
                    arr = cls_emb.detach().float().cpu().numpy()
                chunks.append(_l2_normalize(arr))
        return np.vstack(chunks).astype(np.float32, copy=False)


class HFReranker:
    """Cross-encoder reranker using BAAI/bge-reranker-base."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 30,
        max_length: int = 512,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._torch = torch
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=False,
            torch_dtype=dtype,
        ).to(device)
        self._model.eval()

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        scores: list[float] = []
        with self._torch.no_grad():
            for start in range(0, len(documents), self.batch_size):
                docs_batch = [str(d) for d in documents[start : start + self.batch_size]]
                enc = self._tokenizer(
                    [str(query)] * len(docs_batch),
                    docs_batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self._model(**enc).logits.view(-1).float().cpu().tolist()
                scores.extend(float(x) for x in logits)
        return scores


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_experience_library(
    lib_dir: Path,
    entries: Sequence[ExperienceEntry],
    embeddings: np.ndarray,
    meta: Mapping[str, Any],
) -> None:
    """Persist experience entries, embeddings, and numeric metadata with 0600 permissions."""
    lib_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(lib_dir, 0o700)

    jsonl_bytes = (
        "\n".join(json.dumps(asdict(e), ensure_ascii=False, separators=(",", ":")) for e in entries)
        + ("\n" if entries else "")
    ).encode("utf-8")
    _atomic_write_bytes(lib_dir / "entries.jsonl", jsonl_bytes)

    emb_path = lib_dir / "embeddings.npy"
    fd, tmp_name = tempfile.mkstemp(dir=lib_dir, prefix=".tmp-", suffix=".npy")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, np.asarray(embeddings, dtype=np.float32))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, emb_path)
    finally:
        tmp.unlink(missing_ok=True)

    meta_bytes = (json.dumps(dict(meta), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(lib_dir / "index_meta.json", meta_bytes)


def load_experience_library(
    lib_dir: Path,
) -> tuple[list[ExperienceEntry], np.ndarray, dict[str, Any]]:
    """Load persisted experience entries, embeddings, and metadata."""
    entries: list[ExperienceEntry] = []
    entries_path = lib_dir / "entries.jsonl"
    with entries_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            entries.append(
                ExperienceEntry(
                    source_id=str(obj["source_id"]),
                    dialogue_idx=int(obj["dialogue_idx"]),
                    turn_idx=int(obj["turn_idx"]),
                    state=str(obj["state"]),
                    student_last_message=str(obj.get("student_last_message") or ""),
                    action=str(obj["action"]),
                    reward=float(obj["reward"]),
                )
            )
    embeddings = np.load(lib_dir / "embeddings.npy")
    meta = json.loads((lib_dir / "index_meta.json").read_text(encoding="utf-8"))
    return entries, np.asarray(embeddings, dtype=np.float32), meta
