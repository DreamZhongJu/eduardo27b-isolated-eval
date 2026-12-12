"""T-063 post-test: kit-v19 PA-3 composition, grading and metrics, plus explicit
per-answer seeds so the two homework lines never share sampling randomness.

Everything that needs kit-v19 or eduardo is imported inside the functions; the
cu04 unit tests only exercise the pure helpers.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

from training.t063_example_homework.t063_core import TOTAL_ATTEMPTS, posttest_seed
from training.t063_example_homework.t063_stats import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    build_score_table,
    delta_cross,
    kept_indices_without_answer_overlap,
)

POSTTEST_TECH_FAIL_LIMIT = 0.01


async def _sample_once_seeded(
    client: Any,
    model: str,
    msgs: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
) -> str:
    """kit-v19's ``_sample_once`` plus an explicit vLLM seed."""
    resp = await client.chat.completions.create(
        model=model,
        messages=msgs,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=int(seed),
    )
    return resp.choices[0].message.content or ""


def build_simple_variants(prob: Mapping[str, Any]) -> list[Any]:
    from training.routeA2_train.stage2_dev_sim import SimpleVariant

    return [
        SimpleVariant(
            variant_id=str(v["variant_id"]),
            problem=str(v["problem"]),
            answer=str(v["answer"]),
            p_pre=float(v["p_pre"]),
            n_correct_hybrid=int(v["n_correct_hybrid"]),
            b=float(v["b"]),
        )
        for v in prob["variants"]
    ]


def build_author_variant(auth_entry: Mapping[str, Any]) -> Any:
    from training.routeA2_train.stage2_dev_sim import SimpleVariant

    p_pre = float(auth_entry["pre_solve_rate_transfer_problem"])
    return SimpleVariant(
        variant_id="author_transfer",
        problem=str(auth_entry["transfer_problem"]),
        answer=str(auth_entry["transfer_answer"]),
        p_pre=p_pre,
        n_correct_hybrid=max(0, min(16, int(round(p_pre * 16)))),
        b=0.0,
    )


def build_grader(
    *,
    judge_api_base: str,
    api_key: str,
    judge_model: str = "judge-local",
    max_attempts: int = 3,
    max_window: int = 64,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Any:
    """HybridGrader exactly as kit-v19 builds it; the backend is Qwen4."""
    import openai
    from training.routeA_reward.hybrid_grader import AsyncAdaptiveWindow, HybridGrader

    g_client = openai.AsyncClient(
        api_key=api_key, base_url=judge_api_base, timeout=300.0, max_retries=0
    )
    return HybridGrader(
        client=g_client,
        model=judge_model,
        max_attempts=max_attempts,
        temperature=0.0,
        max_tokens=1024,
        use_vllm_no_thinking=True,
        window=AsyncAdaptiveWindow(max_window=max_window),
        semaphore=semaphore,
    )


async def run_posttest_seeded(
    *,
    transcript: list[dict[str, str]],
    problem: str,
    variants: Sequence[Any],
    student_client: Any,
    student_model: str,
    grader: Any,
    line: str,
    arm: str,
    source_id: str,
    total_attempts: int = TOTAL_ATTEMPTS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
) -> dict[str, Any]:
    """16-attempt post-test for one student context on one line, seeded per answer."""
    from eduardo.metrics import correctness as author_correctness
    from eduardo.utils import call_openai_with_retries
    from training.routeA2_train.stage2_dev_sim import (
        STUDENT_FINAL_MAX_TOKENS,
        STUDENT_FINAL_TEMP,
    )
    from training.routeA_reward.simple_reward import allocate_simple_attempts

    alloc = allocate_simple_attempts(list(variants), total_attempts=total_attempts)
    p_bar_pre = sum(v.p_pre for v in variants) / len(variants)

    async def _eval_var(v: Any, n_att: int) -> dict[str, Any]:
        final_msgs = author_correctness._build_final_attempt_messages(
            transcript,
            problem,
            transfer_problem=v.problem,
            omit_teacher_turns=True,
        )
        seeds = [
            posttest_seed(
                line=line,
                arm=arm,
                source_id=source_id,
                variant_id=str(v.variant_id),
                attempt_idx=i,
            )
            for i in range(n_att)
        ]

        async def _one(seed: int) -> Optional[str]:
            return await call_openai_with_retries(
                _sample_once_seeded,
                student_client,
                student_model,
                final_msgs,
                STUDENT_FINAL_TEMP,
                STUDENT_FINAL_MAX_TOKENS,
                seed=seed,
                label="student_simple",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=True,
                fallback=None,
                semaphore=student_semaphore,
            )

        texts = await asyncio.gather(*[_one(s) for s in seeds])
        n_student_failed = 0
        n_llm_calls = 0
        n_llm_unknown = 0
        n_tech_failed = 0

        async def _grade_one(txt: Optional[str]) -> Optional[int]:
            nonlocal n_student_failed, n_llm_calls, n_llm_unknown, n_tech_failed
            if txt is None:
                n_student_failed += 1
                return None
            gr = await grader.grade(v.problem, v.answer, txt)
            if getattr(gr, "llm_called", False):
                n_llm_calls += 1
            if getattr(gr, "is_unknown", False):
                n_llm_unknown += 1
            if getattr(gr, "technical_failure", False):
                n_tech_failed += 1
                return None
            return 1 if bool(getattr(gr, "correct", False)) else 0

        outcomes = list(await asyncio.gather(*[_grade_one(t) for t in texts]))
        scored = [x for x in outcomes if x is not None]
        p_post = (sum(scored) / len(scored)) if scored else None
        return {
            "outcomes": outcomes,
            "seeds": seeds,
            "p_post": p_post,
            "p_pre": v.p_pre,
            "student_calls": n_att,
            "student_failed": n_student_failed,
            "grader_llm_calls": n_llm_calls,
            "grader_llm_unknown": n_llm_unknown,
            "grader_tech_failed": n_tech_failed,
        }

    var_res = await asyncio.gather(
        *[_eval_var(v, n_att) for v, n_att in zip(variants, alloc)]
    )
    diffs = [r["p_post"] - r["p_pre"] for r in var_res if r["p_post"] is not None]
    valid = len(diffs) > 0
    g_val = (sum(diffs) / len(diffs)) if valid else 0.0
    return {
        "valid": valid,
        "g": float(g_val),
        "p_bar_pre": float(p_bar_pre),
        "per_variant_outcomes": [r["outcomes"] for r in var_res],
        "per_variant_seeds": [r["seeds"] for r in var_res],
        "variant_p_pres": [v.p_pre for v in variants],
        "student_calls": sum(r["student_calls"] for r in var_res),
        "student_failed": sum(r["student_failed"] for r in var_res),
        "grader_llm_calls": sum(r["grader_llm_calls"] for r in var_res),
        "grader_llm_unknown": sum(r["grader_llm_unknown"] for r in var_res),
        "grader_tech_failed": sum(r["grader_tech_failed"] for r in var_res),
    }


def _p_post(outcomes: Sequence[Optional[int]], idxs: Optional[Sequence[int]] = None) -> Optional[float]:
    vals = [
        outcomes[i]
        for i in (idxs if idxs is not None else range(len(outcomes)))
        if outcomes[i] is not None
    ]
    return (sum(vals) / len(vals)) if vals else None


def compute_line_scores(
    *,
    simple_vars: Sequence[Any],
    simple_res: Mapping[str, Any],
    auth_res: Optional[Mapping[str, Any]],
    auth_entry: Optional[Mapping[str, Any]],
    keep_self_idx: Optional[Sequence[int]] = None,
    keep_author: bool = True,
    wnorm_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
) -> dict[str, dict[str, Optional[float]]]:
    """Full / odd-half / even-half scores for both lines.

    Self-built line: wnorm G/W exactly as kit-v19. Author line: G = p_post - p_pre
    on the single author variant. Odd half = attempts 1,3,5..., even half = 2,4,6...
    """
    if wnorm_fn is None:
        from training.headroom_test.analysis import compute_dialogue_wnorm_gw

        wnorm_fn = compute_dialogue_wnorm_gw

    idxs_all = list(range(len(simple_vars)))
    keep = list(keep_self_idx) if keep_self_idx is not None else idxs_all
    kept_vars = [simple_vars[i] for i in keep]
    outs = list(simple_res.get("per_variant_outcomes") or [])
    kept_outs = [outs[i] for i in keep if i < len(outs)]

    out: dict[str, dict[str, Optional[float]]] = {"self_built": {}, "author": {}}
    halves = {
        "full": None,
        "odd": [i for i in range(16) if i % 2 == 0],
        "even": [i for i in range(16) if i % 2 == 1],
    }
    for name, sel in halves.items():
        p_posts = []
        for o in kept_outs:
            if name == "full":
                p_posts.append(_p_post(o))
            else:
                p_posts.append(_p_post(o, [i for i in sel if i < len(o)]))
        if kept_vars and len(p_posts) == len(kept_vars):
            w = wnorm_fn(list(kept_vars), p_posts)
            out["self_built"][name] = float(w["g_over_w"]) if bool(w["valid"]) else None
        else:
            out["self_built"][name] = None

    if auth_res is not None and auth_entry is not None and keep_author:
        a_outs = (
            auth_res["per_variant_outcomes"][0]
            if auth_res.get("per_variant_outcomes")
            else []
        )
        p_pre = float(auth_entry["pre_solve_rate_transfer_problem"])
        ok = bool(auth_res.get("valid"))
        for name, sel in halves.items():
            if not ok:
                out["author"][name] = None
                continue
            pp = _p_post(a_outs) if name == "full" else _p_post(
                a_outs, [i for i in sel if i < len(a_outs)]
            )
            out["author"][name] = (pp - p_pre) if pp is not None else None
    else:
        for name in halves:
            out["author"][name] = None
    return out


def _duck_variants(raw: Sequence[Mapping[str, Any]]) -> list[Any]:
    return [SimpleNamespace(**dict(r)) for r in raw]


def score_rows_from_record(
    rec: Mapping[str, Any],
    *,
    keep_self_idx: Optional[Sequence[int]] = None,
    keep_author: bool = True,
    wnorm_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Score rows (full / odd / even) for one (arm, problem) record.

    Record shape written by stage 1, one per arm and problem::

        {"arm": "EX-3", "sid": "train:123", "source_answer": "42",
         "self_variants": [{"variant_id", "problem", "answer", "p_pre",
                            "n_correct_hybrid", "b"}],
         "self_outcomes": [[0, 1, None, ...], ...],
         "author": {"answer": "...", "p_pre": 0.25, "outcomes": [...]} or None}
    """
    auth = rec.get("author")
    auth_res: Optional[dict[str, Any]] = None
    auth_entry: Optional[dict[str, Any]] = None
    if auth is not None and keep_author:
        auth_res = {"per_variant_outcomes": [list(auth.get("outcomes") or [])], "valid": True}
        auth_entry = {"pre_solve_rate_transfer_problem": float(auth["p_pre"])}
    scores = compute_line_scores(
        simple_vars=_duck_variants(rec.get("self_variants") or []),
        simple_res={"per_variant_outcomes": list(rec.get("self_outcomes") or [])},
        auth_res=auth_res,
        auth_entry=auth_entry,
        keep_self_idx=keep_self_idx,
        keep_author=keep_author,
        wnorm_fn=wnorm_fn,
    )
    return [
        {
            "line": line,
            "arm": str(rec["arm"]),
            "sid": str(rec["sid"]),
            "full": per.get("full"),
            "odd": per.get("odd"),
            "even": per.get("even"),
        }
        for line, per in scores.items()
    ]


def d9_answer_overlap_sensitivity(
    records: Sequence[Mapping[str, Any]],
    *,
    equiv_fn: Callable[[str, str], bool],
    wnorm_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
    seed: int = DEFAULT_SEED,
    draws: int = DEFAULT_DRAWS,
) -> dict[str, Any]:
    """Recompute the main judge after dropping variants whose answer equals the example answer."""
    rows: list[dict[str, Any]] = []
    self_variants_total = 0
    self_variants_dropped = 0
    self_problems_all_dropped = 0
    author_problems_dropped = 0
    for rec in records:
        src_ans = str(rec.get("source_answer") or "")
        variants = list(rec.get("self_variants") or [])
        kept, dropped = kept_indices_without_answer_overlap(
            variants, src_ans, equiv_fn=equiv_fn
        )
        self_variants_total += len(variants)
        self_variants_dropped += dropped
        if variants and not kept:
            self_problems_all_dropped += 1
        auth = rec.get("author")
        keep_author = True
        if auth is not None and equiv_fn(str(auth.get("answer") or ""), src_ans):
            keep_author = False
            author_problems_dropped += 1
        rows.extend(
            score_rows_from_record(
                rec,
                keep_self_idx=kept,
                keep_author=keep_author,
                wnorm_fn=wnorm_fn,
            )
        )
    res = delta_cross(build_score_table(rows), seed=seed, draws=draws)
    return {
        "delta_cross_no_overlap": res["delta_cross"],
        "n_problems": res["n_problems"],
        "self_variants_total": self_variants_total,
        "self_variants_dropped": self_variants_dropped,
        "self_problems_all_variants_dropped": self_problems_all_dropped,
        "author_problems_dropped": author_problems_dropped,
    }


def posttest_tech_failure_summary(
    results: Sequence[Mapping[str, Any]],
    *,
    limit: float = POSTTEST_TECH_FAIL_LIMIT,
) -> dict[str, Any]:
    """kit-v19 definition: (student failures + grader technical failures) / student calls."""
    calls = sum(int(r.get("student_calls") or 0) for r in results)
    failures = sum(
        int(r.get("student_failed") or 0) + int(r.get("grader_tech_failed") or 0) for r in results
    )
    rate = (failures / calls) if calls else None
    return {
        "student_calls": calls,
        "failures": failures,
        "tech_fail_rate": rate,
        "stop_tech_failure": bool(rate is not None and rate > limit),
        "limit": limit,
    }
