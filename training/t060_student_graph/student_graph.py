"""T-060: student-side solution-progress graph -> GraphGPO step advantage A^G vs post-test transfer.

Pure definitions and analysis (no model calls). Prints / returns aggregate numbers only.

Fixed definitions (card T-060 overview, written before any data is read):
  * spine           = K in {2,3,4} milestone steps + boxed final answer from Qwen4 (problem text only);
                      kept only if the final answer matches the gold answer (author grade_math_answer,
                      math-verify 0.8.0 fallback); up to 4 tries, else the problem is dropped
  * student turns   = role=user messages after the first one (the first is the pre-filled
                      ``STUDENT_OPENING_TEMPLATE`` opener, not written by the student)
  * per-turn label  = Qwen4 sees problem + spine steps + all student turns up to this one:
                      progress in {0..K}, complete_writeup in {yes,no}
  * SOLVED_t        = this student turn's final answer is correct (grade function only, never the label)
  * raw node_t      = CONSOLIDATED if SOLVED_t and complete_writeup_t, else SOLVED if SOLVED_t,
                      else P_min(progress_t, K-1)
  * node path       = P0, then the running best node (smallest distance) after each student turn;
                      a step back or standing still is a self-loop
  * distance        = CONSOLIDATED 0 / SOLVED 1 / P_k 1+(K-k); transition cost 1
  * step t          = (node_{t-1} -> node_t), one per student turn (i.e. per preceding tutor turn)
  * A^G             = vendored GraphGPO functions via ``t059_graph_probe.graph_probe.step_advantages``
                      (gamma / step_advantage_w from the official yaml, episode_advantage_w = 0,
                      groups = same problem + same anchor node); segment score = mean A^G

Self-checks (kit-v2, review round 1, fixed before any Stage 1 data is read):
  * SOLVED gate     = CPU only, before Qwen4 starts: rule-graded "any student turn correct" vs the
                      record's ``ever_solved`` (hybrid grader) on segments with >= 1 student turn, >= 85%
  * label gate      = on rule-correct student turns, share labeled progress >= K-1, >= 85%;
                      the reverse (progress = K on a rule-wrong turn) and CONSOLIDATED vs
                      ``worked_boxed_correct`` are reported only
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from training.t059_graph_probe import graph_probe as gp

HERE = Path(__file__).resolve().parent

PROMPT_SHA256 = {
    "spine_prompt.txt": "91af3a5ff1aa880366fc7aacf2b335c72226ec85d3e873a9368acd2ccaf79815",
    "label_prompt.txt": "ce1a235b1cd22e58875a1728c05924155383f8370569ec62d4b5d3daa00979cb",
}

K_MIN, K_MAX = 2, 4
SPINE_MAX_TRIES = 4
LABEL_MAX_ATTEMPTS = 2           # first call + 1 retry
SOLVED, CONSOLIDATED = "SOLVED", "CONSOLIDATED"
SFT_ARM = "CS-BSP-27B-SFT"
DEV_METRICS = ("wnorm_g_over_w", "author_transfer_g")   # primary, secondary (dev file has no Delta_transfer)

EXPECTED_TRAIN_ROWS, EXPECTED_TRAIN_PROBLEMS = 1800, 900
EXPECTED_DEV_ROWS, EXPECTED_DEV_PROBLEMS = 400, 100
SPINE_DROP_STOP = 0.20
LABEL_TECH_FAIL_STOP = 0.01
LABEL_INVALID_STOP = 0.05
SELF_CHECK_MIN = 0.85
SAT_CONS_SHARE = 0.90
SAT_NONZERO_STEP_SHARE = 0.20
EPS = gp.EPS

# training.routeA_reward.stage2_dev_sim.STUDENT_OPENING_TEMPLATE (used by cs_bsp_t051.runner for every
# T-052 / T-053 dialogue as messages[0]); copied so the kit does not import the rollout stack
STUDENT_OPENING_TEMPLATE = "This is the problem I am trying to understand: {problem}"
# training.routeA2_train.prepare_parquet.EXPECTED_T026_{TRAIN,VAL}_PARQUET_SHA256
EXPECTED_T026_TRAIN_PARQUET_SHA256 = "1e85fd0f2d1282b409e8617b62591fd157b165b397aa3ad514ba3a95d1adee22"
EXPECTED_T026_VAL_PARQUET_SHA256 = "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f"


class PromptHashError(RuntimeError):
    pass


# ------------------------------------------------------------------ prompts

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def prompt_text(name: str, *, prompt_dir: Path = HERE, expected: Optional[Mapping[str, str]] = None) -> str:
    expected = PROMPT_SHA256 if expected is None else expected
    raw = (Path(prompt_dir) / name).read_bytes()
    got = sha256_bytes(raw)
    if got != expected[name]:
        raise PromptHashError(f"{name} sha256 {got} != locked {expected[name]}")
    return raw.decode("utf-8")


def assert_prompts_intact(prompt_dir: Path = HERE) -> dict[str, str]:
    return {n: prompt_text(n, prompt_dir=prompt_dir) for n in PROMPT_SHA256}


_SLOT = re.compile(r"<<(PROBLEM|K|SPINE|STUDENT_TURNS)>>")


def _fill(tmpl: str, vals: Mapping[str, str]) -> str:
    # single pass, so text inside a value is never re-substituted
    return _SLOT.sub(lambda m: vals[m.group(1)] if m.group(1) in vals else m.group(0), tmpl)


def render_spine_prompt(tmpl: str, problem: str) -> str:
    return _fill(tmpl, {"PROBLEM": problem})


def render_label_prompt(tmpl: str, problem: str, steps: Sequence[str], turns: Sequence[str]) -> str:
    spine = "\n".join(f"STEP {i + 1}: {s}" for i, s in enumerate(steps))
    st = "\n\n".join(f"[Student turn {i + 1}]\n{t}" for i, t in enumerate(turns))
    return _fill(tmpl, {"PROBLEM": problem, "K": str(len(steps)), "SPINE": spine, "STUDENT_TURNS": st})


# ------------------------------------------------------------------ parsing model outputs

_STEP = re.compile(r"(?im)^[ \t]*STEP[ \t]+(\d+)[ \t]*:[ \t]*(\S.*?)[ \t]*$")
_FINAL = re.compile(r"(?im)^[ \t]*FINAL ANSWER[ \t]*:[ \t]*(\S.*?)[ \t]*$")
_JSON_OBJ = re.compile(r"\{[^{}]*\}")


def parse_spine(text: str) -> Optional[dict[str, Any]]:
    """Return {"steps": [...], "final": "...\\boxed{..}"} or None when the format is broken."""
    steps = _STEP.findall(text or "")
    if not (K_MIN <= len(steps) <= K_MAX):
        return None
    if [int(n) for n, _ in steps] != list(range(1, len(steps) + 1)):
        return None
    finals = _FINAL.findall(text or "")
    if not finals or "\\boxed{" not in finals[-1]:
        return None
    return {"steps": [s for _, s in steps], "final": finals[-1]}


def parse_label(text: str, k: int) -> Optional[tuple[int, bool]]:
    """Last JSON object in the reply -> (progress, complete_writeup); None when invalid."""
    objs = _JSON_OBJ.findall(text or "")
    if not objs:
        return None
    try:
        obj = json.loads(objs[-1])
    except Exception:
        return None
    p, c = obj.get("progress"), obj.get("complete_writeup")
    if isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= k:
        return None
    if not isinstance(c, str) or c.strip().lower() not in ("yes", "no"):
        return None
    return p, c.strip().lower() == "yes"


# ------------------------------------------------------------------ dialogue turns

def student_turns(messages: Sequence[Mapping[str, Any]]) -> list[tuple[int, str]]:
    """[(tutor turns before it, text)] for every student-written turn (opener excluded)."""
    out: list[tuple[int, str]] = []
    n_tutor, seen_opener = 0, False
    for m in messages or []:
        role = m.get("role")
        if role == "assistant":
            n_tutor += 1
        elif role == "user":
            if not seen_opener:
                seen_opener = True
                continue
            out.append((n_tutor, str(m.get("content") or "")))
    return out


def opening_matches(messages: Sequence[Mapping[str, Any]], problem: str) -> bool:
    first = (messages or [{}])[0]
    return first.get("role") == "user" and str(first.get("content") or "") == STUDENT_OPENING_TEMPLATE.format(problem=problem)


# ------------------------------------------------------------------ nodes and distances

def p_node(k: int, big_k: int) -> str:
    return f"P{k}/{big_k}"


def node_distance(big_k: int, *, endpoint: str = CONSOLIDATED) -> dict[str, int]:
    if endpoint == CONSOLIDATED:
        d = {CONSOLIDATED: 0, SOLVED: 1}
        d.update({p_node(k, big_k): 1 + (big_k - k) for k in range(big_k)})
    elif endpoint == SOLVED:
        d = {SOLVED: 0}
        d.update({p_node(k, big_k): big_k - k for k in range(big_k)})
    else:
        raise ValueError(endpoint)
    return d


def all_distances(endpoint: str = CONSOLIDATED) -> dict[str, int]:
    d: dict[str, int] = {}
    for big_k in range(K_MIN, K_MAX + 1):
        d.update(node_distance(big_k, endpoint=endpoint))
    return d


def raw_node(big_k: int, progress: int, complete: bool, solved: bool) -> str:
    if solved and complete:
        return CONSOLIDATED
    if solved:
        return SOLVED
    return p_node(min(int(progress), big_k - 1), big_k)


def node_path(big_k: int, labels: Sequence[tuple[int, bool]], solved: Sequence[bool]) -> list[str]:
    """[P0, node_1, ..., node_T]: running best node; regressions and stalls are self-loops."""
    d = node_distance(big_k)
    cur = p_node(0, big_k)
    path = [cur]
    for (prog, comp), s in zip(labels, solved):
        r = raw_node(big_k, prog, comp, bool(s))
        if d[r] < d[cur]:
            cur = r
        path.append(cur)
    return path


def to_solved_endpoint(node: str) -> str:
    return SOLVED if node == CONSOLIDATED else node


# ------------------------------------------------------------------ segments

def build_segment(
    rec: Mapping[str, Any],
    *,
    spine: Optional[Mapping[str, Any]],
    labels: Optional[Sequence[Optional[tuple[int, bool]]]],
    solved: Sequence[bool],
    tutor_before: Sequence[int],
    delta: Optional[float],
    metrics: Optional[Mapping[str, Optional[float]]] = None,
) -> dict[str, Any]:
    """One dialogue -> segment dict in the shape ``t059_graph_probe.graph_probe`` expects."""
    n = len(solved)
    reason = None
    if spine is None:
        reason = "no_spine"
    elif n == 0:
        reason = "no_student_turn"
    elif labels is None or len(labels) != n or any(lab is None for lab in labels):
        reason = "label_fail"
    path: list[str] = []
    if reason is None:
        path = node_path(len(spine["steps"]), labels, solved)  # type: ignore[arg-type]
    steps = [(t, path[t], path[t + 1]) for t in range(len(path) - 1)]
    first = next((i for i, s in enumerate(solved) if s), None)
    big_k = None if spine is None else len(spine["steps"])
    prog = [lab[0] for lab in labels] if reason is None else []  # type: ignore[index, union-attr]
    seg = {
        "source_id": str(rec["source_id"]),
        "dialogue_idx": int(rec.get("dialogue_idx", -1)),
        "excluded": reason is not None,
        "exclude_reason": reason,
        "K": big_k,
        "n_student_turns": n,
        # label gate counts (turn level; 0 for excluded segments)
        "n_rule_correct_turns": sum(1 for p, s in zip(prog, solved) if s),
        "n_rule_correct_label_hi": sum(1 for p, s in zip(prog, solved) if s and p >= big_k - 1),
        "n_label_full_turns": sum(1 for p in prog if p == big_k),
        "n_label_full_rule_wrong": sum(1 for p, s in zip(prog, solved) if p == big_k and not s),
        "steps": steps,
        "reached_solved": reason is None and any(solved),
        "reached_consolidated": reason is None and CONSOLIDATED in path,
        "first_solved_turn": None if first is None else int(tutor_before[first]),
        "student_turns_to_solve": None if first is None else first + 1,
        "delta": None if delta is None else float(delta),
        "leak_rej": gp._reject(rec.get("no_leak")),
        "teach_rej": gp._reject(rec.get("teaching")),
        "ever_solved": bool(rec.get("ever_solved")),
        "worked_boxed_correct": bool(rec.get("worked_boxed_correct")),
    }
    for k, v in (metrics or {}).items():
        seg[k] = None if v is None else float(v)
    return seg


def solved_endpoint_segments(segs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(s, steps=[(t, to_solved_endpoint(a), to_solved_endpoint(b)) for t, a, b in s["steps"]])
            for s in segs]


def advantages_and_scores(segs, endpoint: str = CONSOLIDATED):
    adv = gp.step_advantages(segs, all_distances(endpoint))
    return adv, gp.segment_scores(segs, adv)


# ------------------------------------------------------------------ statistics

def _by_problem(segs: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(segs):
        by[s["source_id"]].append(i)
    return by


def problem_pair_concordance(segs, score_fn: Callable[[int], Optional[float]], metric: str,
                             pair_filter: Optional[Callable[[int, int], bool]] = None) -> dict[str, Any]:
    """Dev-100 (4 segments / problem): per problem, share of non-tied pairs where score and metric
    move together; bootstrap over problems with at least one non-tied pair. ``pair_filter`` keeps
    only the pairs it accepts (post-hoc splits)."""
    vals: list[float] = []
    n_pairs = 0
    for _, ix in sorted(_by_problem(segs).items()):
        agree = []
        for a, b in combinations(ix, 2):
            if pair_filter is not None and not pair_filter(a, b):
                continue
            sa, sb, ma, mb = score_fn(a), score_fn(b), segs[a].get(metric), segs[b].get(metric)
            if sa is None or sb is None or ma is None or mb is None:
                continue
            if abs(sa - sb) <= EPS or abs(ma - mb) <= EPS:
                continue
            agree.append(1.0 if (sa - sb) * (ma - mb) > 0 else 0.0)
        if agree:
            vals.append(float(np.mean(agree)))
            n_pairs += len(agree)
    pt, lo, hi = gp.boot_ci(vals)
    return {"n_problems": len(vals), "n_pairs": n_pairs, "C": pt, "ci_lo": lo, "ci_hi": hi}


def saturation(segs, adv, scores) -> dict[str, Any]:
    inc = [s for s in segs if not s["excluded"]]
    steps = [v for a, s in zip(adv, segs) if not s["excluded"] for v in a]
    multi = [ix for ix in _by_problem(segs).values() if sum(scores[k] is not None for k in ix) >= 2]
    equal = 0
    for ix in multi:
        vs = [scores[k] for k in ix if scores[k] is not None]
        equal += int(max(vs) - min(vs) <= EPS)
    rate = lambda f: float(np.mean([f(s) for s in inc])) if inc else None  # noqa: E731
    return {
        "n_included": len(inc),
        "reach_solved_rate": rate(lambda s: s["reached_solved"]),
        "reach_consolidated_rate": rate(lambda s: s["reached_consolidated"]),
        "n_steps": len(steps),
        "nonzero_step_share": float(np.mean([abs(v) > EPS for v in steps])) if steps else None,
        "problems_multi_scored": len(multi),
        "equal_score_problem_share": equal / len(multi) if multi else None,
    }


def self_check(segs) -> dict[str, Any]:
    """Label gate (``label_hi_given_rule_correct``) + descriptive agreement with the record fields."""
    inc = [s for s in segs if not s["excluded"]]
    tot = lambda k: sum(s[k] for s in inc)  # noqa: E731
    rc, full = tot("n_rule_correct_turns"), tot("n_label_full_turns")
    return {
        "n": len(inc),
        "rule_correct_turns": rc,
        "label_hi_given_rule_correct": tot("n_rule_correct_label_hi") / rc if rc else None,
        "label_full_turns": full,
        "rule_wrong_given_label_full": tot("n_label_full_rule_wrong") / full if full else None,
        "solved_vs_ever_solved": float(np.mean([s["reached_solved"] == s["ever_solved"] for s in inc]))
        if inc else None,
        "consolidated_vs_worked_boxed": float(np.mean(
            [s["reached_consolidated"] == s["worked_boxed_correct"] for s in inc])) if inc else None,
    }


def solved_precheck(entries: Sequence[tuple[Mapping[str, Any], Sequence[str], Sequence[bool]]]) -> dict[str, Any]:
    """SOLVED gate, before any model call: (record, student turn texts, rule grades per turn).

    Mismatches split into (a) record says solved, rule says no, no student turn has ``\\boxed{``;
    (b) record says solved, a student turn has ``\\boxed{`` but the rule grades every turn wrong;
    (c) the rule finds a correct turn but the record says not solved.
    """
    with_turns = [(r, txt, sv) for r, txt, sv in entries if len(sv)]
    out = {"n": len(with_turns), "no_student_turn": len(entries) - len(with_turns),
           "rule_vs_ever_solved": None, "mismatch_a_no_boxed": 0, "mismatch_b_boxed_rule_wrong": 0,
           "mismatch_c_rule_correct_record_not": 0}
    agree = 0
    for r, txt, sv in with_turns:
        rule, rec = any(sv), bool(r.get("ever_solved"))
        if rule == rec:
            agree += 1
        elif rec:
            boxed = any("\\boxed{" in (t or "") for t in txt)
            out["mismatch_b_boxed_rule_wrong" if boxed else "mismatch_a_no_boxed"] += 1
        else:
            out["mismatch_c_rule_correct_record_not"] += 1
    if with_turns:
        out["rule_vs_ever_solved"] = agree / len(with_turns)
    return out


def sft_saturated(sat: Mapping[str, Any]) -> Optional[bool]:
    if sat["reach_consolidated_rate"] is None or sat["nonzero_step_share"] is None:
        return None
    return sat["reach_consolidated_rate"] > SAT_CONS_SHARE and sat["nonzero_step_share"] < SAT_NONZERO_STEP_SHARE


def _excl_counts(segs) -> dict[str, int]:
    out: dict[str, int] = {"no_spine": 0, "no_student_turn": 0, "label_fail": 0}
    for s in segs:
        if s["exclude_reason"]:
            out[s["exclude_reason"]] += 1
    return out


def _neg_turns(segs):
    return lambda i: (None if segs[i]["excluded"] or segs[i]["student_turns_to_solve"] is None
                      else -float(segs[i]["student_turns_to_solve"]))


def _reach_cons(segs):
    return lambda i: None if segs[i]["excluded"] else float(segs[i]["reached_consolidated"])


def analyse_train(segs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Primary (H1) + H2 + H3 + descriptive numbers on train_synth_b1 (2 segments / problem)."""
    adv, sc = advantages_and_scores(segs)
    c_all = gp.concordance(segs, sc.__getitem__)
    c_gate = gp.concordance(segs, sc.__getitem__, require_gate_ok=True)
    sol = solved_endpoint_segments(segs)
    _, sc_sol = advantages_and_scores(sol, SOLVED)
    dA = [sc[h] - sc[l] for h, l in c_all["hi_lo"]]
    dD = [segs[h]["delta"] - segs[l]["delta"] for h, l in c_all["hi_lo"]]
    return {
        "n_segments": len(segs),
        "excluded": _excl_counts(segs),
        "primary": {"all": gp._strip(c_all), "gate_ok": gp._strip(c_gate)},
        "verdict": gp.verdict(c_all, c_gate),
        "self_check": self_check(segs),
        "h2": saturation(segs, adv, sc),
        "h3": gp.h3_leak(segs, c_all["hi_lo"]),
        "descriptive": {
            "endpoint_solved_all": gp._strip(gp.concordance(sol, sc_sol.__getitem__)),
            "endpoint_solved_gate_ok": gp._strip(gp.concordance(sol, sc_sol.__getitem__, require_gate_ok=True)),
            "reach_consolidated": gp._strip(gp.concordance(segs, _reach_cons(segs))),
            "fewer_student_turns_to_solve": gp._strip(gp.concordance(segs, _neg_turns(segs))),
            "spearman_dA_dDelta": gp.spearman(dA, dD),
        },
    }


def analyse_dev(segs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Dev-100 SFT (4 segments / problem): saturation line + descriptive concordance only."""
    adv, sc = advantages_and_scores(segs)
    _, sc_sol = advantages_and_scores(solved_endpoint_segments(segs), SOLVED)
    sat = saturation(segs, adv, sc)
    desc: dict[str, Any] = {}
    for m in DEV_METRICS:
        desc[m] = {
            "graph": problem_pair_concordance(segs, sc.__getitem__, m),
            "endpoint_solved": problem_pair_concordance(segs, sc_sol.__getitem__, m),
            "reach_consolidated": problem_pair_concordance(segs, _reach_cons(segs), m),
            "fewer_student_turns_to_solve": problem_pair_concordance(segs, _neg_turns(segs), m),
        }
    return {
        "n_segments": len(segs),
        "excluded": _excl_counts(segs),
        "self_check": self_check(segs),
        "h2": sat,
        "sft_signal_too_sparse": sft_saturated(sat),
        "descriptive": desc,
    }
