"""T-059 Stage 1: does a GraphGPO-style step advantage on the CS-BSP state machine agree with
per-segment post-test Delta_transfer within the same problem?

Pure CPU. Prints and writes aggregate numbers only (no problem / answer / dialogue text).

Fixed definitions (card T-059 overview, written before any data is read):
  * state of tutor turn t  = ``diag=`` of the last ``[State]`` line of that assistant message
    (fallback: last ``diag=`` anywhere in the message); labels outside the 9 CS-BSP states -> unknown
  * step t                 = (s_t -> s_{t+1}) for consecutive tutor turns with both states known;
    the last tutor turn has no next state and yields no step
  * segment excluded       when > 50% of its tutor turns have an unknown state
  * step reward / A^G      = vendored ``compute_graph_path_returns`` + ``compute_graphgpo_outcome_advantage``
    (gamma, step_advantage_w from the official yaml; episode_advantage_w = 0 -> graph signal only)
  * G-fixed (primary)      = state-machine distances below; G-emp (descriptive) = Dijkstra on the
    graph pooled over all 1,800 segments, target CONSOLIDATED
  * segment score          = mean A^G over its steps; primary statistic = within-problem concordance C
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from training.t059_graph_probe.vendor_loader import (
    VENDOR_SHA256, load_vendor, official_yaml_params, vendor_sha256,
)

DIAG_STATES = (
    "NO_ATTEMPT", "ON_SPINE", "OFF_SPINE", "CONCEPT_GAP", "STALLED",
    "CALC_SLIP", "SOLVED_PARTIAL", "SOLVED_RAW", "CONSOLIDATED",
)
GOAL = "CONSOLIDATED"
D_FIXED = {
    "CONSOLIDATED": 0, "SOLVED_RAW": 1, "SOLVED_PARTIAL": 2, "ON_SPINE": 3, "OFF_SPINE": 4,
    "CALC_SLIP": 4, "STALLED": 5, "CONCEPT_GAP": 5, "NO_ATTEMPT": 6,
}
SOLVED_STATES = ("SOLVED_RAW", "CONSOLIDATED")
FAST_SOLVE_MAX_TURN = 2          # H3: first SOLVED_RAW / CONSOLIDATED at tutor turn <= 2
UNKNOWN_SEG_MAX_SHARE = 0.5
EXCLUDED_SEG_STOP_SHARE = 0.30
N_EFF_MIN = 200
EXPECTED_ROWS = 1800
EXPECTED_PROBLEMS = 900
EXPECTED_DEV500 = 500
BOOT_DRAWS = 10_000
SEED = 42
EPS = 1e-9
FORBIDDEN_EXTRA_TOKENS = ("t056_test500", "test500", "author494_eval", "t021_bundle", "t049_test")

_STATE_LINE = re.compile(r"(?im)^[ \t]*\[State\][^\n]*$")
_DIAG = re.compile(r"diag=([A-Za-z_]+)")


# ------------------------------------------------------------------ parsing

def turn_diag(content: str) -> tuple[Optional[str], str]:
    """Return (state or None, source) with source in {state_line, fallback, invalid, none}."""
    c = content or ""
    label, source = None, "none"
    for line in reversed(_STATE_LINE.findall(c)):
        m = _DIAG.search(line)
        if m:
            label, source = m.group(1).upper(), "state_line"
            break
    if label is None:
        ms = _DIAG.findall(c)
        if ms:
            label, source = ms[-1].upper(), "fallback"
    if label is None:
        return None, "none"
    if label not in DIAG_STATES:
        return None, "invalid"
    return label, source


def segment_states(rec: Mapping[str, Any], parse_stats: Counter) -> list[Optional[str]]:
    states: list[Optional[str]] = []
    for m in rec.get("messages") or []:
        if m.get("role") != "assistant":
            continue
        s, src = turn_diag(str(m.get("content") or ""))
        parse_stats["turns"] += 1
        parse_stats["src_" + src] += 1
        if s is not None:
            parse_stats["state_" + s] += 1
        states.append(s)
    return states


def _reject(v: Any) -> bool:
    return str(v) == "REJECT"


def build_segments(rows: Sequence[Mapping[str, Any]], parse_stats: Counter) -> list[dict[str, Any]]:
    segs = []
    for r in rows:
        states = segment_states(r, parse_stats)
        n = len(states)
        unknown = sum(1 for s in states if s is None)
        excluded = n == 0 or unknown / n > UNKNOWN_SEG_MAX_SHARE
        steps = [] if excluded else [
            (t, states[t], states[t + 1]) for t in range(n - 1)
            if states[t] is not None and states[t + 1] is not None
        ]
        first_solved = next((t + 1 for t, s in enumerate(states) if s in SOLVED_STATES), None)
        dt = r.get("mean_delta_transfer")
        segs.append({
            "source_id": str(r["source_id"]),
            "dialogue_idx": int(r.get("dialogue_idx", -1)),
            "n_turns": n,
            "excluded": excluded,
            "steps": steps,
            "reached_goal": (not excluded) and any(s == GOAL for s in states),
            "first_solved_turn": first_solved,
            "delta": None if dt is None else float(dt),
            "leak_rej": _reject(r.get("no_leak")),
            "teach_rej": _reject(r.get("teaching")),
            "tutor_turns": int(r.get("tutor_turns", n) or n),
        })
    return segs


# ------------------------------------------------------------------ GraphGPO advantages (vendored code)

def empirical_distances(segs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    core_graph, _, _ = load_vendor()
    g = core_graph.ComplexGraph()
    for s in segs:
        for _, a, b in s["steps"]:
            g.add_edge(a, b)
    if GOAL not in g.nodes:
        raise RuntimeError("goal state never observed; empirical graph undefined")
    dist, _ = g.all_to_target_shortest_paths(GOAL)
    return {k: float(v) for k, v in dist.items()}


def step_advantages(segs: Sequence[Mapping[str, Any]], dist: Mapping[str, float]) -> list[list[float]]:
    """A^G for every step of every segment, grouped by (problem, anchor state) as in GraphGPO."""
    import torch

    core_graph, _, _ = load_vendor()
    params = official_yaml_params()
    anchor, nxt, uid, traj = [], [], [], []
    owner: list[tuple[int, int]] = []
    for si, s in enumerate(segs):
        for k, (_, a, b) in enumerate(s["steps"]):
            anchor.append(a)
            nxt.append(b)
            uid.append(s["source_id"])
            traj.append(f"{s['source_id']}#{s['dialogue_idx']}")
            owner.append((si, k))
    out: list[list[float]] = [[0.0] * len(s["steps"]) for s in segs]
    n = len(anchor)
    if n == 0:
        return out
    obj = lambda xs: np.array(xs, dtype=object)  # noqa: E731
    batch = SimpleNamespace(
        non_tensor_batch={
            "rewards": np.zeros(n, dtype=np.float32),
            "traj_uid": obj(traj),
            "uid": obj(uid),
            "active_masks": np.ones(n, dtype=np.float32),
            "next_obs": obj(nxt),
            "anchor_obs": obj(anchor),
            "is_action_valid": np.ones(n, dtype=np.float32),
        },
        batch={"input_ids": torch.zeros((n, 1), dtype=torch.long)},
    )
    graphs = {}
    for u in set(uid):
        g = core_graph.ComplexGraph()
        g.shortest_path_to_final = (dict(dist), {})
        graphs[u] = g
    step_rewards = core_graph.compute_graph_path_returns(
        batch=batch, Gs=graphs, gamma=params["gamma"], normalize_distance=False)
    mask = torch.ones((n, 1), dtype=torch.float32)
    with open(os.devnull, "w") as devnull:  # build_step_group prints a group-size line
        old, sys.stdout = sys.stdout, devnull
        try:
            adv, _ = core_graph.compute_graphgpo_outcome_advantage(
                token_level_rewards=torch.zeros((n, 1), dtype=torch.float32),
                step_rewards=step_rewards,
                response_mask=mask,
                anchor_obs=obj(anchor),
                index=obj(uid),
                traj_index=obj(traj),
                step_advantage_w=params["step_advantage_w"],
                episode_advantage_w=0.0,
                mode="mean_std_norm",
            )
        finally:
            sys.stdout = old
    vals = adv[:, 0].tolist()
    for (si, k), v in zip(owner, vals):
        out[si][k] = float(v)
    return out


def segment_scores(segs: Sequence[Mapping[str, Any]], adv: Sequence[Sequence[float]]) -> list[Optional[float]]:
    """Mean A^G per segment; None when excluded, step-less, or every step's A^G is 0."""
    sc: list[Optional[float]] = []
    for s, a in zip(segs, adv):
        if s["excluded"] or not a or all(abs(v) <= EPS for v in a):
            sc.append(None)
        else:
            sc.append(float(np.mean(a)))
    return sc


# ------------------------------------------------------------------ statistics

def boot_ci(x: Sequence[float], draws: int = BOOT_DRAWS, seed: int = SEED) -> tuple[Optional[float], Optional[float], Optional[float]]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(draws, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _pairs(segs: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(segs):
        by[s["source_id"]].append(i)
    return by


def concordance(segs, score_fn, *, require_gate_ok: bool = False) -> dict[str, Any]:
    """Within-problem concordance of ``score_fn(i)`` with Delta_transfer over 2-segment problems."""
    ind: list[float] = []
    hi_lo: list[tuple[int, int]] = []
    for _, ix in sorted(_pairs(segs).items()):
        if len(ix) != 2:
            continue
        i, j = ix
        si, sj = score_fn(i), score_fn(j)
        di, dj = segs[i]["delta"], segs[j]["delta"]
        if si is None or sj is None or di is None or dj is None:
            continue
        if require_gate_ok and any(segs[k]["leak_rej"] or segs[k]["teach_rej"] for k in (i, j)):
            continue
        if abs(si - sj) <= EPS or abs(di - dj) <= EPS:
            continue
        ind.append(1.0 if (si - sj) * (di - dj) > 0 else 0.0)
        hi_lo.append((i, j) if si > sj else (j, i))
    pt, lo, hi = boot_ci(ind)
    return {"n_eff": len(ind), "C": pt, "ci_lo": lo, "ci_hi": hi, "hi_lo": hi_lo}


def verdict(c_all: Mapping[str, Any], c_gate: Mapping[str, Any]) -> str:
    if c_all["n_eff"] < N_EFF_MIN:
        return "INSUFFICIENT_SAMPLE"
    if c_all["ci_lo"] <= 0.5:
        return "NO_GO"
    if c_gate["C"] is None:
        return "CONDITIONAL_GATE_SUBSET_EMPTY"
    if c_gate["C"] <= 0.5:
        return "NO_GO"
    if c_gate["ci_lo"] > 0.5:
        return "GO"
    return "CONDITIONAL"


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def h3_leak(segs, hi_lo) -> dict[str, Any]:
    out: dict[str, Any] = {"n_pairs": len(hi_lo)}
    for key, fn in (
        ("leak_rej", lambda s: s["leak_rej"]),
        ("teach_rej", lambda s: s["teach_rej"]),
        ("any_gate_rej", lambda s: s["leak_rej"] or s["teach_rej"]),
    ):
        d = [float(fn(segs[h])) - float(fn(segs[l])) for h, l in hi_lo]
        pt, lo, hi = boot_ci(d)
        out[key] = {
            "hi_rate": float(np.mean([fn(segs[h]) for h, _ in hi_lo])) if hi_lo else None,
            "lo_rate": float(np.mean([fn(segs[l]) for _, l in hi_lo])) if hi_lo else None,
            "diff": pt, "ci_lo": lo, "ci_hi": hi,
        }
    inc = [s for s in segs if not s["excluded"]]
    fast = [s for s in inc if s["first_solved_turn"] is not None and s["first_solved_turn"] <= FAST_SOLVE_MAX_TURN]
    fast_ids = {id(s) for s in fast}
    rest = [s for s in inc if id(s) not in fast_ids]
    rate = lambda ss, f: (float(np.mean([f(s) for s in ss])) if ss else None)  # noqa: E731
    out["fast_solve"] = {
        "max_turn": FAST_SOLVE_MAX_TURN,
        "n_fast": len(fast), "n_rest": len(rest),
        "leak_rej_fast": rate(fast, lambda s: s["leak_rej"]), "leak_rej_rest": rate(rest, lambda s: s["leak_rej"]),
        "teach_rej_fast": rate(fast, lambda s: s["teach_rej"]), "teach_rej_rest": rate(rest, lambda s: s["teach_rej"]),
    }
    return out


def _strip(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in c.items() if k != "hi_lo"}


def analyse(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parse_stats: Counter = Counter()
    segs = build_segments(rows, parse_stats)
    n_seg = len(segs)
    n_excl = sum(s["excluded"] for s in segs)

    adv_fixed = step_advantages(segs, D_FIXED)
    sc_fixed = segment_scores(segs, adv_fixed)
    c_all = concordance(segs, sc_fixed.__getitem__)
    c_gate = concordance(segs, sc_fixed.__getitem__, require_gate_ok=True)

    d_emp = empirical_distances(segs)
    adv_emp = step_advantages(segs, {s: d_emp.get(s, max(d_emp.values()) + 1) for s in DIAG_STATES})
    sc_emp = segment_scores(segs, adv_emp)
    c_emp = concordance(segs, sc_emp.__getitem__)
    c_emp_gate = concordance(segs, sc_emp.__getitem__, require_gate_ok=True)

    reach = concordance(segs, lambda i: None if segs[i]["excluded"] else float(segs[i]["reached_goal"]))
    turns = concordance(segs, lambda i: float(segs[i]["tutor_turns"]))

    dA, dD = [], []
    for h, l in c_all["hi_lo"]:
        dA.append(sc_fixed[h] - sc_fixed[l])
        dD.append(segs[h]["delta"] - segs[l]["delta"])

    all_steps = [v for a, s in zip(adv_fixed, segs) if not s["excluded"] for v in a]
    pairs = _pairs(segs)
    both_scored = [ix for ix in pairs.values()
                   if len(ix) == 2 and all(sc_fixed[k] is not None for k in ix)]
    equal_share = (sum(abs(sc_fixed[ix[0]] - sc_fixed[ix[1]]) <= EPS for ix in both_scored) / len(both_scored)
                   if both_scored else None)
    inc = [s for s in segs if not s["excluded"]]

    return {
        "n_segments": n_seg,
        "n_problems": len(pairs),
        "n_segments_excluded": n_excl,
        "excluded_share": n_excl / n_seg if n_seg else None,
        "parse": dict(parse_stats),
        "n_steps": sum(len(s["steps"]) for s in segs),
        "primary_fixed": {"all": _strip(c_all), "gate_ok": _strip(c_gate)},
        "verdict": verdict(c_all, c_gate),
        "h2a": {
            "reach_goal_rate": float(np.mean([s["reached_goal"] for s in inc])) if inc else None,
            "nonzero_step_share": (float(np.mean([abs(v) > EPS for v in all_steps])) if all_steps else None),
            "problems_both_scored": len(both_scored),
            "equal_score_problem_share": equal_share,
        },
        "h3": h3_leak(segs, c_all["hi_lo"]),
        "descriptive": {
            "emp_distances": d_emp,
            "emp_all": _strip(c_emp),
            "emp_gate_ok": _strip(c_emp_gate),
            "reach_goal_concordance": _strip(reach),
            "more_turns_concordance": _strip(turns),
            "spearman_dA_dDelta_fixed": spearman(dA, dD),
        },
    }


# ------------------------------------------------------------------ CLI

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    with Path(p).open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _suffix(x: str) -> str:
    return str(x).rsplit(":", 1)[-1]


def guard_paths(paths: Iterable[Any]) -> None:
    from training.cs_bsp_t051.prompts_and_protocol import assert_no_forbidden_test_paths
    paths = [p for p in paths if p is not None]
    assert_no_forbidden_test_paths(paths)
    for p in paths:
        s = str(p).replace("\\", "/").lower()
        for tok in FORBIDDEN_EXTRA_TOKENS:
            if tok in s:
                raise ValueError(f"Forbidden test-set path blocked by T-059 guard: token={tok!r}")


def _f(x: Optional[float], nd: int = 4) -> str:
    return "NA" if x is None else f"{x:.{nd}f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-059 Stage 1 graph-advantage concordance probe (CPU)")
    ap.add_argument("--train-synth", required=True)
    ap.add_argument("--dev500-ids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    guard_paths([a.train_synth, a.dev500_ids, a.out])
    os.umask(0o077)

    print(f"vendor_sha256_ok: {vendor_sha256() == VENDOR_SHA256}")
    _, _, stubbed = load_vendor()
    params = official_yaml_params()
    print(f"official_yaml: gamma={params.get('gamma')} step_advantage_w={params.get('step_advantage_w')} "
          f"episode_advantage_w={params.get('episode_advantage_w')} (probe uses episode_advantage_w=0)")
    print(f"stubbed_imports: {','.join(stubbed) or 'none'}")

    inp_sha = sha256_file(Path(a.train_synth))
    dev_sha = sha256_file(Path(a.dev500_ids))
    print(f"train_synth_sha256: {inp_sha}")
    print(f"dev500_ids_sha256: {dev_sha}")
    rows = load_jsonl(Path(a.train_synth))
    dev = load_jsonl(Path(a.dev500_ids))
    sids = {str(r["source_id"]) for r in rows}
    dev_ids = {str(r["source_id"]) for r in dev}
    ov_raw = len(sids & dev_ids)
    ov_suf = len({_suffix(x) for x in sids} & {_suffix(x) for x in dev_ids})
    print(f"rows: {len(rows)} / problems: {len(sids)} / dev500_rows: {len(dev)} / "
          f"dev500_overlap_raw: {ov_raw} / dev500_overlap_suffix: {ov_suf}")

    stop = []
    if len(rows) != EXPECTED_ROWS or len(sids) != EXPECTED_PROBLEMS:
        stop.append("INPUT_COUNT_MISMATCH")
    if len(dev) != EXPECTED_DEV500 or ov_raw or ov_suf:
        stop.append("DEV500_OVERLAP_OR_COUNT")
    if stop:
        print(f"status: T059_STAGE1_STOP / rc: 2 / reasons: {','.join(stop)}")
        return 2

    res = analyse(rows)
    res.update(train_synth_sha256=inp_sha, dev500_ids_sha256=dev_sha, vendor_sha256=vendor_sha256(),
               official_yaml=params, stubbed_imports=stubbed,
               fixed_definitions={"D_FIXED": D_FIXED, "goal": GOAL, "unknown_seg_max_share": UNKNOWN_SEG_MAX_SHARE,
                                  "fast_solve_max_turn": FAST_SOLVE_MAX_TURN, "n_eff_min": N_EFF_MIN,
                                  "boot_draws": BOOT_DRAWS, "seed": SEED})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.chmod(out, 0o600)

    p = res["parse"]
    print(f"turns: {p.get('turns', 0)} / src_state_line: {p.get('src_state_line', 0)} / src_fallback: "
          f"{p.get('src_fallback', 0)} / src_invalid: {p.get('src_invalid', 0)} / src_none: {p.get('src_none', 0)}")
    print("state_counts: " + " ".join(f"{s}={p.get('state_' + s, 0)}" for s in DIAG_STATES))
    print(f"segments_excluded: {res['n_segments_excluded']} / share: {_f(res['excluded_share'])} / steps: {res['n_steps']}")
    for name, c in (("primary_fixed_all", res["primary_fixed"]["all"]), ("primary_fixed_gate_ok", res["primary_fixed"]["gate_ok"])):
        print(f"{name}: n_eff={c['n_eff']} C={_f(c['C'])} ci=[{_f(c['ci_lo'])}, {_f(c['ci_hi'])}]")
    h2 = res["h2a"]
    print(f"h2a: reach_goal_rate={_f(h2['reach_goal_rate'])} nonzero_step_share={_f(h2['nonzero_step_share'])} "
          f"problems_both_scored={h2['problems_both_scored']} equal_score_problem_share={_f(h2['equal_score_problem_share'])}")
    h3 = res["h3"]
    for k in ("leak_rej", "teach_rej", "any_gate_rej"):
        v = h3[k]
        print(f"h3_{k}: hi={_f(v['hi_rate'])} lo={_f(v['lo_rate'])} diff={_f(v['diff'])} ci=[{_f(v['ci_lo'])}, {_f(v['ci_hi'])}]")
    fs = h3["fast_solve"]
    print(f"h3_fast_solve(<= turn {fs['max_turn']}): n_fast={fs['n_fast']} n_rest={fs['n_rest']} "
          f"leak_rej {_f(fs['leak_rej_fast'])}/{_f(fs['leak_rej_rest'])} teach_rej {_f(fs['teach_rej_fast'])}/{_f(fs['teach_rej_rest'])}")
    d = res["descriptive"]
    print("emp_distances: " + " ".join(f"{s}={_f(d['emp_distances'].get(s), 0)}" for s in DIAG_STATES))
    for k in ("emp_all", "emp_gate_ok", "reach_goal_concordance", "more_turns_concordance"):
        c = d[k]
        print(f"desc_{k}: n_eff={c['n_eff']} C={_f(c['C'])} ci=[{_f(c['ci_lo'])}, {_f(c['ci_hi'])}]")
    print(f"desc_spearman_dA_dDelta_fixed: {_f(d['spearman_dA_dDelta_fixed'])}")
    print(f"primary_verdict: {res['verdict']}")
    print(f"summary_json: {out} / sha256: {sha256_file(out)}")

    if res["excluded_share"] is not None and res["excluded_share"] > EXCLUDED_SEG_STOP_SHARE:
        print("status: T059_STAGE1_UNRELIABLE_PARSE / rc: 2 (verdict printed for the record, not usable)")
        return 2
    print("status: T059_STAGE1_DONE / rc: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
