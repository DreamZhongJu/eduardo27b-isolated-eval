"""T-062 core statistics (CPU only, no model calls).

Variance components / ICC, paired-delta half-width prediction, dropped-dialogue
group statistics, arithmetic upper bounds and within-problem partial correlations.
Everything here is numeric: no problem text, answer or dialogue content is ever
read into the outputs.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

Z95 = 1.96
DRAWS = 10000
SEED = 42

METRIC_KEYS = ("self", "author")
METRIC_FIELDS = {"self": "wnorm_g_over_w", "author": "author_transfer_g"}
METRIC_LABEL = {"self": "wnorm_g_over_w", "author": "author_transfer_g"}

ARM_ALIASES = ("arm_id", "condition", "arm", "model_id", "model")
PROBLEM_ALIASES = ("problem_id", "source_id", "prob_id", "orig_problem_id")
SEGMENT_ALIASES = ("dialogue_idx", "seg_idx", "segment_idx", "sample_idx", "rollout_idx")
VALID_ALIASES = {
    "self": ("wnorm_valid",),
    "author": ("author_transfer_valid",),
}
EVER_SOLVED_ALIASES = ("ever_solved",)
BOXED_ALIASES = ("worked_boxed_correct",)
TEACH_REJ_ALIASES = ("teach_rej", "teaching_rej", "teach_rejected")
LEAK_REJ_ALIASES = ("leak_rej", "leak_rejected")
TEACH_OK_ALIASES = ("teaching",)
LEAK_OK_ALIASES = ("no_leak",)
BUDGET_FLAG_ALIASES = (
    "token_budget_stop",
    "token_budget_hit",
    "hit_token_budget",
    "budget_truncated",
    "truncated_by_budget",
)
END_REASON_ALIASES = ("end_reason", "stop_reason", "finish_reason", "termination", "end_type")
PRESOLVE_TOKEN_ALIASES = (
    "student_tokens_before_solve",
    "pre_solve_student_tokens",
    "presolve_student_tokens",
    "tokens_before_solve",
    "student_tokens_presolve",
    "student_tokens_before_correct",
    "tokens_before_correct",
)

# Only fields whose name suggests free text are scanned by the leak guard; id/idx
# columns are excluded on purpose (ids are numbers, and are never emitted anyway).
TEXT_FIELD_HINTS = (
    "problem",
    "answer",
    "dialogue",
    "conversation",
    "response",
    "message",
    "content",
    "text",
    "thinking",
    "solution",
    "prompt",
    "turn",
    "reply",
)
ID_SUFFIXES = ("_id", "_idx", "_index", "_ids")

FORBIDDEN_PATH_TOKENS = (
    "t021_bundle",
    "t056_test500",
    "test500",
    "author494",
    "t049_test_sw",
    "t049_sw",
    "test_set",
    "testset",
)

EXPECTED_ROWS = 800
EXPECTED_ARMS = ("CS-BSP-27B-SFT", "C7_edu27b")
EXPECTED_PROBLEMS = 100
EXPECTED_SEGMENTS = 4

_TRUE_WORDS = {"true", "1", "yes", "y", "t", "ok", "pass", "passed", "accept", "accepted"}
_FALSE_WORDS = {
    "false",
    "0",
    "no",
    "n",
    "f",
    "rej",
    "reject",
    "rejected",
    "fail",
    "failed",
    "none",
    "null",
    "",
}


class PreflightStop(RuntimeError):
    """Hard stop: the card's preflight line was hit."""

    def __init__(self, reason: str, missing: Sequence[str] = ()) -> None:
        super().__init__(reason)
        self.reason = reason
        self.missing = list(missing)


@dataclass
class FieldMap:
    arm: str
    problem: str
    segment: str | None
    metric_self: str
    metric_author: str
    valid_self: str | None
    valid_author: str | None
    ever_solved: str | None
    boxed: str | None
    teach: str | None
    leak: str | None
    gate_convention: str | None
    budget_flag: str | None
    end_reason: str | None
    presolve_tokens: str | None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class Preflight:
    rows: int
    arms: dict[str, int]
    n_problems: int
    segments_per_arm: dict[str, dict[int, int]]
    field_map: FieldMap
    keys: list[str]
    missing_required: list[str] = field(default_factory=list)
    missing_task2: list[str] = field(default_factory=list)
    missing_task3: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "arms": dict(self.arms),
            "n_problems": self.n_problems,
            "segments_per_arm": {
                arm: sorted(set(counts.values())) for arm, counts in self.segments_per_arm.items()
            },
            "field_map": self.field_map.as_dict(),
            "missing_required": list(self.missing_required),
            "missing_task2": list(self.missing_task2),
            "missing_task3": list(self.missing_task3),
            "n_keys": len(self.keys),
        }


# --------------------------------------------------------------------------- io


def read_jsonl(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise PreflightStop(f"input file not found: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PreflightStop(f"line {lineno} is not valid JSON: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise PreflightStop(f"line {lineno} is not a JSON object")
            rows.append(obj)
    return rows


def assert_not_test_path(path: str | os.PathLike[str]) -> None:
    low = str(path).lower().replace("\\", "/")
    for token in FORBIDDEN_PATH_TOKENS:
        if token in low:
            raise PreflightStop(f"refusing to read a test-set path (matched '{token}'): {path}")


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def write_private_json(path: str | os.PathLike[str], obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(jsonable(obj), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(str(p), 0o600)
    except OSError:  # pragma: no cover - platform dependent
        pass
    return p


def make_private_dir(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(str(p), 0o700)
    except OSError:  # pragma: no cover - platform dependent
        pass
    return p


# ------------------------------------------------------------------- field logic


def _first_present(keys: Iterable[str], aliases: Sequence[str]) -> str | None:
    present = set(keys)
    for name in aliases:
        if name in present:
            return name
    return None


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_WORDS:
            return True
        if low in _FALSE_WORDS:
            return False
    raise PreflightStop(f"field '{field_name}' has a value that is neither boolean-like nor known")


def _as_float(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return float("nan")
    return float("nan")


def resolve_fields(records: Sequence[dict[str, Any]]) -> FieldMap:
    if not records:
        raise PreflightStop("input file has no rows")
    keys: set[str] = set()
    for rec in records:
        keys.update(rec.keys())
    missing_required = [name for name in METRIC_FIELDS.values() if name not in keys]
    if missing_required:
        raise PreflightStop(
            "required metric field(s) missing", missing=missing_required
        )
    arm = _first_present(keys, ARM_ALIASES)
    if arm is None:
        raise PreflightStop("no arm/condition field", missing=list(ARM_ALIASES))
    problem = _first_present(keys, PROBLEM_ALIASES)
    if problem is None:
        raise PreflightStop("no problem id field", missing=list(PROBLEM_ALIASES))

    teach_rej = _first_present(keys, TEACH_REJ_ALIASES)
    leak_rej = _first_present(keys, LEAK_REJ_ALIASES)
    teach_ok = _first_present(keys, TEACH_OK_ALIASES)
    leak_ok = _first_present(keys, LEAK_OK_ALIASES)
    if teach_rej and leak_rej:
        convention = "reject_flags"
        teach, leak = teach_rej, leak_rej
    elif teach_ok and leak_ok:
        convention = "ok_flags"
        teach, leak = teach_ok, leak_ok
    else:
        convention = None
        teach = teach_rej or teach_ok
        leak = leak_rej or leak_ok

    fmap = FieldMap(
        arm=arm,
        problem=problem,
        segment=_first_present(keys, SEGMENT_ALIASES),
        metric_self=METRIC_FIELDS["self"],
        metric_author=METRIC_FIELDS["author"],
        valid_self=_first_present(keys, VALID_ALIASES["self"]),
        valid_author=_first_present(keys, VALID_ALIASES["author"]),
        ever_solved=_first_present(keys, EVER_SOLVED_ALIASES),
        boxed=_first_present(keys, BOXED_ALIASES),
        teach=teach,
        leak=leak,
        gate_convention=convention,
        budget_flag=_first_present(keys, BUDGET_FLAG_ALIASES),
        end_reason=_first_present(keys, END_REASON_ALIASES),
        presolve_tokens=_first_present(keys, PRESOLVE_TOKEN_ALIASES),
    )

    field_names = (
        fmap.arm,
        fmap.problem,
        fmap.segment,
        fmap.metric_self,
        fmap.metric_author,
        fmap.valid_self,
        fmap.valid_author,
        fmap.ever_solved,
        fmap.boxed,
        fmap.teach,
        fmap.leak,
        fmap.budget_flag,
        fmap.end_reason,
        fmap.presolve_tokens,
    )
    for name in field_names:
        if not isinstance(name, str):
            continue
        absent = sum(1 for rec in records if name not in rec)
        if absent:
            raise PreflightStop(
                f"field '{name}' is absent in {absent} row(s)", missing=[name]
            )
    return fmap


def preflight(records: Sequence[dict[str, Any]]) -> Preflight:
    fmap = resolve_fields(records)
    if len(records) != EXPECTED_ROWS:
        raise PreflightStop(f"row count is {len(records)}, expected {EXPECTED_ROWS}")

    arms: dict[str, int] = {}
    per_arm: dict[str, dict[Any, int]] = {}
    for rec in records:
        arm = rec.get(fmap.arm)
        arms[str(arm)] = arms.get(str(arm), 0) + 1
        bucket = per_arm.setdefault(str(arm), {})
        pid = rec.get(fmap.problem)
        bucket[pid] = bucket.get(pid, 0) + 1

    if sorted(arms) != sorted(EXPECTED_ARMS):
        raise PreflightStop(
            "arm set is not the two expected arms", missing=[f"arm={a}" for a in EXPECTED_ARMS]
        )
    for arm, count in sorted(arms.items()):
        if count != EXPECTED_ROWS // len(EXPECTED_ARMS):
            raise PreflightStop(f"arm {arm} has {count} rows, expected {EXPECTED_ROWS // len(EXPECTED_ARMS)}")

    problems = sorted({pid for bucket in per_arm.values() for pid in bucket})
    if len(problems) != EXPECTED_PROBLEMS:
        raise PreflightStop(f"problem count is {len(problems)}, expected {EXPECTED_PROBLEMS}")
    for arm, bucket in sorted(per_arm.items()):
        bad = {pid: c for pid, c in bucket.items() if c != EXPECTED_SEGMENTS}
        if bad:
            raise PreflightStop(
                f"arm {arm} has problems with != {EXPECTED_SEGMENTS} segments "
                f"({len(bad)} problem(s))"
            )

    keys: set[str] = set()
    for rec in records:
        keys.update(rec.keys())

    missing_task2: list[str] = []
    if fmap.ever_solved is None:
        missing_task2.append("ever_solved")
    if fmap.boxed is None:
        missing_task2.append("worked_boxed_correct")
    if fmap.teach is None or fmap.leak is None or fmap.gate_convention is None:
        missing_task2.append(
            "gate fields (need teach_rej+leak_rej, or teaching+no_leak)"
        )
    if fmap.budget_flag is None and fmap.end_reason is None:
        missing_task2.append(
            "token budget field (need a token_budget_stop-like flag or an end_reason field)"
        )
    missing_task3: list[str] = []
    if fmap.presolve_tokens is None:
        missing_task3.append(
            "pre-solve student token field (e.g. student_tokens_before_solve)"
        )
    if fmap.ever_solved is None:
        missing_task3.append("ever_solved (control variable)")

    return Preflight(
        rows=len(records),
        arms=arms,
        n_problems=len(problems),
        segments_per_arm={a: dict(b) for a, b in per_arm.items()},
        field_map=fmap,
        keys=sorted(keys),
        missing_task2=missing_task2,
        missing_task3=missing_task3,
    )


# ------------------------------------------------------------------ data arrays


@dataclass
class ArmData:
    arm: str
    problem_codes: np.ndarray  # [N] int codes into the global problem index
    segment_idx: np.ndarray  # [N]
    metric: dict[str, np.ndarray]  # per metric, NaN where invalid
    ever_solved: np.ndarray | None
    boxed: np.ndarray | None
    gate_ok: np.ndarray | None
    budget_stop: np.ndarray | None
    presolve_tokens: np.ndarray | None


def build_arm_data(
    records: Sequence[dict[str, Any]], fmap: FieldMap, problem_index: dict[Any, int]
) -> dict[str, ArmData]:
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_arm.setdefault(str(rec.get(fmap.arm)), []).append(rec)

    out: dict[str, ArmData] = {}
    for arm in sorted(by_arm):
        rows = by_arm[arm]
        n = len(rows)
        pc = np.array([problem_index[rec.get(fmap.problem)] for rec in rows], dtype=np.int64)
        seg = np.array(
            [
                int(rec.get(fmap.segment)) if fmap.segment and rec.get(fmap.segment) is not None else i
                for i, rec in enumerate(rows)
            ],
            dtype=np.int64,
        )
        metric: dict[str, np.ndarray] = {}
        for key in METRIC_KEYS:
            name = METRIC_FIELDS[key]
            vals = np.array([_as_float(rec.get(name)) for rec in rows], dtype=np.float64)
            valid_name = fmap.valid_self if key == "self" else fmap.valid_author
            if valid_name:
                keep = np.array(
                    [_as_bool(rec.get(valid_name), valid_name) for rec in rows], dtype=bool
                )
                vals = np.where(keep, vals, np.nan)
            metric[key] = vals

        def _flags(name: str | None, invert: bool = False) -> np.ndarray | None:
            if name is None:
                return None
            arr = np.array([_as_bool(rec.get(name), name) for rec in rows], dtype=bool)
            return ~arr if invert else arr

        ever = _flags(fmap.ever_solved)
        boxed = _flags(fmap.boxed)
        gate_ok = None
        if fmap.gate_convention == "reject_flags":
            gate_ok = ~(_flags(fmap.teach) | _flags(fmap.leak))
        elif fmap.gate_convention == "ok_flags":
            gate_ok = _flags(fmap.teach) & _flags(fmap.leak)

        budget = None
        if fmap.budget_flag:
            budget = _flags(fmap.budget_flag)
        elif fmap.end_reason:
            budget = np.array(
                ["budget" in str(rec.get(fmap.end_reason)).lower() for rec in rows], dtype=bool
            )

        toks = None
        if fmap.presolve_tokens:
            toks = np.array(
                [_as_float(rec.get(fmap.presolve_tokens)) for rec in rows], dtype=np.float64
            )

        out[arm] = ArmData(
            arm=arm,
            problem_codes=pc,
            segment_idx=seg,
            metric=metric,
            ever_solved=ever,
            boxed=boxed,
            gate_ok=gate_ok,
            budget_stop=budget,
            presolve_tokens=toks,
        )
    return out


# ------------------------------------------------------------ variance components


def variance_components(values: np.ndarray, problem_codes: np.ndarray) -> dict[str, float]:
    """One-way random effects (unbalanced Searle formulas; exact for balanced data)."""
    ok = np.isfinite(values)
    v = values[ok]
    c = problem_codes[ok]
    n_groups = int(np.unique(c).size)
    n_obs = int(v.size)
    if n_groups < 2 or n_obs <= n_groups:
        return {
            "n_problems": n_groups,
            "n_obs": n_obs,
            "msb": float("nan"),
            "msw": float("nan"),
            "sigma2_b": float("nan"),
            "sigma2_w": float("nan"),
            "icc": float("nan"),
            "n0": float("nan"),
        }
    codes, inv = np.unique(c, return_inverse=True)
    sizes = np.bincount(inv).astype(np.float64)
    sums = np.bincount(inv, weights=v)
    means = sums / sizes
    grand = float(v.mean())
    msb = float(np.sum(sizes * (means - grand) ** 2) / (n_groups - 1))
    resid = v - means[inv]
    msw = float(np.sum(resid**2) / (n_obs - n_groups))
    n0 = float((n_obs - np.sum(sizes**2) / n_obs) / (n_groups - 1))
    sigma2_w = msw
    sigma2_b = max(0.0, (msb - msw) / n0)
    denom = sigma2_b + sigma2_w
    icc = sigma2_b / denom if denom > 0 else float("nan")
    return {
        "n_problems": n_groups,
        "n_obs": n_obs,
        "msb": msb,
        "msw": msw,
        "sigma2_b": sigma2_b,
        "sigma2_w": sigma2_w,
        "icc": icc,
        "n0": n0,
    }


def halfwidth_card(sigma2_b: float, sigma2_w: float, n: int, k: int, z: float = Z95) -> float:
    """Card formula: Var(paired delta) = 2 (sigma2_b + sigma2_w / k) / n."""
    return z * math.sqrt(2.0 * (sigma2_b + sigma2_w / k) / n)


def halfwidth_general(
    sb_a: float, sw_a: float, sb_b: float, sw_b: float, n: int, k: int, z: float = Z95
) -> float:
    """Per-arm components, arms assumed independent across problems."""
    return z * math.sqrt(((sb_a + sw_a / k) + (sb_b + sw_b / k)) / n)


def paired_problem_means(
    vals_a: np.ndarray, codes_a: np.ndarray, vals_b: np.ndarray, codes_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-problem means of both arms, restricted to the problems both arms cover."""
    ok_a = np.isfinite(vals_a)
    ok_b = np.isfinite(vals_b)
    ca, ia = np.unique(codes_a[ok_a], return_inverse=True)
    cb, ib = np.unique(codes_b[ok_b], return_inverse=True)
    mean_a = np.bincount(ia, weights=vals_a[ok_a]) / np.bincount(ia)
    mean_b = np.bincount(ib, weights=vals_b[ok_b]) / np.bincount(ib)
    common = np.intersect1d(ca, cb)
    return common, mean_a[np.searchsorted(ca, common)], mean_b[np.searchsorted(cb, common)]


def paired_problem_diffs(
    vals_a: np.ndarray, codes_a: np.ndarray, vals_b: np.ndarray, codes_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    common, mean_a, mean_b = paired_problem_means(vals_a, codes_a, vals_b, codes_b)
    return common, mean_a - mean_b


def paired_variance_decomposition(
    diffs: np.ndarray, sw_a: float, sw_b: float, k: int
) -> dict[str, float]:
    """Split the observed per-problem paired-difference variance into a paired
    between-problem part and the within-problem part implied by the two arms."""
    var_d = float(np.var(diffs, ddof=1)) if diffs.size > 1 else float("nan")
    within = (sw_a + sw_b) / k
    sigma2_b_pair = var_d - within
    return {
        "var_d": var_d,
        "within_part": within,
        "sigma2_b_pair": sigma2_b_pair,
        "sigma2_b_pair_clipped": max(0.0, sigma2_b_pair),
    }


def halfwidth_paired(
    sigma2_b_pair: float, sw_a: float, sw_b: float, n: int, k: int, z: float = Z95
) -> float:
    return z * math.sqrt((sigma2_b_pair + (sw_a + sw_b) / k) / n)


def rescale_halfwidth(
    hw_ref: float,
    sigma2_b_pair: float,
    sw_a: float,
    sw_b: float,
    k_ref: int,
    k: int,
) -> float:
    """Carry a bootstrap half-width measured at k_ref segments to another k.

    The by-problem bootstrap keeps every stored segment, so it measures the
    half-width of a k_ref-segment study. Fewer segments per problem only change
    the within-problem part, which is rescaled with the estimated components.
    A two-stage resample (problems and segments) would count the within-problem
    noise twice and is therefore not used.
    """
    ref = sigma2_b_pair + (sw_a + sw_b) / k_ref
    tgt = sigma2_b_pair + (sw_a + sw_b) / k
    if ref <= 0 or tgt <= 0 or not math.isfinite(hw_ref):
        return float("nan")
    return hw_ref * math.sqrt(tgt / ref)


# --------------------------------------------------------------------- bootstrap


def _multiplicities(
    n_source: int, n_draw: int, size: int, rng: np.random.Generator, chunk: int = 1000
) -> np.ndarray:
    out = np.empty((n_draw, n_source), dtype=np.float64)
    for start in range(0, n_draw, chunk):
        stop = min(start + chunk, n_draw)
        idx = rng.integers(0, n_source, size=(stop - start, size))
        block = np.zeros((stop - start, n_source), dtype=np.float64)
        np.add.at(block, (np.arange(stop - start)[:, None], idx), 1.0)
        out[start:stop] = block
    return out


def bootstrap_paired_delta(
    mean_a: np.ndarray,
    mean_b: np.ndarray,
    n: int,
    draws: int = DRAWS,
    seed: int = SEED,
    chunk: int = 200,
) -> dict[str, float]:
    """By-problem bootstrap of the paired delta for a hypothetical n-problem study.

    ``mean_a`` / ``mean_b`` are the observed per-problem means of the two arms on
    the common problem set. A resampled problem keeps every stored segment, so the
    half-width belongs to the stored segments-per-problem design; rescale_halfwidth
    carries it to another k. Resampling segments as well would count the
    within-problem noise twice.
    """
    rng = np.random.default_rng(seed)
    diffs = mean_a - mean_b
    n_source = diffs.size
    deltas = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, chunk):
        stop = min(start + chunk, draws)
        idx = rng.integers(0, n_source, size=(stop - start, n))
        deltas[start:stop] = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "lo": float(lo),
        "hi": float(hi),
        "halfwidth": float((hi - lo) / 2.0),
        "sd": float(np.std(deltas, ddof=1)),
    }


def bootstrap_ratio_stats(
    stats: np.ndarray, n_problems: int, draws: int = DRAWS, seed: int = SEED
) -> dict[str, np.ndarray]:
    """Bootstrap by problem for statistics that are sums over problems.

    ``stats`` is a [P, C] matrix of per-problem additive pieces; the returned
    dict holds, per column, the total over resampled problems for every draw.
    """
    rng = np.random.default_rng(seed)
    mult = _multiplicities(n_problems, draws, n_problems, rng)
    return {"totals": mult @ stats}


def group_bootstrap(
    values: np.ndarray,
    mask: np.ndarray,
    problem_codes: np.ndarray,
    n_problems: int,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Mean of ``values`` over segments with ``mask`` True, with a by-problem CI."""
    ok = np.isfinite(values) & mask
    v = np.where(ok, values, 0.0)
    s_all = np.bincount(problem_codes, weights=v, minlength=n_problems)
    c_all = np.bincount(problem_codes, weights=ok.astype(np.float64), minlength=n_problems)
    point = float(s_all.sum() / c_all.sum()) if c_all.sum() > 0 else float("nan")
    out = bootstrap_ratio_stats(np.stack([s_all, c_all], axis=1), n_problems, draws, seed)
    tot = out["totals"]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(tot[:, 1] > 0, tot[:, 0] / tot[:, 1], np.nan)
    lo, hi = np.nanpercentile(means, [2.5, 97.5])
    return {
        "count": int(ok.sum()),
        "share": float(ok.sum() / max(int(np.isfinite(values).sum()), 1)),
        "mean": point,
        "lo": float(lo),
        "hi": float(hi),
        "halfwidth": float((hi - lo) / 2.0),
    }


def upper_bound_bootstrap(
    values: np.ndarray,
    mask: np.ndarray,
    problem_codes: np.ndarray,
    n_problems: int,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Arithmetic upper bound: replace the masked class by the mean of the rest."""
    ok = np.isfinite(values)
    in_class = ok & mask
    v = np.where(ok, values, 0.0)
    s_all = np.bincount(problem_codes, weights=v, minlength=n_problems)
    c_all = np.bincount(problem_codes, weights=ok.astype(np.float64), minlength=n_problems)
    s_cls = np.bincount(problem_codes, weights=np.where(in_class, values, 0.0), minlength=n_problems)
    c_cls = np.bincount(problem_codes, weights=in_class.astype(np.float64), minlength=n_problems)

    def _stats(sa: np.ndarray, ca: np.ndarray, sc: np.ndarray, cc: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            m_all = np.where(ca > 0, sa / ca, np.nan)
            m_cls = np.where(cc > 0, sc / cc, np.nan)
            m_rest = np.where((ca - cc) > 0, (sa - sc) / (ca - cc), np.nan)
        return np.stack([m_all, m_cls, m_rest], axis=1)

    pooled = np.array(
        [
            s_all.sum() / max(c_all.sum(), 1e-12),
            s_cls.sum() / max(c_cls.sum(), 1e-12) if c_cls.sum() > 0 else np.nan,
            (s_all.sum() - s_cls.sum()) / max(c_all.sum() - c_cls.sum(), 1e-12)
            if (c_all.sum() - c_cls.sum()) > 0
            else np.nan,
        ]
    )
    delta = float(pooled[2] - pooled[0])
    tot = bootstrap_ratio_stats(
        np.stack([s_all, c_all, s_cls, c_cls], axis=1), n_problems, draws, seed
    )["totals"]
    sa, ca, sc, cc = tot[:, 0], tot[:, 1], tot[:, 2], tot[:, 3]
    boot = _stats(sa, ca, sc, cc)
    with np.errstate(invalid="ignore"):
        d_boot = boot[:, 2] - boot[:, 0]
    lo, hi = np.nanpercentile(d_boot, [2.5, 97.5])
    return {
        "n_class": int(in_class.sum()),
        "share_class": float(in_class.sum() / max(int(ok.sum()), 1)),
        "mean_all": float(pooled[0]),
        "mean_class": float(pooled[1]),
        "mean_rest": float(pooled[2]),
        "delta_upper_bound": delta,
        "lo": float(lo),
        "hi": float(hi),
    }


def intervals_overlap(a: dict[str, float], b: dict[str, float]) -> bool:
    """True unless one interval lies strictly below the other."""
    return not (a["hi"] < b["lo"] or b["hi"] < a["lo"])


# ------------------------------------------------------------ partial correlation


def _partial_from_centered(cxx: float, cyy: float, czz: float, cxy: float, cxz: float, cyz: float):
    if not np.isfinite([cxx, cyy, czz, cxy, cxz, cyz]).all():
        return float("nan"), False
    if czz <= 1e-12:
        # control has no within-problem variation -> plain within-problem correlation
        if cxx <= 0 or cyy <= 0:
            return float("nan"), True
        return float(cxy / math.sqrt(cxx * cyy)), True
    rxx = cxx - cxz * cxz / czz
    ryy = cyy - cyz * cyz / czz
    rxy = cxy - cxz * cyz / czz
    if rxx <= 0 or ryy <= 0:
        return float("nan"), False
    return float(rxy / math.sqrt(rxx * ryy)), False


def within_problem_partial_corr(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    problem_codes: np.ndarray,
    n_problems: int,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Within-problem (fixed-effect) partial correlation of x and y given z.

    Uses per-problem sufficient statistics so the by-problem bootstrap is exact
    and vectorised.
    """
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    xv, yv, zv, cv = x[ok], y[ok], z[ok], problem_codes[ok]
    if xv.size < 3:
        return {
            "r": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n_rows": int(xv.size),
            "n_problems_used": 0,
            "control_degenerate": True,
        }

    codes, inv = np.unique(cv, return_inverse=True)
    sizes = np.bincount(inv).astype(np.float64)
    sx = np.bincount(inv, weights=xv)
    sy = np.bincount(inv, weights=yv)
    sz = np.bincount(inv, weights=zv)
    sxx = np.bincount(inv, weights=xv * xv)
    syy = np.bincount(inv, weights=yv * yv)
    szz = np.bincount(inv, weights=zv * zv)
    sxy = np.bincount(inv, weights=xv * yv)
    sxz = np.bincount(inv, weights=xv * zv)
    syz = np.bincount(inv, weights=yv * zv)

    cxx = sxx - sx * sx / sizes
    cyy = syy - sy * sy / sizes
    czz = szz - sz * sz / sizes
    cxy = sxy - sx * sy / sizes
    cxz = sxz - sx * sz / sizes
    cyz = syz - sy * sz / sizes

    contributing = int(np.sum(sizes > 1))
    r_point, degenerate = _partial_from_centered(
        float(cxx.sum()), float(cyy.sum()), float(czz.sum()),
        float(cxy.sum()), float(cxz.sum()), float(cyz.sum()),
    )

    stats = np.stack([cxx, cyy, czz, cxy, cxz, cyz], axis=1)
    rng = np.random.default_rng(seed)
    n_source = int(codes.size)
    mult = _multiplicities(n_source, draws, n_source, rng)
    tot = mult @ stats
    rs = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        rs[i], _ = _partial_from_centered(*tot[i])
    rs = rs[np.isfinite(rs)]
    if rs.size == 0:
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(rs, [2.5, 97.5])
    return {
        "r": r_point,
        "lo": float(lo),
        "hi": float(hi),
        "n_rows": int(xv.size),
        "n_problems_used": contributing,
        "control_degenerate": bool(degenerate),
    }


def within_problem_corr(
    x: np.ndarray,
    y: np.ndarray,
    problem_codes: np.ndarray,
    n_problems: int,
    draws: int = DRAWS,
    seed: int = SEED,
) -> dict[str, float]:
    """Plain within-problem correlation (no control), same bootstrap machinery."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv, cv = x[ok], y[ok], problem_codes[ok]
    if xv.size < 3:
        return {
            "r": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n_rows": int(xv.size),
            "n_problems_used": 0,
        }
    codes, inv = np.unique(cv, return_inverse=True)
    sizes = np.bincount(inv).astype(np.float64)
    sx = np.bincount(inv, weights=xv)
    sy = np.bincount(inv, weights=yv)
    sxx = np.bincount(inv, weights=xv * xv)
    syy = np.bincount(inv, weights=yv * yv)
    sxy = np.bincount(inv, weights=xv * yv)
    cxx = sxx - sx * sx / sizes
    cyy = syy - sy * sy / sizes
    cxy = sxy - sx * sy / sizes

    def _r(a: float, b: float, c: float) -> float:
        if not np.isfinite([a, b, c]).all() or a <= 0 or b <= 0:
            return float("nan")
        return float(c / math.sqrt(a * b))

    r_point = _r(float(cxx.sum()), float(cyy.sum()), float(cxy.sum()))
    stats = np.stack([cxx, cyy, cxy], axis=1)
    rng = np.random.default_rng(seed)
    n_source = int(codes.size)
    tot = _multiplicities(n_source, draws, n_source, rng) @ stats
    rs = np.array([_r(*row) for row in tot], dtype=np.float64)
    rs = rs[np.isfinite(rs)]
    lo, hi = (np.percentile(rs, [2.5, 97.5]) if rs.size else (float("nan"), float("nan")))
    return {
        "r": r_point,
        "lo": float(lo),
        "hi": float(hi),
        "n_rows": int(xv.size),
        "n_problems_used": int(np.sum(sizes > 1)),
    }


def restrict_to_replicated(
    x: np.ndarray,
    y: np.ndarray,
    problem_codes: np.ndarray,
    min_segments: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Keep only the rows whose problem has at least ``min_segments`` usable rows.

    Card v2 task 3: a problem enters the within-problem demeaning only when it
    still has two usable segments, so no problem contributes a one-segment
    "difference" to the bootstrap pool.
    """
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return (
            x[:0],
            y[:0],
            problem_codes[:0],
            {"n_rows_masked": 0, "n_problems_masked": 0, "n_rows": 0, "n_problems": 0},
        )
    codes = problem_codes[ok]
    uniq, counts = np.unique(codes, return_counts=True)
    keep = uniq[counts >= min_segments]
    sel = ok & np.isin(problem_codes, keep)
    return (
        x[sel],
        y[sel],
        problem_codes[sel],
        {
            "n_rows_masked": int(ok.sum()),
            "n_problems_masked": int(uniq.size),
            "n_rows": int(sel.sum()),
            "n_problems": int(keep.size),
        },
    )


def aa_split_by_segment_rank(
    values: np.ndarray,
    problem_codes: np.ndarray,
    segment_idx: np.ndarray,
    min_segments: int = EXPECTED_SEGMENTS,
) -> dict[str, Any]:
    """A/A split of one arm: the lower-ranked half against the higher-ranked half.

    Segments are ranked by ``segment_idx`` inside each problem, so a four-segment
    arm splits into ``{1,2}`` against ``{3,4}``. Problems with fewer than
    ``min_segments`` stored segments are dropped so both halves stay balanced.
    """
    order = np.lexsort((segment_idx, problem_codes))
    v = values[order]
    c = problem_codes[order]
    s = segment_idx[order]
    uniq, start, counts = np.unique(c, return_index=True, return_counts=True)
    idx_a: list[int] = []
    idx_b: list[int] = []
    for st, cnt in zip(start.tolist(), counts.tolist()):
        if cnt < min_segments:
            continue
        half = cnt // 2
        idx_a.extend(range(st, st + half))
        idx_b.extend(range(st + half, st + 2 * half))
    ia = np.array(idx_a, dtype=np.int64)
    ib = np.array(idx_b, dtype=np.int64)
    return {
        "vals_a": v[ia],
        "codes_a": c[ia],
        "seg_a": s[ia],
        "vals_b": v[ib],
        "codes_b": c[ib],
        "seg_b": s[ib],
        "n_problems_total": int(uniq.size),
        "n_problems_split": int(np.sum(counts >= min_segments)),
    }


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def power_two_sided(delta: float, se: float, z: float = Z95) -> float:
    """Normal-approximation power of a two-sided test at alpha = 0.05."""
    if not (math.isfinite(delta) and math.isfinite(se)) or se <= 0:
        return float("nan")
    shift = abs(delta) / se
    return normal_cdf(shift - z) + normal_cdf(-shift - z)


# ------------------------------------------------------------------- leak guard


def forbidden_tokens(records: Sequence[dict[str, Any]]) -> set[str]:
    tokens: set[str] = set()
    for rec in records:
        for key, value in rec.items():
            low = key.lower()
            if any(low.endswith(sfx) for sfx in ID_SUFFIXES):
                continue
            if not any(hint in low for hint in TEXT_FIELD_HINTS):
                continue
            if isinstance(value, str) and len(value) >= 12:
                tokens.add(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and len(item) >= 12:
                        tokens.add(item)
    return tokens


def assert_no_leak(emitted: str, tokens: Iterable[str]) -> None:
    hits = [tok for tok in tokens if tok in emitted]
    if hits:
        raise PreflightStop(
            f"leak guard tripped: {len(hits)} source text token(s) found in output"
        )


# ------------------------------------------------------------------- formatting


def fmt_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return out


def pp(value: float, digits: int = 2) -> str:
    """Format a proportion as percentage points."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    return f"{value * 100:.{digits}f}"


def num(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    return f"{value:.{digits}f}"
