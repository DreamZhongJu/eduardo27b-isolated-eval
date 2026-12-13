"""Adapter: add ``w_G * A^G_t`` to the tutor-turn tokens of verl's advantage tensor.

Verified on Pro 5000 against the installed verl ``0.7.1`` (Stage 0 preflight):

  * ``ray_trainer.fit`` has ``batch = compute_advantage(...)`` at module line 1486 — a
    module-level call, so wrapping ``ray_trainer.compute_advantage`` intercepts it. The function
    returns a DataProto, so the hook edits the returned object, not the argument.
  * ``fit`` does ``batch.non_tensor_batch.update({k: np.array(v) for k, v in
    reward_extra_infos_dict.items()})`` at line 1455 — the reward dict's non-score keys do reach
    ``non_tensor_batch`` through ``np.array``, which is why the step payload is fixed-width.
  * A tutor turn is one contiguous run of ``response_mask == 1`` in the response.
    ``strict_spans=False`` counts spans that do not line up with the step payload and leaves
    those samples unchanged, so a wrong layout guess shows up as ``span_mismatch`` instead of
    killing the run.

The hook wraps ``compute_advantage``, checks the card's per-step stop lines (label failure
share > 1 %, advantages not finite) and applies the step term before the actor update. It is
installed for both arms; only ``arm_g`` adds the step term."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from training.t061_graph_rl import graph_advantage as ga

LABEL_FAIL_STOP = 0.01


class StopLine(RuntimeError):
    pass


def _payload_array(non_tensor_batch: Mapping[str, Any], key: str, n: int) -> np.ndarray:
    val = non_tensor_batch.get(key)
    if val is None:
        return np.zeros(n, dtype=np.int64)
    return np.asarray(val).astype(np.int64).reshape(-1)


def step_health(non_tensor_batch: Mapping[str, Any]) -> dict[str, Any]:
    """Counts that the card's stop lines are read from; 0/0 when the payload is absent."""
    if "t061_n_steps" not in non_tensor_batch:
        return {"samples": 0, "present": 0}
    n = len(np.asarray(non_tensor_batch["t061_n_steps"]).reshape(-1))
    lab = _payload_array(non_tensor_batch, "t061_label_fail", n)
    out = {
        "present": 1,
        "samples": n,
        "label_fail": int(lab.sum()),
        "label_fail_share": float(lab.sum() / n) if n else 0.0,
        "overflow": int(_payload_array(non_tensor_batch, "t061_overflow", n).sum()),
        "no_spine": int(_payload_array(non_tensor_batch, "t061_no_spine", n).sum()),
        "no_student_turn": int(_payload_array(non_tensor_batch, "t061_no_student_turn", n).sum()),
        "teach_rej": int(_payload_array(non_tensor_batch, "t061_teach_rej", n).sum()),
        "reached_consolidated": int(
            _payload_array(non_tensor_batch, "t061_reached_consolidated", n).sum()),
    }
    return out


def check_step_health(
    non_tensor_batch: Mapping[str, Any],
    batch: Optional[Mapping[str, Any]] = None,
    *,
    max_label_fail_share: float = LABEL_FAIL_STOP,
    strict: bool = True,
) -> dict[str, Any]:
    """Raise ``StopLine`` when a card stop line trips; the report is still returned otherwise."""
    health = step_health(non_tensor_batch)
    reasons: list[str] = []
    if health.get("present") and health["label_fail_share"] > max_label_fail_share:
        reasons.append(f"label_fail_share {health['label_fail_share']:.4f} > {max_label_fail_share}")
    if batch is not None and "advantages" in batch:
        adv = batch["advantages"]
        adv = adv.detach().cpu().numpy() if hasattr(adv, "detach") else np.asarray(adv)
        if not np.isfinite(adv).all():
            reasons.append("advantages_not_finite")
    health["stop"] = int(bool(reasons))
    health["stop_reasons"] = reasons
    if reasons and strict:
        raise StopLine("; ".join(reasons))
    return health


def _finite(t: Any) -> bool:
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    return bool(np.isfinite(arr).all())


def decode_rows(non_tensor_batch: Mapping[str, Any]) -> Optional[list[dict[str, Any]]]:
    if not all(k in non_tensor_batch for k in ("t061_n_steps", "t061_steps")):
        return None
    n_steps = np.asarray(non_tensor_batch["t061_n_steps"])
    encoded = np.asarray(non_tensor_batch["t061_steps"])
    teach = np.asarray(non_tensor_batch.get("t061_teach_rej", np.zeros(len(n_steps))))
    uids = non_tensor_batch.get("uid")
    rows: list[dict[str, Any]] = []
    for i in range(len(n_steps)):
        n = int(n_steps[i])
        raw = [int(v) for v in encoded[i][:n].tolist()]
        steps = [ga.decode_step(v) for v in raw]
        rows.append({
            "uid": str(uids[i]) if uids is not None else str(i),
            "dialogue_idx": i,
            "steps": steps,
            "teach_rej": bool(int(teach[i])),
        })
    return rows


_DUMP_CALLS = {"n": 0}


def _dump_rows(path: Path, rows, a_g) -> None:
    """Append one line per sample: node names / tutor turns / A^G. Never any text."""
    _DUMP_CALLS["n"] += 1
    step = _DUMP_CALLS["n"]
    fd = os.open(Path(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        for i, (r, vals) in enumerate(zip(rows, a_g)):
            fh.write(json.dumps({
                "step": step, "uid": r["uid"], "didx": i,
                "tutor": [t for t, _, _ in r["steps"]],
                "anchor": [a for _, a, _ in r["steps"]],
                "next": [b for _, _, b in r["steps"]],
                "teach_rej": int(r["teach_rej"]),
                "a_g": [float(v) for v in vals],
            }) + chr(10))
    os.chmod(path, 0o600)


def apply_graph_term(
    batch: Mapping[str, Any],
    non_tensor_batch: Mapping[str, Any],
    *,
    w_g: float,
    veto_mode: str = "exclude",
    strict: bool = False,
    max_mismatch_share: float = 0.01,
    dump_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Mutates ``batch['advantages']`` in place and returns a numeric report."""
    if float(w_g) == 0.0:
        return {"present": 0, "applied": 0, "w_g": 0.0}
    rows = decode_rows(non_tensor_batch)
    if rows is None:
        return {"present": 0, "applied": 0, "w_g": float(w_g)}

    adv = batch["advantages"]
    mask = batch["response_mask"]
    torch_mod = None
    if hasattr(adv, "detach"):
        import torch as torch_mod  # noqa: F401

        adv_np = adv.detach().cpu().numpy()
        mask_np = mask.detach().cpu().numpy()
    else:
        adv_np = np.asarray(adv)
        mask_np = np.asarray(mask)

    try:
        a_g = ga.a_g_rows(rows, veto_mode=veto_mode)
    except KeyError as exc:
        raise ga.TurnAlignmentError(f"ladder node missing from the distance table: {exc}") from exc

    if dump_path is not None:
        _dump_rows(dump_path, rows, a_g)
    spans, turns, values, usable = [], [], [], []
    for i, (row, vals) in enumerate(zip(rows, a_g)):
        run = ga.tutor_spans_from_response_mask(mask_np[i])
        need = max([t for t, _, _ in row["steps"]] or [0])
        ok = need == 0 or (bool(run) and need <= len(run))
        usable.append(ok)
        spans.append(run)
        turns.append([t for t, _, _ in row["steps"]])
        values.append(vals)
    n_bad = len(usable) - sum(usable)
    share = n_bad / max(1, len(usable))
    if n_bad and strict:
        raise ga.TurnAlignmentError(f"{n_bad}/{len(usable)} samples have no matching tutor-turn spans")
    if share > max_mismatch_share:
        print(f"[T-061] span_mismatch share {share:.4f} > {max_mismatch_share}", flush=True)

    keep = [i for i, ok in enumerate(usable) if ok]
    if keep:
        new = ga.compose_token_advantages(
            adv_np[keep], [spans[i] for i in keep], [turns[i] for i in keep],
            [values[i] for i in keep], float(w_g),
        )
        adv_np[keep] = new
    if torch_mod is not None:
        batch["advantages"] = torch_mod.as_tensor(adv_np, dtype=adv.dtype, device=adv.device)

    nonzero = sum(1 for vals in a_g for v in vals if abs(v) > 1e-12)
    total = sum(len(vals) for vals in a_g)
    return {
        "present": 1,
        "w_g": float(w_g),
        "samples": len(rows),
        "applied": len(keep),
        "span_mismatch": n_bad,
        "a_g_steps": total,
        "a_g_nonzero": nonzero,
        "teach_rej": sum(1 for r in rows if r["teach_rej"]),
    }


def install_advantage_hook(ray_trainer: Any, *, enabled: bool, w_g: float,
                           veto_mode: str = "exclude", strict_spans: bool = False,
                           strict_stop: bool = True,
                           report_jsonl: Optional[Path] = None,
                           dump_path: Optional[Path] = None) -> bool:
    """Wrap ``ray_trainer.compute_advantage``; a no-op (returns False) when T-061 is off.

    Installed for both arms: ``arm_b`` passes ``w_g=0`` and only gets the stop-line check.
    """
    if not enabled:
        return False
    original = ray_trainer.compute_advantage

    def wrapped(data, *args, **kwargs):
        out = original(data, *args, **kwargs)
        target = out if out is not None and hasattr(out, "batch") else data
        health = check_step_health(target.non_tensor_batch, target.batch, strict=strict_stop)
        report = apply_graph_term(
            target.batch, target.non_tensor_batch, w_g=w_g, veto_mode=veto_mode,
            strict=strict_spans, dump_path=dump_path,
        )
        if report.get("present") and not _finite(target.batch["advantages"]):
            raise StopLine("advantages_not_finite_after_graph_term")
        row = {"health": health, "advantage": report}
        if health.get("present") or report.get("present"):
            print("[T-061] " + json.dumps(row, sort_keys=True), flush=True)
            if report_jsonl is not None:
                fd = os.open(Path(report_jsonl), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
        return out

    ray_trainer.compute_advantage = wrapped
    return True


def uninstall_advantage_hook(ray_trainer: Any, original: Any) -> None:
    ray_trainer.compute_advantage = original
