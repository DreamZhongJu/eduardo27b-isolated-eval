"""Adapter: add ``w_G * A^G_t`` to the tutor-turn tokens of verl's advantage tensor.

Contract (未核实 on cu04 — the verl source is not checked out there; ``preflight_server_facts.py``
prints the installed verl's signatures and the call site that must be confirmed before Stage 2):

  * ``reward_t061`` returns the numeric ``t061_*`` fields. verl carries a reward dict's non-score
    keys back into ``data.non_tensor_batch``; the A-2 reward already relies on that plumbing for
    its own string fields.
  * ``ray_trainer.compute_advantage`` runs in the driver after the reward step and sets
    ``data.batch['advantages']``. The hook wraps it and applies the step term before the actor
    update.
  * A tutor turn is one contiguous run of ``response_mask == 1`` in the response. ``strict=False``
    counts spans that do not line up with the step payload and leaves those samples unchanged, so
    a wrong layout guess shows up as ``span_mismatch`` instead of killing the run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from training.t061_graph_rl import graph_advantage as ga

PAYLOAD_KEYS = (
    "t061_n_steps", "t061_steps", "t061_teach_rej", "t061_overflow",
    "t061_no_spine", "t061_label_fail", "t061_no_student_turn",
)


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


def apply_graph_term(
    batch: Mapping[str, Any],
    non_tensor_batch: Mapping[str, Any],
    *,
    w_g: float,
    veto_mode: str = "exclude",
    strict: bool = False,
    max_mismatch_share: float = 0.01,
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
                           veto_mode: str = "exclude", strict: bool = False,
                           report_jsonl: Optional[Path] = None) -> bool:
    """Wrap ``ray_trainer.compute_advantage``; a no-op (returns False) when the switch is off."""
    if not enabled or float(w_g) == 0.0:
        return False
    original = ray_trainer.compute_advantage

    def wrapped(data, *args, **kwargs):
        out = original(data, *args, **kwargs)
        report = apply_graph_term(
            data.batch, data.non_tensor_batch, w_g=w_g, veto_mode=veto_mode, strict=strict
        )
        if report.get("present"):
            print("[T-061] " + json.dumps(report, sort_keys=True), flush=True)
            if report_jsonl is not None:
                fd = os.open(Path(report_jsonl), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(report, sort_keys=True) + "\n")
        return out

    ray_trainer.compute_advantage = wrapped
    return True


def uninstall_advantage_hook(ray_trainer: Any, original: Any) -> None:
    ray_trainer.compute_advantage = original
