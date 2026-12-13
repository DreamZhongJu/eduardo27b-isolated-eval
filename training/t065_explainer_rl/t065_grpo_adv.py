"""T-065 GRPO group advantage helper (Stage 0 item 4; training loop not in T-065)."""
from __future__ import annotations

import math
from typing import Sequence


def compute_grpo_group_advantages(
    rewards: Sequence[float],
    *,
    eps: float = 1e-8,
) -> list[float]:
    """Within-group advantage (r - mean) / std; all-equal groups yield 0.0."""
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("non-finite reward in GRPO group")
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var)
    if std <= float(eps):
        return [0.0 for _ in vals]
    return [(v - mean) / std for v in vals]
