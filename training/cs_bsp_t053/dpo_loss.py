"""DPO + NLL loss on sequence log-probs (sum over assistant-mask tokens)."""
from __future__ import annotations

from typing import Any


def dpo_nll_loss(
    pol_chosen_logp: Any,
    pol_rejected_logp: Any,
    ref_chosen_logp: Any,
    ref_rejected_logp: Any,
    *,
    chosen_nll: Any,
    beta: float = 0.1,
    lam_nll: float = 0.15,
) -> tuple[Any, dict[str, float]]:
    """L = -logsigmoid(beta*((pc-rc)-(pr-rr))) + lam * chosen_nll (per-token mean NLL of tau+)."""
    import torch.nn.functional as F

    logits = beta * ((pol_chosen_logp - ref_chosen_logp) - (pol_rejected_logp - ref_rejected_logp))
    dpo = -F.logsigmoid(logits).mean()
    nll = chosen_nll.mean()
    loss = dpo + lam_nll * nll
    margin = float(((pol_chosen_logp - ref_chosen_logp) - (pol_rejected_logp - ref_rejected_logp)).detach().mean())
    return loss, {"dpo": float(dpo.detach()), "nll": float(nll.detach()), "margin": margin}
