"""The four index helpers veRL's ``use_remove_padding`` path needs, written from their documented behaviour."""
import torch
from einops import rearrange  # noqa: F401


def index_first_axis(x, indices):
    return x[indices]


def unpad_input(hidden_states, attention_mask, unused_mask=None):
    lengths = attention_mask.sum(dim=-1)
    indices = torch.nonzero(attention_mask.flatten()).flatten()
    cu_seqlens = torch.nn.functional.pad(torch.cumsum(lengths, dim=0), (1, 0))
    return hidden_states.flatten(0, 1)[indices], indices, cu_seqlens, int(lengths.max()), lengths


def pad_input(hidden_states, indices, batch, seqlen):
    out = hidden_states.new_zeros((batch * seqlen, *hidden_states.shape[1:]))
    out = out.index_copy(0, indices, hidden_states)
    return out.view(batch, seqlen, *hidden_states.shape[1:])
