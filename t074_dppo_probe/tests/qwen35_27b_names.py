"""Tensor names and shapes of the 27B tutor, copied from its safetensors header (1184 tensors, no values).

``ROLLOUT_NAMES`` is written out by hand from upstream vLLM 0.19.1 (qwen3_5.py, gated-delta-net layer, qwen3_vl.py) and
deliberately does not use ``weight_probe``'s own mapping.
"""
LAYERS, FULL_ATTENTION = 64, set(range(3, 64, 4))
_LM = "model.language_model."

_EVERY_LAYER = {
    "input_layernorm.weight": [5120], "post_attention_layernorm.weight": [5120],
    "mlp.down_proj.weight": [5120, 17408], "mlp.gate_proj.weight": [17408, 5120], "mlp.up_proj.weight": [17408, 5120],
}
_FULL = {
    "self_attn.k_norm.weight": [256], "self_attn.q_norm.weight": [256], "self_attn.k_proj.weight": [1024, 5120],
    "self_attn.v_proj.weight": [1024, 5120], "self_attn.q_proj.weight": [12288, 5120],
    "self_attn.o_proj.weight": [5120, 6144],
}
_LINEAR = {
    "linear_attn.A_log": [48], "linear_attn.dt_bias": [48], "linear_attn.conv1d.weight": [10240, 1, 4],
    "linear_attn.in_proj_a.weight": [48, 5120], "linear_attn.in_proj_b.weight": [48, 5120],
    "linear_attn.in_proj_qkv.weight": [10240, 5120], "linear_attn.in_proj_z.weight": [6144, 5120],
    "linear_attn.norm.weight": [128], "linear_attn.out_proj.weight": [5120, 6144],
}
_VISION_BLOCK = {
    "attn.proj.bias": [1152], "attn.proj.weight": [1152, 1152], "attn.qkv.bias": [3456], "attn.qkv.weight": [3456, 1152],
    "mlp.linear_fc1.bias": [4304], "mlp.linear_fc1.weight": [4304, 1152], "mlp.linear_fc2.bias": [1152],
    "mlp.linear_fc2.weight": [1152, 4304], "norm1.bias": [1152], "norm1.weight": [1152], "norm2.bias": [1152],
    "norm2.weight": [1152],
}
_VISION_REST = {
    "merger.linear_fc1.bias": [4608], "merger.linear_fc1.weight": [4608, 4608], "merger.linear_fc2.bias": [5120],
    "merger.linear_fc2.weight": [5120, 4608], "merger.norm.bias": [1152], "merger.norm.weight": [1152],
    "patch_embed.proj.bias": [1152], "patch_embed.proj.weight": [1152, 3, 2, 16, 16], "pos_embed.weight": [2304, 1152],
}


def hf_shapes():
    out = {"lm_head.weight": [248320, 5120], _LM + "embed_tokens.weight": [248320, 5120], _LM + "norm.weight": [5120]}
    for i in range(LAYERS):
        for leaf, shape in {**_EVERY_LAYER, **(_FULL if i in FULL_ATTENTION else _LINEAR)}.items():
            out[f"{_LM}layers.{i}.{leaf}"] = shape
    for i in range(27):
        out.update({f"model.visual.blocks.{i}.{leaf}": s for leaf, s in _VISION_BLOCK.items()})
    out.update({f"model.visual.{leaf}": s for leaf, s in _VISION_REST.items()})
    return out


def rollout_shapes(tp=4):
    """One TP rank of the vLLM model (all ranks have equal shapes for these sizes)."""
    vl = "language_model.model."
    out = {"language_model.lm_head.weight": [248320 // tp, 5120], vl + "embed_tokens.weight": [248320 // tp, 5120],
           vl + "norm.weight": [5120]}
    for i in range(LAYERS):
        p = f"{vl}layers.{i}."
        out.update({p + "input_layernorm.weight": [5120], p + "post_attention_layernorm.weight": [5120],
                    p + "mlp.gate_up_proj.weight": [2 * 17408 // tp, 5120], p + "mlp.down_proj.weight": [5120, 17408 // tp]})
        if i in FULL_ATTENTION:
            out.update({p + "self_attn.qkv_proj.weight": [(12288 + 2 * 1024) // tp, 5120],
                        p + "self_attn.o_proj.weight": [5120, 6144 // tp],
                        p + "self_attn.q_norm.weight": [256], p + "self_attn.k_norm.weight": [256]})
        else:
            out.update({p + "linear_attn.in_proj_qkvz.weight": [(10240 + 6144) // tp, 5120],
                        p + "linear_attn.in_proj_ba.weight": [2 * 48 // tp, 5120],
                        p + "linear_attn.out_proj.weight": [5120, 6144 // tp],
                        p + "linear_attn.conv1d.weight": [10240 // tp, 1, 4], p + "linear_attn.norm.weight": [128],
                        p + "linear_attn.A_log": [48 // tp], p + "linear_attn.dt_bias": [48 // tp]})
    out.update({n[len("model."):]: s for n, s in hf_shapes().items() if n.startswith("model.visual.")})
    return out
