"""
Unified Single-MPSGraph Pocket TTS — Metal GPU Accelerated Inference.

Runs the entire Pocket TTS forward pass (BOS handling, input_linear,
6-layer transformer with RoPE + KV cache, out_norm, EOS, flow_net)
in a SINGLE MPSGraph dispatch with zero-copy MTLBuffer KV caches
and FP16 compute for maximum Apple Silicon GPU throughput.

Usage:
    from triton_metal.pocket_tts_unified import UnifiedPocketTTS
    tts = UnifiedPocketTTS(model, use_fp16=True)
    audio = tts.generate_audio(state, text)
"""
import os, sys, time, types
import numpy as np

# Path setup for voice_agent venv
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_VOICE_AGENT_SITE = os.path.join(_PROJECT_ROOT, "..", "voice_agent", "venv", "lib", "python3.11", "site-packages")
if os.path.isdir(_VOICE_AGENT_SITE):
    sys.path.insert(0, _VOICE_AGENT_SITE)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "python"))

import Metal
import MetalPerformanceShadersGraph as MPSG
from triton_metal.mpsgraph_engine import MPSGraphEngine, GraphBuilder


# ---------------------------------------------------------------------------
# Compute dtype globals
# ---------------------------------------------------------------------------

_COMPUTE_DTYPE = np.float32
_MPS_COMPUTE_DT = MPSG.MPSDataTypeFloat32


def _set_compute_dtype(use_fp16):
    global _COMPUTE_DTYPE, _MPS_COMPUTE_DT
    _COMPUTE_DTYPE = np.float16 if use_fp16 else np.float32
    _MPS_COMPUTE_DT = MPSG.MPSDataTypeFloat16 if use_fp16 else MPSG.MPSDataTypeFloat32


# ---------------------------------------------------------------------------
# Model constants
# ---------------------------------------------------------------------------

NUM_LAYERS = 6
D_MODEL = 1024
D_FFN = 4096
D_QKV = 3 * D_MODEL  # 3072
NUM_HEADS = 16
HEAD_DIM = D_MODEL // NUM_HEADS  # 64
LN_EPS = 1e-5
MAX_SEQ = 512
ROPE_THETA = 10000.0
FLOW_D_MODEL = 512
FLOW_D_INPUT = 32
FLOW_D_COND = 1024
FLOW_D_COND_EMBED = 512
FLOW_D_TIME_EMBED = 256
FLOW_NUM_RESBLOCKS = 6
FLOW_ADALN_OUT = 3 * FLOW_D_MODEL  # 1536
EOS_OUTPUT_DIM = 1


# ---------------------------------------------------------------------------
# Weight extraction functions
# ---------------------------------------------------------------------------

def _to_np(tensor):
    """Convert a PyTorch tensor to numpy. Returns None if tensor is None."""
    if tensor is None:
        return None
    return tensor.detach().cpu().float().numpy()


def _extract_layer_weights(layer):
    """Extract weights from one StreamingTransformerLayer."""
    sa = layer.self_attn
    return {
        "qkv_weight": _to_np(sa.in_proj.weight).T.copy(),
        "qkv_bias": _to_np(getattr(sa.in_proj, 'bias', None)),
        "out_proj_weight": _to_np(sa.out_proj.weight).T.copy(),
        "out_proj_bias": _to_np(getattr(sa.out_proj, 'bias', None)),
        "norm1_weight": _to_np(layer.norm1.weight),
        "norm1_bias": _to_np(layer.norm1.bias),
        "norm2_weight": _to_np(layer.norm2.weight),
        "norm2_bias": _to_np(layer.norm2.bias),
        "ffn_up_weight": _to_np(layer.linear1.weight).T.copy(),
        "ffn_up_bias": _to_np(getattr(layer.linear1, 'bias', None)),
        "ffn_down_weight": _to_np(layer.linear2.weight).T.copy(),
        "ffn_down_bias": _to_np(getattr(layer.linear2, 'bias', None)),
    }


def _extract_flow_net_weights(flow_net):
    """Extract weights from SimpleMLPAdaLN flow network."""
    w = {}

    # Time embed: flow_net.time_embed[i].mlp[0] (Linear), mlp[2] (Linear), mlp[3] (RMSNorm)
    for i in range(2):
        te = flow_net.time_embed[i]
        w[f"time_embed_{i}_linear1_weight"] = _to_np(te.mlp[0].weight).T.copy()
        w[f"time_embed_{i}_linear1_bias"] = _to_np(te.mlp[0].bias)
        w[f"time_embed_{i}_linear2_weight"] = _to_np(te.mlp[2].weight).T.copy()
        w[f"time_embed_{i}_linear2_bias"] = _to_np(te.mlp[2].bias)
        w[f"time_embed_{i}_rmsnorm_alpha"] = _to_np(te.mlp[3].alpha)

    # Cond embed
    w["cond_embed_weight"] = _to_np(flow_net.cond_embed.weight).T.copy()
    w["cond_embed_bias"] = _to_np(flow_net.cond_embed.bias)

    # Input proj
    w["input_proj_weight"] = _to_np(flow_net.input_proj.weight).T.copy()
    w["input_proj_bias"] = _to_np(flow_net.input_proj.bias)

    # ResBlocks
    for bi in range(FLOW_NUM_RESBLOCKS):
        block = flow_net.res_blocks[bi]
        w[f"resblock_{bi}_in_ln_weight"] = _to_np(block.in_ln.weight)
        w[f"resblock_{bi}_in_ln_bias"] = _to_np(getattr(block.in_ln, 'bias', None))
        w[f"resblock_{bi}_mlp0_weight"] = _to_np(block.mlp[0].weight).T.copy()
        w[f"resblock_{bi}_mlp0_bias"] = _to_np(block.mlp[0].bias)
        w[f"resblock_{bi}_mlp2_weight"] = _to_np(block.mlp[2].weight).T.copy()
        w[f"resblock_{bi}_mlp2_bias"] = _to_np(block.mlp[2].bias)
        # adaLN_modulation is Sequential(SiLU, Linear) — index [1] is the Linear
        w[f"resblock_{bi}_adaln_weight"] = _to_np(block.adaLN_modulation[1].weight).T.copy()
        w[f"resblock_{bi}_adaln_bias"] = _to_np(block.adaLN_modulation[1].bias)

    # FinalLayer
    fl = flow_net.final_layer
    w["final_linear_weight"] = _to_np(fl.linear.weight).T.copy()
    w["final_linear_bias"] = _to_np(fl.linear.bias)
    w["final_adaln_weight"] = _to_np(fl.adaLN_modulation[1].weight).T.copy()
    w["final_adaln_bias"] = _to_np(fl.adaLN_modulation[1].bias)

    return w


def _extract_eos_weights(flow_lm):
    """Extract EOS head, input_linear, bos_emb, and out_norm weights."""
    w = {}
    w["out_eos_weight"] = _to_np(flow_lm.out_eos.weight).T.copy()
    w["out_eos_bias"] = _to_np(flow_lm.out_eos.bias)
    w["input_linear_weight"] = _to_np(flow_lm.input_linear.weight).T.copy()
    w["input_linear_bias"] = _to_np(flow_lm.input_linear.bias)
    w["bos_emb"] = _to_np(flow_lm.bos_emb)

    # out_norm (LayerNorm with learned weight/bias)
    if hasattr(flow_lm, 'out_norm') and flow_lm.out_norm is not None:
        w["out_norm_weight"] = _to_np(flow_lm.out_norm.weight)
        w["out_norm_bias"] = _to_np(flow_lm.out_norm.bias)
    else:
        w["out_norm_weight"] = None
        w["out_norm_bias"] = None

    return w


def _extract_time_embed_constant(flow_net):
    """Pre-compute t_combined for s=0, t=1 (the only values used in inference).

    Sinusoidal embedding -> Linear -> SiLU -> Linear -> RMSNorm for each
    time_embed. Returns (time_embed[0](0) + time_embed[1](1)) / 2.
    """
    half_dim = FLOW_D_TIME_EMBED // 2  # 128

    def _sinusoidal_embed(t_val):
        ds = np.arange(half_dim, dtype=np.float64)
        freq = np.exp(-ds * 2.0 * np.log(ROPE_THETA) / FLOW_D_TIME_EMBED)
        args = t_val * freq
        # COS FIRST, then sin
        return np.concatenate([np.cos(args), np.sin(args)]).astype(np.float32)

    def _run_time_embed(idx, t_val):
        te = flow_net.time_embed[idx]
        x = _sinusoidal_embed(t_val)

        # Linear 1
        w1 = _to_np(te.mlp[0].weight).T
        b1 = _to_np(te.mlp[0].bias)
        x = x @ w1 + b1

        # SiLU (mlp[1] is SiLU activation)
        x = x * (1.0 / (1.0 + np.exp(-x)))

        # Linear 2
        w2 = _to_np(te.mlp[2].weight).T
        b2 = _to_np(te.mlp[2].bias)
        x = x @ w2 + b2

        # RMSNorm with alpha (mlp[3])
        alpha = _to_np(te.mlp[3].alpha)
        var = np.float64(1e-5) + np.var(x.astype(np.float64), ddof=1)
        rsqrt = 1.0 / np.sqrt(var)
        x = (x.astype(np.float64) * (alpha.astype(np.float64) * rsqrt)).astype(np.float32)

        return x

    t0_out = _run_time_embed(0, 0.0)
    t1_out = _run_time_embed(1, 1.0)
    t_combined = (t0_out + t1_out) / 2.0
    return t_combined


# ---------------------------------------------------------------------------
# RoPE table pre-computation
# ---------------------------------------------------------------------------

def _build_rope_tables():
    """Build interleaved RoPE cos/sin tables matching PyTorch layout.

    Returns:
        (cos_table, sin_table) each shape (MAX_SEQ, HEAD_DIM // 2)
    """
    half = HEAD_DIM // 2
    ds = np.arange(half, dtype=np.float64)
    freq = np.exp(-ds * 2.0 * np.log(ROPE_THETA) / HEAD_DIM)

    positions = np.arange(MAX_SEQ, dtype=np.float64)
    # Outer product: (MAX_SEQ, half)
    angles = np.outer(positions, freq)
    cos_table = np.cos(angles).astype(np.float32)
    sin_table = np.sin(angles).astype(np.float32)
    return cos_table, sin_table


# ---------------------------------------------------------------------------
# MPSGraph building helpers
# ---------------------------------------------------------------------------

def _build_layernorm(graph, x, weight_const, bias_const, eps):
    """Build LayerNorm in graph. Creates zero bias if bias_const is None."""
    g = graph._graph
    if bias_const is None:
        zero_bias = np.zeros(weight_const.shape(), dtype=_COMPUTE_DTYPE)
        bias_const = g.constantWithData_shape_dataType_(
            zero_bias.tobytes(), list(int(d) for d in weight_const.shape()), _MPS_COMPUTE_DT
        )
    return graph.layernorm(x, weight_const, bias_const, eps=eps)


def _build_gelu(graph, x):
    """Exact erf-based GELU: x * 0.5 * (1 + erf(x / sqrt(2)))."""
    g = graph._graph

    half = np.array(0.5, dtype=_COMPUTE_DTYPE)
    half_c = g.constantWithData_shape_dataType_(half.tobytes(), [1], _MPS_COMPUTE_DT)

    one = np.array(1.0, dtype=_COMPUTE_DTYPE)
    one_c = g.constantWithData_shape_dataType_(one.tobytes(), [1], _MPS_COMPUTE_DT)

    inv_sqrt2 = np.array(1.0 / np.sqrt(2.0), dtype=_COMPUTE_DTYPE)
    inv_sqrt2_c = g.constantWithData_shape_dataType_(inv_sqrt2.tobytes(), [1], _MPS_COMPUTE_DT)

    # x / sqrt(2)
    scaled = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        x, inv_sqrt2_c, "gelu_scale"
    )
    # erf(x / sqrt(2))
    erf_val = g.erfWithTensor_name_(scaled, "gelu_erf")
    # 1 + erf(...)
    one_plus_erf = g.additionWithPrimaryTensor_secondaryTensor_name_(
        one_c, erf_val, "gelu_1_plus_erf"
    )
    # 0.5 * (1 + erf(...))
    cdf = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        half_c, one_plus_erf, "gelu_cdf"
    )
    # x * cdf
    return g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        x, cdf, "gelu_out"
    )


def _build_rope(graph, q, k, pos_ph, cos_table_const, sin_table_const, layer_idx):
    """Apply interleaved RoPE rotation to Q and K tensors.

    q, k: shape (1, 1, NUM_HEADS, HEAD_DIM)
    pos_ph: scalar int32 position
    cos/sin_table_const: shape (MAX_SEQ, HEAD_DIM//2)
    """
    g = graph._graph
    half = HEAD_DIM // 2
    pfx = f"rope_L{layer_idx}"

    # Gather cos/sin for this position: (1, HEAD_DIM//2)
    cos_row = g.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name_(
        cos_table_const, pos_ph, 0, 0, f"{pfx}_cos_gather"
    )
    sin_row = g.gatherWithUpdatesTensor_indicesTensor_axis_batchDimensions_name_(
        sin_table_const, pos_ph, 0, 0, f"{pfx}_sin_gather"
    )

    # Reshape to broadcast: (1, 1, 1, HEAD_DIM//2)
    cos_bc = g.reshapeTensor_withShape_name_(cos_row, [1, 1, 1, half], f"{pfx}_cos_bc")
    sin_bc = g.reshapeTensor_withShape_name_(sin_row, [1, 1, 1, half], f"{pfx}_sin_bc")

    def _apply_rope(tensor, name):
        # Reshape from (1,1,H,D) to (1,1,H,D//2,2)
        t5d = g.reshapeTensor_withShape_name_(
            tensor, [1, 1, NUM_HEADS, half, 2], f"{pfx}_{name}_to5d"
        )
        # Extract real (dim=4, start=0, len=1) and imag (dim=4, start=1, len=1)
        real = g.sliceTensor_dimension_start_length_name_(
            t5d, 4, 0, 1, f"{pfx}_{name}_real"
        )
        imag = g.sliceTensor_dimension_start_length_name_(
            t5d, 4, 1, 1, f"{pfx}_{name}_imag"
        )

        # Squeeze last dim for broadcast: (1,1,H,D//2)
        real_sq = g.reshapeTensor_withShape_name_(
            real, [1, 1, NUM_HEADS, half], f"{pfx}_{name}_real_sq"
        )
        imag_sq = g.reshapeTensor_withShape_name_(
            imag, [1, 1, NUM_HEADS, half], f"{pfx}_{name}_imag_sq"
        )

        # out_r = r * cos - i * sin
        r_cos = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
            real_sq, cos_bc, f"{pfx}_{name}_r_cos"
        )
        i_sin = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
            imag_sq, sin_bc, f"{pfx}_{name}_i_sin"
        )
        out_r = g.subtractionWithPrimaryTensor_secondaryTensor_name_(
            r_cos, i_sin, f"{pfx}_{name}_out_r"
        )

        # out_i = r * sin + i * cos
        r_sin = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
            real_sq, sin_bc, f"{pfx}_{name}_r_sin"
        )
        i_cos = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
            imag_sq, cos_bc, f"{pfx}_{name}_i_cos"
        )
        out_i = g.additionWithPrimaryTensor_secondaryTensor_name_(
            r_sin, i_cos, f"{pfx}_{name}_out_i"
        )

        # Reshape to (1,1,H,D//2,1) for stacking
        out_r_5d = g.reshapeTensor_withShape_name_(
            out_r, [1, 1, NUM_HEADS, half, 1], f"{pfx}_{name}_out_r_5d"
        )
        out_i_5d = g.reshapeTensor_withShape_name_(
            out_i, [1, 1, NUM_HEADS, half, 1], f"{pfx}_{name}_out_i_5d"
        )

        # Stack [out_r, out_i] on dim 4
        stacked = g.concatTensors_dimension_name_(
            [out_r_5d, out_i_5d], 4, f"{pfx}_{name}_stack"
        )

        # Reshape back to (1,1,H,D)
        return g.reshapeTensor_withShape_name_(
            stacked, [1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_{name}_out"
        )

    q_rot = _apply_rope(q, "q")
    k_rot = _apply_rope(k, "k")
    return q_rot, k_rot


def _build_kv_cache_update(graph, kv_cache, k_new, v_new, pos_ph, layer_idx):
    """Update KV cache at position using one-hot scatter.

    kv_cache: (2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM) — [K, V] stacked on dim 0
    k_new, v_new: (1, 1, NUM_HEADS, HEAD_DIM) — single token
    pos_ph: scalar int32 position
    """
    g = graph._graph
    pfx = f"kv_L{layer_idx}"

    # Split K and V from cache
    k_cache = g.sliceTensor_dimension_start_length_name_(
        kv_cache, 0, 0, 1, f"{pfx}_k_cache"
    )
    v_cache = g.sliceTensor_dimension_start_length_name_(
        kv_cache, 0, 1, 1, f"{pfx}_v_cache"
    )

    # One-hot at position: (1, MAX_SEQ)
    one_hot = g.oneHotWithIndicesTensor_depth_axis_dataType_onValue_offValue_name_(
        pos_ph, MAX_SEQ, 1, _MPS_COMPUTE_DT,
        np.array(1.0, dtype=_COMPUTE_DTYPE).item(),
        np.array(0.0, dtype=_COMPUTE_DTYPE).item(),
        f"{pfx}_onehot"
    )
    # Reshape to (1, 1, MAX_SEQ, 1, 1) for 5D broadcasting
    one_hot_5d = g.reshapeTensor_withShape_name_(
        one_hot, [1, 1, MAX_SEQ, 1, 1], f"{pfx}_onehot_5d"
    )

    # inv_mask = 1 - one_hot
    one_val = np.array(1.0, dtype=_COMPUTE_DTYPE)
    one_c = g.constantWithData_shape_dataType_(one_val.tobytes(), [1], _MPS_COMPUTE_DT)
    inv_mask = g.subtractionWithPrimaryTensor_secondaryTensor_name_(
        one_c, one_hot_5d, f"{pfx}_inv_mask"
    )

    # Reshape k_new/v_new to (1, 1, 1, NUM_HEADS, HEAD_DIM) for scatter
    k_new_5d = g.reshapeTensor_withShape_name_(
        k_new, [1, 1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_k_new_5d"
    )
    v_new_5d = g.reshapeTensor_withShape_name_(
        v_new, [1, 1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_v_new_5d"
    )

    # k_updated = k_cache * inv_mask + k_new * one_hot
    k_kept = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        k_cache, inv_mask, f"{pfx}_k_kept"
    )
    k_scatter = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        k_new_5d, one_hot_5d, f"{pfx}_k_scatter"
    )
    k_updated = g.additionWithPrimaryTensor_secondaryTensor_name_(
        k_kept, k_scatter, f"{pfx}_k_updated"
    )

    # v_updated = v_cache * inv_mask + v_new * one_hot
    v_kept = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        v_cache, inv_mask, f"{pfx}_v_kept"
    )
    v_scatter = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        v_new_5d, one_hot_5d, f"{pfx}_v_scatter"
    )
    v_updated = g.additionWithPrimaryTensor_secondaryTensor_name_(
        v_kept, v_scatter, f"{pfx}_v_updated"
    )

    # Concat K and V back on dim 0: (2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)
    kv_updated = g.concatTensors_dimension_name_(
        [k_updated, v_updated], 0, f"{pfx}_kv_updated"
    )
    return kv_updated


def _build_attention_with_kv_cache(
    graph, x, pos_ph, kv_cache_ph,
    qkv_w, qkv_b, out_w, out_b,
    cos_table_const, sin_table_const, layer_idx
):
    """Full multi-head attention with RoPE and KV cache.

    x: (1, 1, D_MODEL)
    Returns: (attn_out, kv_cache_updated)
    """
    g = graph._graph
    pfx = f"attn_L{layer_idx}"

    # QKV projection: (1, 1, D_MODEL) @ (D_MODEL, 3*D_MODEL) = (1, 1, 3*D_MODEL)
    qkv = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        x, qkv_w, f"{pfx}_qkv_matmul"
    )
    if qkv_b is not None:
        qkv = g.additionWithPrimaryTensor_secondaryTensor_name_(
            qkv, qkv_b, f"{pfx}_qkv_bias"
        )

    # Split Q, K, V: each (1, 1, D_MODEL)
    q = g.sliceTensor_dimension_start_length_name_(qkv, 2, 0, D_MODEL, f"{pfx}_q")
    k = g.sliceTensor_dimension_start_length_name_(qkv, 2, D_MODEL, D_MODEL, f"{pfx}_k")
    v = g.sliceTensor_dimension_start_length_name_(qkv, 2, 2 * D_MODEL, D_MODEL, f"{pfx}_v")

    # Reshape to multi-head: (1, 1, NUM_HEADS, HEAD_DIM)
    q = g.reshapeTensor_withShape_name_(q, [1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_q_mh")
    k = g.reshapeTensor_withShape_name_(k, [1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_k_mh")
    v = g.reshapeTensor_withShape_name_(v, [1, 1, NUM_HEADS, HEAD_DIM], f"{pfx}_v_mh")

    # Apply RoPE to Q and K
    q, k = _build_rope(graph, q, k, pos_ph, cos_table_const, sin_table_const, layer_idx)

    # Update KV cache
    kv_updated = _build_kv_cache_update(graph, kv_cache_ph, k, v, pos_ph, layer_idx)

    # Read full K and V from updated cache
    # kv_updated: (2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)
    k_full = g.sliceTensor_dimension_start_length_name_(
        kv_updated, 0, 0, 1, f"{pfx}_k_full"
    )  # (1, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)
    v_full = g.sliceTensor_dimension_start_length_name_(
        kv_updated, 0, 1, 1, f"{pfx}_v_full"
    )  # (1, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)

    # Transpose to attention layout:
    # Q: (1, 1, NUM_HEADS, HEAD_DIM) -> (1, NUM_HEADS, 1, HEAD_DIM)
    q_t = g.transposeTensor_dimension_withDimension_name_(q, 1, 2, f"{pfx}_q_t")

    # K_full: (1, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM) -> squeeze dim 0 -> (1, MAX_SEQ, NUM_HEADS, HEAD_DIM)
    k_full_4d = g.reshapeTensor_withShape_name_(
        k_full, [1, MAX_SEQ, NUM_HEADS, HEAD_DIM], f"{pfx}_k_full_4d"
    )
    # -> (1, NUM_HEADS, MAX_SEQ, HEAD_DIM)
    k_t = g.transposeTensor_dimension_withDimension_name_(k_full_4d, 1, 2, f"{pfx}_k_t")

    # V_full similarly
    v_full_4d = g.reshapeTensor_withShape_name_(
        v_full, [1, MAX_SEQ, NUM_HEADS, HEAD_DIM], f"{pfx}_v_full_4d"
    )
    v_t = g.transposeTensor_dimension_withDimension_name_(v_full_4d, 1, 2, f"{pfx}_v_t")

    # Q @ K^T: (1, NUM_HEADS, 1, HEAD_DIM) @ (1, NUM_HEADS, HEAD_DIM, MAX_SEQ)
    k_t_t = g.transposeTensor_dimension_withDimension_name_(k_t, 2, 3, f"{pfx}_k_t_t")
    scores = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        q_t, k_t_t, f"{pfx}_scores"
    )

    # Scale by 1/sqrt(HEAD_DIM)
    scale = np.array(1.0 / np.sqrt(float(HEAD_DIM)), dtype=_COMPUTE_DTYPE)
    scale_c = g.constantWithData_shape_dataType_(scale.tobytes(), [1], _MPS_COMPUTE_DT)
    scores = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        scores, scale_c, f"{pfx}_scaled_scores"
    )

    # Causal mask: arange(MAX_SEQ) <= position
    arange_vals = np.arange(MAX_SEQ, dtype=np.int32)
    arange_c = g.constantWithData_shape_dataType_(
        arange_vals.tobytes(), [1, 1, 1, MAX_SEQ], MPSG.MPSDataTypeInt32
    )
    # Broadcast pos to same shape
    pos_bc = g.reshapeTensor_withShape_name_(pos_ph, [1, 1, 1, 1], f"{pfx}_pos_bc")

    # mask = (arange <= position) as bool
    mask_bool = g.lessThanOrEqualToWithPrimaryTensor_secondaryTensor_name_(
        arange_c, pos_bc, f"{pfx}_mask_le"
    )

    # Cast mask to compute dtype
    mask_float = g.castTensor_toType_name_(mask_bool, _MPS_COMPUTE_DT, f"{pfx}_mask_float")

    # (1 - mask) * neg_inf
    one_arr = np.array(1.0, dtype=_COMPUTE_DTYPE)
    one_c = g.constantWithData_shape_dataType_(one_arr.tobytes(), [1], _MPS_COMPUTE_DT)
    inv_mask = g.subtractionWithPrimaryTensor_secondaryTensor_name_(
        one_c, mask_float, f"{pfx}_inv_mask"
    )

    neg_inf_val = -65504.0 if _COMPUTE_DTYPE == np.float16 else -1e9
    neg_inf_arr = np.array(neg_inf_val, dtype=_COMPUTE_DTYPE)
    neg_inf_c = g.constantWithData_shape_dataType_(neg_inf_arr.tobytes(), [1], _MPS_COMPUTE_DT)
    mask_addend = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        inv_mask, neg_inf_c, f"{pfx}_mask_addend"
    )

    scores = g.additionWithPrimaryTensor_secondaryTensor_name_(
        scores, mask_addend, f"{pfx}_masked_scores"
    )

    # Softmax on last axis
    weights = g.softMaxWithTensor_axis_name_(scores, 3, f"{pfx}_softmax")

    # weights @ V: (1, NUM_HEADS, 1, MAX_SEQ) @ (1, NUM_HEADS, MAX_SEQ, HEAD_DIM)
    attn_out = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        weights, v_t, f"{pfx}_attn_out"
    )

    # Reshape back: (1, NUM_HEADS, 1, HEAD_DIM) -> (1, 1, NUM_HEADS, HEAD_DIM) -> (1, 1, D_MODEL)
    attn_out = g.transposeTensor_dimension_withDimension_name_(attn_out, 1, 2, f"{pfx}_attn_unhead")
    attn_out = g.reshapeTensor_withShape_name_(attn_out, [1, 1, D_MODEL], f"{pfx}_attn_flat")

    # Output projection
    attn_out = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        attn_out, out_w, f"{pfx}_out_proj"
    )
    if out_b is not None:
        attn_out = g.additionWithPrimaryTensor_secondaryTensor_name_(
            attn_out, out_b, f"{pfx}_out_proj_bias"
        )

    return attn_out, kv_updated


def _build_ffn_gelu(graph, x, up_w, up_b, down_w, down_b):
    """FFN with GELU: Linear -> GELU -> Linear."""
    g = graph._graph

    # Up projection
    h = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        x, up_w, "ffn_up"
    )
    if up_b is not None:
        h = g.additionWithPrimaryTensor_secondaryTensor_name_(h, up_b, "ffn_up_bias")

    # GELU activation
    h = _build_gelu(graph, h)

    # Down projection
    h = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        h, down_w, "ffn_down"
    )
    if down_b is not None:
        h = g.additionWithPrimaryTensor_secondaryTensor_name_(h, down_b, "ffn_down_bias")

    return h


def _build_transformer_layer_with_kv(
    graph, x, pos_ph, kv_cache_ph,
    layer_w, cos_table_const, sin_table_const, layer_idx
):
    """Pre-norm transformer layer: LN1 -> Attention -> Residual -> LN2 -> FFN -> Residual."""

    # LayerNorm 1
    ln1_out = _build_layernorm(
        graph, x,
        layer_w["norm1_weight"], layer_w["norm1_bias"],
        LN_EPS
    )

    # Self-attention with KV cache
    attn_out, kv_updated = _build_attention_with_kv_cache(
        graph, ln1_out, pos_ph, kv_cache_ph,
        layer_w["qkv_weight"], layer_w["qkv_bias"],
        layer_w["out_proj_weight"], layer_w["out_proj_bias"],
        cos_table_const, sin_table_const, layer_idx
    )

    # Residual connection
    g = graph._graph
    x = g.additionWithPrimaryTensor_secondaryTensor_name_(
        x, attn_out, f"residual1_L{layer_idx}"
    )

    # LayerNorm 2
    ln2_out = _build_layernorm(
        graph, x,
        layer_w["norm2_weight"], layer_w["norm2_bias"],
        LN_EPS
    )

    # FFN with GELU
    ffn_out = _build_ffn_gelu(
        graph, ln2_out,
        layer_w["ffn_up_weight"], layer_w["ffn_up_bias"],
        layer_w["ffn_down_weight"], layer_w["ffn_down_bias"]
    )

    # Residual connection
    x = g.additionWithPrimaryTensor_secondaryTensor_name_(
        x, ffn_out, f"residual2_L{layer_idx}"
    )

    return x, kv_updated


def _build_flow_adaln_resblock(graph, x, cond, w_const, block_idx):
    """AdaLN ResBlock: SiLU(cond) -> Linear -> chunk(3) as (shift, scale, gate).

    modulate = in_ln(x) * (1 + scale) + shift
    mlp = Linear -> SiLU -> Linear
    output = x + gate * mlp_out
    """
    g = graph._graph
    pfx = f"resblk_{block_idx}"

    # adaLN: SiLU(cond) then linear
    cond_silu = graph.silu(cond)
    adaln_out = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        cond_silu, w_const["adaln_weight"], f"{pfx}_adaln_mm"
    )
    adaln_out = g.additionWithPrimaryTensor_secondaryTensor_name_(
        adaln_out, w_const["adaln_bias"], f"{pfx}_adaln_bias"
    )

    # chunk(3) -> (shift, scale, gate) — SHIFT FIRST
    shift = g.sliceTensor_dimension_start_length_name_(
        adaln_out, -1, 0, FLOW_D_MODEL, f"{pfx}_shift"
    )
    scale = g.sliceTensor_dimension_start_length_name_(
        adaln_out, -1, FLOW_D_MODEL, FLOW_D_MODEL, f"{pfx}_scale"
    )
    gate = g.sliceTensor_dimension_start_length_name_(
        adaln_out, -1, 2 * FLOW_D_MODEL, FLOW_D_MODEL, f"{pfx}_gate"
    )

    # in_ln(x)
    ln_out = _build_layernorm(
        graph, x,
        w_const["in_ln_weight"], w_const["in_ln_bias"],
        LN_EPS
    )

    # modulate = in_ln(x) * (1 + scale) + shift
    ones_arr = np.ones([1], dtype=_COMPUTE_DTYPE)
    ones_c = g.constantWithData_shape_dataType_(ones_arr.tobytes(), [1], _MPS_COMPUTE_DT)
    one_plus_scale = g.additionWithPrimaryTensor_secondaryTensor_name_(
        ones_c, scale, f"{pfx}_1_plus_scale"
    )
    modulated = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        ln_out, one_plus_scale, f"{pfx}_modulate_scale"
    )
    modulated = g.additionWithPrimaryTensor_secondaryTensor_name_(
        modulated, shift, f"{pfx}_modulate_shift"
    )

    # MLP: Linear -> SiLU -> Linear
    h = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        modulated, w_const["mlp0_weight"], f"{pfx}_mlp0"
    )
    h = g.additionWithPrimaryTensor_secondaryTensor_name_(
        h, w_const["mlp0_bias"], f"{pfx}_mlp0_bias"
    )
    h = graph.silu(h)
    h = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        h, w_const["mlp2_weight"], f"{pfx}_mlp2"
    )
    h = g.additionWithPrimaryTensor_secondaryTensor_name_(
        h, w_const["mlp2_bias"], f"{pfx}_mlp2_bias"
    )

    # output = x + gate * mlp_out
    gated = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        gate, h, f"{pfx}_gate_mul"
    )
    return g.additionWithPrimaryTensor_secondaryTensor_name_(
        x, gated, f"{pfx}_residual"
    )


def _build_complete_unified_graph(
    graph, seq_ph, noise_ph, pos_ph, kv_cache_phs,
    layer_w_consts, eos_w_consts, flow_w_consts,
    cos_table_const, sin_table_const, t_combined_const
):
    """Build the complete unified MPSGraph for the entire Pocket TTS forward pass.

    Returns: (latent, eos_logit, transformer_out_2d, kv_cache_outs)
    """
    g = graph._graph

    # -----------------------------------------------------------------------
    # Stage 0: BOS handling + input_linear
    # -----------------------------------------------------------------------

    # Replace NaN values with bos_emb: selectWithPredicate(isNaN, bos_emb, seq_input)
    is_nan = g.isNaNWithTensor_name_(seq_ph, "is_nan")
    bos_emb_bc = g.reshapeTensor_withShape_name_(
        eos_w_consts["bos_emb"], [1, 1, FLOW_D_INPUT], "bos_emb_bc"
    )
    x = g.selectWithPredicateTensor_truePredicateTensor_falsePredicateTensor_name_(
        is_nan, bos_emb_bc, seq_ph, "bos_select"
    )

    # input_linear: (1, 1, FLOW_D_INPUT) -> (1, 1, D_MODEL)
    x = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        x, eos_w_consts["input_linear_weight"], "input_linear_mm"
    )
    if eos_w_consts["input_linear_bias"] is not None:
        x = g.additionWithPrimaryTensor_secondaryTensor_name_(
            x, eos_w_consts["input_linear_bias"], "input_linear_bias"
        )

    # -----------------------------------------------------------------------
    # Stage 1: 6 transformer layers with KV cache
    # -----------------------------------------------------------------------
    kv_cache_outs = []
    for i in range(NUM_LAYERS):
        x, kv_updated = _build_transformer_layer_with_kv(
            graph, x, pos_ph, kv_cache_phs[i],
            layer_w_consts[i], cos_table_const, sin_table_const, i
        )
        kv_cache_outs.append(kv_updated)

    # -----------------------------------------------------------------------
    # Stage 1.5: out_norm (LayerNorm with learned weight/bias)
    # -----------------------------------------------------------------------
    if eos_w_consts.get("out_norm_weight") is not None:
        x = _build_layernorm(
            graph, x,
            eos_w_consts["out_norm_weight"], eos_w_consts["out_norm_bias"],
            1e-5
        )

    # Save transformer output for EOS and flow conditioning
    transformer_out = x  # (1, 1, D_MODEL)

    # -----------------------------------------------------------------------
    # Stage 2: EOS logit
    # -----------------------------------------------------------------------
    # Flatten to 2D for EOS: (1, D_MODEL)
    transformer_out_2d = g.reshapeTensor_withShape_name_(
        transformer_out, [1, D_MODEL], "transformer_out_2d"
    )

    eos_logit = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        transformer_out_2d, eos_w_consts["out_eos_weight"], "eos_mm"
    )
    if eos_w_consts["out_eos_bias"] is not None:
        eos_logit = g.additionWithPrimaryTensor_secondaryTensor_name_(
            eos_logit, eos_w_consts["out_eos_bias"], "eos_bias"
        )

    # -----------------------------------------------------------------------
    # Stage 3: Flow net
    # -----------------------------------------------------------------------

    # cond_embed(transformer_out_2d): (1, D_MODEL) -> (1, FLOW_D_COND_EMBED)
    cond = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        transformer_out_2d, flow_w_consts["cond_embed_weight"], "cond_embed_mm"
    )
    cond = g.additionWithPrimaryTensor_secondaryTensor_name_(
        cond, flow_w_consts["cond_embed_bias"], "cond_embed_bias"
    )

    # y = t_combined + cond_embed
    y = g.additionWithPrimaryTensor_secondaryTensor_name_(
        t_combined_const, cond, "flow_y"
    )

    # input_proj(noise): (1, FLOW_D_INPUT) -> (1, FLOW_D_MODEL)
    flow_x = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        noise_ph, flow_w_consts["input_proj_weight"], "input_proj_mm"
    )
    flow_x = g.additionWithPrimaryTensor_secondaryTensor_name_(
        flow_x, flow_w_consts["input_proj_bias"], "input_proj_bias"
    )

    # 6 AdaLN ResBlocks
    for bi in range(FLOW_NUM_RESBLOCKS):
        block_w = {
            "in_ln_weight": flow_w_consts[f"resblock_{bi}_in_ln_weight"],
            "in_ln_bias": flow_w_consts[f"resblock_{bi}_in_ln_bias"],
            "mlp0_weight": flow_w_consts[f"resblock_{bi}_mlp0_weight"],
            "mlp0_bias": flow_w_consts[f"resblock_{bi}_mlp0_bias"],
            "mlp2_weight": flow_w_consts[f"resblock_{bi}_mlp2_weight"],
            "mlp2_bias": flow_w_consts[f"resblock_{bi}_mlp2_bias"],
            "adaln_weight": flow_w_consts[f"resblock_{bi}_adaln_weight"],
            "adaln_bias": flow_w_consts[f"resblock_{bi}_adaln_bias"],
        }
        flow_x = _build_flow_adaln_resblock(graph, flow_x, y, block_w, bi)

    # FinalLayer: SiLU(y) -> linear -> chunk(2) as (shift, scale) — SHIFT FIRST
    y_silu = graph.silu(y)
    final_adaln = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        y_silu, flow_w_consts["final_adaln_weight"], "final_adaln_mm"
    )
    final_adaln = g.additionWithPrimaryTensor_secondaryTensor_name_(
        final_adaln, flow_w_consts["final_adaln_bias"], "final_adaln_bias"
    )

    # chunk(2) -> (shift, scale)
    final_shift = g.sliceTensor_dimension_start_length_name_(
        final_adaln, -1, 0, FLOW_D_MODEL, "final_shift"
    )
    final_scale = g.sliceTensor_dimension_start_length_name_(
        final_adaln, -1, FLOW_D_MODEL, FLOW_D_MODEL, "final_scale"
    )

    # norm_final: LayerNorm(elementwise_affine=False, eps=1e-6)
    # Compute manually: mean and variance along last axis
    flow_mean = g.meanOfTensor_axes_name_(flow_x, [-1], "flow_final_mean")
    flow_var = g.varianceOfTensor_axes_name_(flow_x, [-1], "flow_final_var")

    eps_arr = np.array(1e-6, dtype=_COMPUTE_DTYPE)
    eps_c = g.constantWithData_shape_dataType_(eps_arr.tobytes(), [1], _MPS_COMPUTE_DT)
    flow_var_eps = g.additionWithPrimaryTensor_secondaryTensor_name_(
        flow_var, eps_c, "flow_final_var_eps"
    )
    flow_std = g.squareRootWithTensor_name_(flow_var_eps, "flow_final_std")
    flow_centered = g.subtractionWithPrimaryTensor_secondaryTensor_name_(
        flow_x, flow_mean, "flow_final_center"
    )
    flow_normed = g.divisionWithPrimaryTensor_secondaryTensor_name_(
        flow_centered, flow_std, "flow_final_normed"
    )

    # modulate: normed * (1 + scale) + shift
    ones_arr = np.ones([1], dtype=_COMPUTE_DTYPE)
    ones_c = g.constantWithData_shape_dataType_(ones_arr.tobytes(), [1], _MPS_COMPUTE_DT)
    one_plus_scale = g.additionWithPrimaryTensor_secondaryTensor_name_(
        ones_c, final_scale, "final_1_plus_scale"
    )
    flow_modulated = g.multiplicationWithPrimaryTensor_secondaryTensor_name_(
        flow_normed, one_plus_scale, "final_modulate_scale"
    )
    flow_modulated = g.additionWithPrimaryTensor_secondaryTensor_name_(
        flow_modulated, final_shift, "final_modulate_shift"
    )

    # Final linear -> flow_output
    flow_output = g.matrixMultiplicationWithPrimaryTensor_secondaryTensor_name_(
        flow_modulated, flow_w_consts["final_linear_weight"], "final_linear_mm"
    )
    flow_output = g.additionWithPrimaryTensor_secondaryTensor_name_(
        flow_output, flow_w_consts["final_linear_bias"], "final_linear_bias"
    )

    # latent = noise + flow_output
    latent = g.additionWithPrimaryTensor_secondaryTensor_name_(
        noise_ph, flow_output, "latent"
    )

    return latent, eos_logit, transformer_out_2d, kv_cache_outs


# ---------------------------------------------------------------------------
# UnifiedPocketTTS class
# ---------------------------------------------------------------------------

class UnifiedPocketTTS:
    """Metal GPU accelerated inference engine for Pocket TTS.

    Builds a single MPSGraph that runs the entire model forward pass
    (transformer + flow_net + EOS) in one GPU dispatch with zero-copy
    KV caches via persistent MTLBuffers.
    """

    def __init__(self, model, use_fp16=True):
        self.model = model
        self.use_fp16 = use_fp16
        self._np_dtype = np.float16 if use_fp16 else np.float32
        self._metal_position = 0
        self._metal_needs_sync = True

        self._engine = MPSGraphEngine.default()
        self.device = self._engine.device

        self._extract_all_weights()
        self._rope_cos, self._rope_sin = _build_rope_tables()
        self._compile_unified_graph()
        self._init_kv_caches()

    def _extract_all_weights(self):
        """Extract all model weights to numpy arrays."""
        flm = self.model.flow_lm

        # Transformer layer weights
        self._layer_weights = []
        for layer in flm.transformer.layers:
            self._layer_weights.append(_extract_layer_weights(layer))

        # EOS/input weights
        self._eos_weights = _extract_eos_weights(flm)

        # Flow net weights
        self._flow_weights = _extract_flow_net_weights(flm.flow_net)

        # Pre-compute time embedding constant
        self._t_combined = _extract_time_embed_constant(flm.flow_net)

        # Convert to FP16 if needed
        if self.use_fp16:
            for lw in self._layer_weights:
                for k, v in lw.items():
                    if v is not None:
                        lw[k] = v.astype(np.float16)
            for k, v in self._eos_weights.items():
                if v is not None:
                    self._eos_weights[k] = v.astype(np.float16)
            for k, v in self._flow_weights.items():
                if v is not None:
                    self._flow_weights[k] = v.astype(np.float16)
            self._t_combined = self._t_combined.astype(np.float16)
            self._rope_cos, self._rope_sin = None, None  # Will be rebuilt after

    def _compile_unified_graph(self):
        """Build and compile the complete unified MPSGraph."""
        _set_compute_dtype(self.use_fp16)

        # Rebuild rope tables in compute dtype if needed
        if self._rope_cos is None:
            cos_tab, sin_tab = _build_rope_tables()
            self._rope_cos = cos_tab.astype(self._np_dtype)
            self._rope_sin = sin_tab.astype(self._np_dtype)
        else:
            self._rope_cos = self._rope_cos.astype(self._np_dtype)
            self._rope_sin = self._rope_sin.astype(self._np_dtype)

        graph = self._engine.new_graph()
        g = graph._graph

        # Placeholders
        seq_ph = graph.placeholder("x", shape=(1, 1, FLOW_D_INPUT), dtype=self._np_dtype)
        noise_ph = graph.placeholder("noise", shape=(1, FLOW_D_INPUT), dtype=self._np_dtype)
        pos_ph = graph.placeholder("position", shape=(1,), dtype=np.int32)

        kv_cache_phs = []
        for i in range(NUM_LAYERS):
            kv_ph = graph.placeholder(
                f"kv_{i}",
                shape=(2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM),
                dtype=self._np_dtype
            )
            kv_cache_phs.append(kv_ph)

        # Bake all weights as constants
        layer_w_consts = []
        for i, lw in enumerate(self._layer_weights):
            lw_c = {}
            for k, v in lw.items():
                if v is not None:
                    lw_c[k] = graph.constant(f"L{i}_{k}", v)
                else:
                    lw_c[k] = None
            layer_w_consts.append(lw_c)

        eos_w_consts = {}
        for k, v in self._eos_weights.items():
            if v is not None:
                eos_w_consts[k] = graph.constant(f"eos_{k}", v)
            else:
                eos_w_consts[k] = None

        flow_w_consts = {}
        for k, v in self._flow_weights.items():
            if v is not None:
                flow_w_consts[k] = graph.constant(f"flow_{k}", v)
            else:
                flow_w_consts[k] = None

        cos_table_const = graph.constant("rope_cos", self._rope_cos)
        sin_table_const = graph.constant("rope_sin", self._rope_sin)
        t_combined_const = graph.constant("t_combined", self._t_combined.reshape(1, -1))

        # Build complete graph
        latent, eos_logit, transformer_out_2d, kv_cache_outs = _build_complete_unified_graph(
            graph, seq_ph, noise_ph, pos_ph, kv_cache_phs,
            layer_w_consts, eos_w_consts, flow_w_consts,
            cos_table_const, sin_table_const, t_combined_const
        )

        # Cast outputs to float32 if using FP16
        if self.use_fp16:
            latent = g.castTensor_toType_name_(latent, MPSG.MPSDataTypeFloat32, "latent_f32")
            eos_logit = g.castTensor_toType_name_(eos_logit, MPSG.MPSDataTypeFloat32, "eos_f32")
            transformer_out_2d = g.castTensor_toType_name_(
                transformer_out_2d, MPSG.MPSDataTypeFloat32, "trans_out_f32"
            )

        # Compile: outputs = [latent, eos_logit, transformer_out_2d, kv_0..5]
        all_outputs = [latent, eos_logit, transformer_out_2d] + kv_cache_outs
        self._compiled_graph = graph.compile(outputs=all_outputs)

    def _init_kv_caches(self):
        """Create persistent MTLBuffers for zero-copy KV caches."""
        shape = (2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)
        nbytes = int(np.prod(shape)) * np.dtype(self._np_dtype).itemsize

        self._kv_buffers = []
        self._kv_views = []

        for i in range(NUM_LAYERS):
            buf = self.device.newBufferWithLength_options_(nbytes, 0)  # StorageModeShared
            raw_view = buf.contents().as_buffer(nbytes)
            np_view = np.frombuffer(raw_view, dtype=self._np_dtype).reshape(shape)
            self._kv_buffers.append(buf)
            self._kv_views.append(np_view)

        # Backward compat
        self.kv_caches = self._kv_views

        # Zero all caches
        self.reset()

    def reset(self):
        """Zero all KV caches."""
        for view in self._kv_views:
            view[:] = 0

    def step_zerocopy(self, x_np, noise_np, position):
        """Run one autoregressive step with zero-copy KV cache I/O.

        Args:
            x_np: Input token embedding, shape (1, 1, FLOW_D_INPUT).
            noise_np: Random noise, shape (1, FLOW_D_INPUT).
            position: Integer position in the sequence.

        Returns:
            (latent, eos_logit, transformer_out_2d) as float32 numpy arrays.
        """
        x_np = np.ascontiguousarray(x_np, dtype=self._np_dtype)
        noise_np = np.ascontiguousarray(noise_np, dtype=self._np_dtype)
        pos_np = np.array([position], dtype=np.int32)

        kv_shape = (2, 1, MAX_SEQ, NUM_HEADS, HEAD_DIM)

        feeds_numpy = {
            "x": x_np,
            "noise": noise_np,
            "position": pos_np,
        }

        feeds_buffer = {}
        for i in range(NUM_LAYERS):
            feeds_buffer[f"kv_{i}"] = (self._kv_buffers[i], kv_shape, self._np_dtype)

        output_buffers = {}
        for i in range(NUM_LAYERS):
            output_buffers[3 + i] = (self._kv_buffers[i], kv_shape, self._np_dtype)

        results = self._compiled_graph.run_with_buffers(
            feeds_numpy=feeds_numpy,
            feeds_buffer=feeds_buffer,
            output_buffers=output_buffers,
        )

        latent = results[0]           # float32
        eos_logit = results[1]        # float32
        transformer_out_2d = results[2]  # float32

        return latent, eos_logit, transformer_out_2d

    def _sync_kv_from_model_state(self, model_state):
        """Copy KV cache from PyTorch model state to Metal MTLBuffers."""
        import torch
        layers = self.model.flow_lm.transformer.layers
        for i, layer in enumerate(layers):
            sa = layer.self_attn
            name = sa._module_absolute_name
            cache_state = model_state[name]
            cache = cache_state["cache"]
            # current_end is a tensor whose .shape[0] encodes the position count
            current_end = cache_state["current_end"].shape[0]

            view = self._kv_views[i]
            copy_len = min(current_end, cache.shape[2], MAX_SEQ)
            if copy_len > 0:
                cache_np = cache[:, :, :copy_len, :, :].detach().cpu().float().numpy()
                view[:, :, :copy_len, :, :] = cache_np.astype(self._np_dtype)

            # Zero positions beyond valid data (avoid NaN from expanded cache)
            if copy_len < MAX_SEQ:
                view[:, :, copy_len:, :, :] = 0

        self._metal_position = current_end

    def _sync_kv_to_model_state(self, model_state):
        """Copy the single newly-updated position back to PyTorch model state."""
        import torch
        pos = self._metal_position
        layers = self.model.flow_lm.transformer.layers
        for i, layer in enumerate(layers):
            sa = layer.self_attn
            name = sa._module_absolute_name
            cache_state = model_state[name]

            # Copy single position (do NOT update current_end — model's increment_steps handles it)
            if 0 <= pos < cache_state["cache"].shape[2] and pos < MAX_SEQ:
                kv_slice = self._kv_views[i][:, :, pos, :, :].astype(np.float32).copy()
                cache_state["cache"][:, :, pos, :, :] = torch.from_numpy(kv_slice)

    def _warmup_graph(self):
        """Run a dummy step to trigger MPSGraph JIT compilation.

        Without this, the first real step takes ~460ms for compilation.
        After warmup, each step takes ~7ms.
        """
        dummy_x = np.zeros((1, 1, FLOW_D_INPUT), dtype=self._np_dtype)
        dummy_noise = np.zeros((1, FLOW_D_INPUT), dtype=self._np_dtype)
        self.step_zerocopy(dummy_x, dummy_noise, 0)
        self.reset()  # Clear the dummy KV write

    def patch_model(self):
        """Monkey-patch the model's forward method to use Metal acceleration."""
        import torch
        flm = self.model.flow_lm
        self._original_forward = flm.forward
        self._metal_needs_sync = True
        self._metal_position = 0

        # Warmup: trigger MPSGraph JIT compilation now, not on first chunk
        if not hasattr(self, '_graph_warmed_up') or not self._graph_warmed_up:
            self._warmup_graph()
            self._graph_warmed_up = True

        engine = self

        def _metal_forward(
            self_flm, sequence, text_embeddings, model_state,
            lsd_decode_steps, temp, noise_clamp, eos_threshold,
        ):
            is_text_step = text_embeddings.numel() > 0
            is_multi_token = sequence.shape[1] > 1

            if is_text_step or is_multi_token:
                result = engine._original_forward(
                    sequence=sequence, text_embeddings=text_embeddings,
                    model_state=model_state, lsd_decode_steps=lsd_decode_steps,
                    temp=temp, noise_clamp=noise_clamp, eos_threshold=eos_threshold,
                )
                engine._metal_needs_sync = True
                return result

            # Single-token autoregressive — use Metal
            if engine._metal_needs_sync:
                engine._sync_kv_from_model_state(model_state)
                engine._metal_needs_sync = False

            pos = engine._metal_position
            if pos >= MAX_SEQ - 1:
                return engine._original_forward(
                    sequence=sequence, text_embeddings=text_embeddings,
                    model_state=model_state, lsd_decode_steps=lsd_decode_steps,
                    temp=temp, noise_clamp=noise_clamp, eos_threshold=eos_threshold,
                )

            # Prepare sequence input
            x_np = sequence.detach().cpu().float().numpy()

            # Generate noise matching PyTorch's distribution
            std = temp ** 0.5
            noise_t = torch.empty(1, self_flm.ldim, dtype=torch.float32)
            if noise_clamp is None:
                torch.nn.init.normal_(noise_t, mean=0.0, std=std)
            else:
                torch.nn.init.trunc_normal_(noise_t, mean=0.0, std=std,
                                            a=-noise_clamp, b=noise_clamp)
            noise_np = noise_t.numpy()

            # Run full pipeline on Metal
            latent_np, _eos_np, trans_np = engine.step_zerocopy(x_np, noise_np, pos)
            engine._metal_position = pos + 1

            # Sync single KV position back to model_state
            engine._sync_kv_to_model_state(model_state)

            # Use PyTorch's out_eos for accurate EOS detection
            trans_t = torch.tensor(trans_np, dtype=torch.float32)
            is_eos = (self_flm.out_eos(trans_t) > eos_threshold)

            latent_t = torch.tensor(latent_np, dtype=sequence.dtype, device=sequence.device)
            return latent_t, is_eos

        flm.forward = types.MethodType(_metal_forward, flm)

    def unpatch_model(self):
        """Restore the original forward method."""
        self.model.flow_lm.forward = self._original_forward

    def generate_audio(self, model_state, text, **kwargs):
        """Generate audio with Metal acceleration.

        Patches the model, runs generation, and unpatches in a finally block.
        """
        self.patch_model()
        try:
            return self.model.generate_audio(model_state, text, **kwargs)
        finally:
            self.unpatch_model()
