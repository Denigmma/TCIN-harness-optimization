"""Reconstruct dense Qwen3 weights on CPU with the bitsandbytes 0.49.2 CUDA rules.

The public implementation defines the NF4 levels and strict decision boundaries,
the 8-bit dynamic codebook, and the matrix-wide offset for nested statistics:

* https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/csrc/kernels.cu
* https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/bitsandbytes/functional.py
* https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/integrations/bitsandbytes.py

This CPU implementation follows the CUDA decisions directly. The generic
bitsandbytes CPU backend can use different tie conventions. Packing adjacent
codes into bytes is unnecessary when the only output is the reconstructed
weight. Call once on a fresh CPU model before attaching PEFT.
If interrupted, discard the partly transformed model and reload its source.
"""

from collections import Counter
from time import perf_counter

import torch
from torch import nn

BLOCK = 64
NESTED = 256
# Apart from the private destination matrix and its FP32 absmax vector,
# temporary buffers are bounded by chunks aligned to complete nested groups.
CHUNK = 1 << 20
LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _dynamic_map():
    """Build the signed dynamic 8-bit scale codebook in the original FP32 order."""
    levels = [torch.tensor([0.0, 1.0], dtype=torch.float32, device="cpu")]
    for exponent in range(7):
        edges = torch.linspace(
            0.1, 1.0, 2**exponent + 1, dtype=torch.float32, device="cpu"
        )
        positive = (edges[1:] + edges[:-1]).mul_(0.5).mul_(10.0 ** (exponent - 6))
        levels.extend((positive, -positive))
    return torch.cat(levels).sort().values


def _blocks(vector, width):
    """Pad only the final partial block, after flattening in matrix storage order."""
    tail = (-vector.numel()) % width
    if tail:
        vector = nn.functional.pad(vector, (0, tail))
    return vector.view(-1, width)


def _scale_codes(values, midpoints):
    """At an exact dynamic midpoint the CUDA search finishes at the even pivot."""
    lower = torch.bucketize(values, midpoints)
    # Midpoint j separates indices j and j+1. Only odd j must move upward.
    tie = values == midpoints[lower.clamp_max(254)]
    return lower + ((lower & 1) * tie)


def _restore_scales(original, offset, code, midpoints):
    """Quantize centered block maxima and restore them with 256-scale groups."""
    centered = _blocks(original - offset, NESTED)
    radius = centered.abs().amax(dim=1, keepdim=True)
    # A constant group contributes exactly zero before adding the offset.
    normal = centered * torch.where(radius == 0, 0.0, radius.reciprocal())
    indices = _scale_codes(normal, midpoints)
    return (code[indices] * radius + offset).flatten()[: original.numel()]


def _restore_matrix(weight, levels, cuts, code, midpoints):
    """Transform one contiguous matrix with a single matrix-wide reduction."""
    raw = weight.view(-1)
    scales = torch.empty(
        (raw.numel() + BLOCK - 1) // BLOCK, dtype=torch.float32, device="cpu"
    )
    for start in range(0, raw.numel(), CHUNK):
        rows = _blocks(raw[start : start + CHUNK], BLOCK)
        i = start // BLOCK
        scales[i : i + len(rows)] = rows.abs().amax(1)
    if not torch.isfinite(scales).all():
        raise ValueError("NF4 requires finite input weights")
    offset = scales.mean()
    zero = int((scales == 0).sum())
    for start in range(0, raw.numel(), CHUNK):
        target = raw[start : start + CHUNK]
        rows = _blocks(target, BLOCK)
        i = start // BLOCK
        original = scales[i : i + len(rows)]
        restored = _restore_scales(original, offset, code, midpoints)
        # Out-of-place multiplication also protects a float32 source view.
        normal = rows.float() * original.reciprocal().unsqueeze(1)
        if zero:
            # CUDA uses 1 / absmax. In a zero block 0 * inf gives NaN,
            # and every strict comparison in the NF4 decision tree is false.
            normal.masked_fill_((original == 0).unsqueeze(1), -1.0)
        # Left insertion matches all 15 strict CUDA NF4 thresholds. The rounded
        # adjacent midpoints match those literals exactly at float32 precision.
        indices = torch.bucketize(normal, cuts, out_int32=True)
        dense = levels.index_select(0, indices.view(-1)).view_as(normal)
        dense.mul_(restored.unsqueeze(1))
        target.copy_(dense.flatten()[: target.numel()])
        del normal, indices, dense
    return scales.numel(), zero


def _weights(model):
    """Check the bare Qwen3 AutoModel layout before mutating any projection."""
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "qwen3" or getattr(
        model, "peft_config", None
    ):
        raise ValueError("Expected a bare Qwen3 AutoModel before PEFT")
    expected = {
        f"layers.{i}.{suffix}"
        for i in range(config.num_hidden_layers)
        for suffix in PROJECTIONS
    }
    weights = {
        name: layer.weight
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Linear)
    }
    if not expected or set(weights) != expected:
        raise ValueError(
            "Unexpected Qwen3 projection inventory or attached output head"
        )
    seen = set()
    for weight in weights.values():
        if (
            weight.device.type != "cpu"
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not weight.is_contiguous()
            or weight.ndim != 2
            or not weight.numel()
        ):
            raise ValueError("Load contiguous floating-point projections on CPU first")
        identity = weight.untyped_storage().data_ptr()
        if identity in seen:
            raise ValueError("Shared projection storage is unsupported")
        seen.add(identity)
    return weights


@torch.no_grad()
def restore_nf4(model):
    """Apply one in-place NF4 double-quantization round trip and return JSON metadata.

    Pass the bare HF Qwen3Model in the same input dtype used before CUDA
    quantization. Embeddings, normalization, biases and parameter objects are
    preserved. The result still occupies dense memory. CPU reductions, CUDA
    reciprocal rounding, and subsequent attention/GEMM kernels can differ.
    """
    if getattr(model, "_tcin_nf4_started", False):
        raise ValueError("Reload the original model before another NF4 pass")
    if CHUNK <= 0 or CHUNK % (BLOCK * NESTED):
        raise ValueError("Weight chunks must preserve nested block boundaries")
    start = perf_counter()
    weights = _weights(model)
    levels = torch.tensor(LEVELS, dtype=torch.float32, device="cpu")
    cuts = (levels[:-1] + levels[1:]) * 0.5
    code = _dynamic_map()
    midpoints = (code[:-1] + code[1:]) * 0.5
    blocks = zero = 0
    model._tcin_nf4_started = True
    for weight in weights.values():
        # Replace only this parameter's storage before writing. A read-only
        # safetensors mapping and any other views on the source remain intact.
        # Each resulting projection can be freed separately during model.to().
        weight.data = weight.detach().clone(memory_format=torch.contiguous_format)
        count, empty = _restore_matrix(weight, levels, cuts, code, midpoints)
        blocks += count
        zero += empty
    return {
        "algorithm": "bitsandbytes-0.49.2-cuda-nf4-double-quant-dense-cpu-emulation",
        "linear_layers": len(weights),
        "parameters": sum(w.numel() for w in weights.values()),
        "dtype_counts": dict(Counter(str(w.dtype) for w in weights.values())),
        "block_size": BLOCK,
        "nested_block_size": NESTED,
        "blocks": blocks,
        "zero_blocks": zero,
        "chunk_elements": CHUNK,
        "elapsed_seconds": perf_counter() - start,
        "limitations": [
            "Dense weights retain their original dtype and memory footprint.",
            "FP32 reduction and reciprocal rounding can differ from CUDA near quantization boundaries.",
            "This reconstructs weights only. Device-specific attention, LoRA and matrix arithmetic still affect scores.",
        ],
    }
