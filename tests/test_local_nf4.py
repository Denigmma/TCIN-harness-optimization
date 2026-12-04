"""Small offline checks for the dense reconstruction of bitsandbytes NF4 weights.

The independent scalar oracle uses the published CUDA cut literals and the
even-index tie behavior of the final dynamic-code pivot. On a host that already
has bitsandbytes 0.49.2 and CUDA, set TCIN_TEST_BNB_CUDA=1 for a direct check.
"""

import bisect
import itertools
import json
import os
import struct

import pytest

torch = pytest.importorskip("torch")
from local_inference import nf4

# Fixed boundaries in the upstream dQuantizeNF4 decision tree.
CUTS = (
    -0.8480964004993439,
    -0.6106329262256622,
    -0.4599952697753906,
    -0.33967943489551544,
    -0.23460740596055984,
    -0.13791173323988914,
    -0.045525018125772476,
    0.03979014977812767,
    0.1202552504837513,
    0.2035212516784668,
    0.2920137718319893,
    0.3893125355243683,
    0.5016634166240692,
    0.6427869200706482,
    0.8614784181118011,
)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def transform(weight):
    """Exercise the per-projection kernel alone with small buffers."""
    levels = torch.tensor(nf4.LEVELS, dtype=torch.float32)
    code = nf4._dynamic_map()
    dest = weight.clone()
    nf4._restore_matrix(
        dest, levels, (levels[:-1] + levels[1:]) / 2, code, (code[:-1] + code[1:]) / 2
    )
    return dest


def reference(weight):
    """Round every scalar step to FP32 and scan the dynamic codebook independently."""
    code = [0.0, 1.0]
    for e in range(-6, 1):
        edges = torch.linspace(0.1, 1, 2 ** (6 + e) + 1, dtype=torch.float32).tolist()
        for a, b in itertools.pairwise(edges):
            level = f32(f32((a + b) / 2) * f32(10.0**e))
            code.extend([level, -level])
    code.sort()
    flat = weight.float().flatten().tolist()
    blocks = [flat[i : i + 64] for i in range(0, len(flat), 64)]
    scales = [max(map(abs, b)) for b in blocks]
    mean = torch.tensor(scales, dtype=torch.float32).mean().item()
    centered = [f32(x - mean) for x in scales]
    cuts = list(map(f32, CUTS))
    restored = []
    for i, (block, scale) in enumerate(zip(blocks, scales, strict=True)):
        start = (i // 256) * 256
        span = max(map(abs, centered[start : start + 256]))
        normal = f32(centered[i] * f32(1 / span)) if span else 0.0
        upper = min(255, max(1, bisect.bisect_left(code, normal)))
        cut = f32((code[upper - 1] + code[upper]) / 2)
        ix = upper if normal > cut or (normal == cut and upper % 2 == 0) else upper - 1
        restored_scale = f32(f32(code[ix] * span) + mean)
        for x in block:
            y = f32(x * f32(1 / scale)) if scale else -1.0
            restored.append(
                f32(nf4.LEVELS[bisect.bisect_left(cuts, y)] * restored_scale)
            )
    return torch.tensor(restored, dtype=weight.dtype).reshape_as(weight)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_chunked_weights_match_independent_scalar_oracle(monkeypatch, dtype):
    # 257 rows of width 67 force non-row-aligned blocks, a second nested
    # group, a partial block, and an offset shared by more than one chunk.
    weight = torch.randn(257, 67, generator=torch.Generator().manual_seed(81)).to(dtype)
    weight[-8:] *= 8
    weight.flatten()[:64].zero_()
    expected = reference(weight)
    assert torch.equal(transform(weight), expected)
    monkeypatch.setattr(nf4, "CHUNK", 64 * 256)
    assert torch.equal(transform(weight), expected)


def test_nf4_strict_cuts_and_zero_group():
    cuts = torch.tensor(CUTS, dtype=torch.float32)
    above = torch.nextafter(cuts, torch.ones_like(cuts))
    below = torch.nextafter(cuts, -torch.ones_like(cuts))
    data = torch.cat((cuts, above, below, torch.ones(19)))
    table = torch.tensor(nf4.LEVELS)
    assert torch.equal(
        transform(data)[:45], torch.cat((table[:-1], table[1:], table[:-1]))
    )
    assert torch.equal(transform(table), table)
    assert not transform(torch.zeros(259)).count_nonzero()


def test_all_dynamic_ties_and_asymmetric_endpoints():
    code = nf4._dynamic_map()
    assert len(code) == 256 and code[127] == 0 and code[-1] == 1
    assert code[0].item() == pytest.approx(-0.992968738)
    mid = (code[1:] + code[:-1]) / 2
    index = torch.arange(255)
    assert torch.equal(nf4._scale_codes(mid, mid), index + index % 2)
    assert torch.equal(
        nf4._scale_codes(torch.nextafter(mid, torch.full_like(mid, -2)), mid), index
    )
    assert torch.equal(
        nf4._scale_codes(torch.nextafter(mid, torch.full_like(mid, 2)), mid), index + 1
    )


def tiny_model():
    """Construct the real Transformers bare encoder entirely from a tiny config."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen3Config(
        vocab_size=24,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        attention_bias=True,
        max_position_embeddings=64,
    )
    return transformers.AutoModel.from_config(cfg).eval().half()


def test_real_qwen_layout_preserves_every_nonprojection_and_parameter_identity():
    model = tiny_model()
    model.layers[1].mlp.down_proj.bfloat16()
    original = {
        k: (id(v), v.detach().clone(), v.requires_grad)
        for k, v in model.named_parameters()
    }
    views = {k: v.detach() for k, v in model.named_parameters()}
    stats = nf4.restore_nf4(model)
    json.dumps(stats, allow_nan=False)
    assert stats["linear_layers"] == 14
    assert stats["dtype_counts"] == {"torch.float16": 13, "torch.bfloat16": 1}
    count = 0
    for name, value in model.named_parameters():
        identity, before, trainable = original[name]
        assert (
            id(value) == identity
            and value.dtype == before.dtype
            and value.requires_grad == trainable
        )
        assert torch.equal(views[name], before)
        if name.endswith("_proj.weight"):
            assert views[name].data_ptr() != value.data_ptr()
            assert torch.equal(value, reference(before))
            count += value.numel()
        else:
            assert torch.equal(value, before)
    assert stats["parameters"] == count
    with pytest.raises(ValueError, match="Reload"):
        nf4.restore_nf4(model)


def test_invalid_or_shared_projection_fails_before_mutation():
    model = tiny_model()
    weight = model.layers[0].self_attn.q_proj.weight
    before = weight.clone()
    model.layers[1].self_attn.q_proj.weight = weight
    with pytest.raises(ValueError, match="Shared"):
        nf4.restore_nf4(model)
    assert torch.equal(weight, before)
    model.lm_head = torch.nn.Linear(16, 24)
    with pytest.raises(ValueError, match="inventory"):
        nf4.restore_nf4(model)
    assert torch.equal(weight, before)
    with pytest.raises(ValueError, match="finite"):
        transform(torch.tensor([float("nan")]))


if os.environ.get("TCIN_TEST_BNB_CUDA") == "1":

    def test_optional_official_cuda_round_trip():
        """Use exactly representable maxima and mean to isolate the CUDA codebook."""
        import bitsandbytes as bnb

        assert bnb.__version__ == "0.49.2" and torch.cuda.is_available()
        # Exact dyadic maxima vary by block and all four nested groups are full.
        scales = (1 + torch.arange(1024) % 61).float()[:, None] / 64
        values = torch.linspace(-1, 1, 64)[None, :] * scales
        for dtype in [torch.float16, torch.float32]:
            weight = values.to(dtype)
            packed, state = bnb.functional.quantize_4bit(
                weight.cuda(), blocksize=64, quant_type="nf4", compress_statistics=True
            )
            expected = bnb.functional.dequantize_4bit(packed, state).cpu()
            torch.testing.assert_close(
                transform(weight), expected, atol=2e-7, rtol=1e-6
            )
