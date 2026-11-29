"""Check microbatch math with tiny local Hugging Face models, without optimizer updates."""

from collections import OrderedDict

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def make_model(architecture, padding):
    """Build a tiny real adapter, tokenizer and TCIN heads entirely in RAM."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from tcin_model.encoder import EncoderModel
    from tcin_model.network import TCINHeads

    torch.manual_seed(12)
    words = ["[PAD]", "[UNK]", "one", "two", "more", "short", "Query"]
    tokenizer = Tokenizer(
        WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    model = EncoderModel.__new__(EncoderModel)
    model.device = torch.device("cpu")
    model.spec = {"tool_tokens": 12, "context_tokens": 30, "cache_size": 8}
    model.tool_cache = OrderedDict()
    model.tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        padding_side=padding,
    )
    config = transformers.AutoConfig.for_model(
        architecture,
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        attention_dropout=0.0,
        pad_token_id=0,
    )
    base = transformers.AutoModel.from_config(config)
    model.backbone = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r=2, lora_alpha=4, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]
        ),
    )
    model.heads = TCINHeads(16, width=8)
    model.set_training(True)
    return model


def samples(n):
    """Include unequal lengths, an empty catalogue and the same tools in both orders."""
    a, b = (
        {"name": name, "description": name, "parameters": {"type": "object"}}
        for name in ("one", "two")
    )
    rows = []
    for i in range(n):
        tools = [[], [a], [a, b], [b, a]][i % 4]
        tool = "one" if tools else "NO_TOOL"
        rows.append(
            {
                "id": f"row-{i}",
                "context": ("one more two " * (i + 1)) if i % 2 else "short",
                "tools": tools,
                "strategy": "GATHER",
                "aspects": [0.3, 0.8, 0.55, 0.2],
                "positive_tools": ["one"] if tools else [],
                "intervention_effects": [
                    {"strategy": "GATHER", "tool": tool, "delta": 0.2}
                ],
                "preferences": [
                    {
                        "better": {"strategy": "GATHER", "tool": tool},
                        "worse": {"strategy": "CONTINUE", "tool": "NO_TOOL"},
                        "weight": 1.0,
                    }
                ],
            }
        )
    return rows


def parameters(model):
    """Return all trainable adapter and head weights in stable order."""
    return [
        p
        for p in [*model.backbone.parameters(), *model.heads.parameters()]
        if p.requires_grad
    ]


@pytest.mark.parametrize("arch", ["gemma3_text", "qwen3"])
@pytest.mark.parametrize("padding", ["left", "right"])
def test_batched_hf_outputs_and_gradients(arch, padding):
    """Compare all logits and gradients against the original per-state mean loss."""
    from tcin_model.network import objective
    from tcin_model.train import backward_group

    model = make_model(arch, padding)
    rows = samples(11)
    params = parameters(model)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    for group in (rows[:8], rows[8:]):
        serial = []
        with torch.no_grad():
            for r in group:
                serial.append(model.forward(r))
            batch = model.forward_batch(group)
        for (one, n1), (many, n2) in zip(serial, batch, strict=True):
            assert n1 == n2
            for a, b in zip(one, many, strict=True):
                torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-6)
        reference_total = 0.0
        for p in params:
            p.grad = None
        for r in group:
            outputs, names = model.forward(r)
            loss = objective(outputs, r, names)
            (loss / len(group)).backward()
            reference_total += loss.detach().item()
        expected = [p.grad.clone() for p in params]
        for size in (1, 2, 4, 8):
            for p in params:
                p.grad = None
            total = backward_group(model, group, size, scaler, 1.0)
            assert total == pytest.approx(reference_total, abs=1e-5)
            for truth, p in zip(expected, params, strict=True):
                torch.testing.assert_close(p.grad, truth, rtol=5e-4, atol=5e-6)


def test_one_context_call_and_schema_reuse(monkeypatch):
    """The mixed batch encodes each schema once and all contexts in one model call."""
    model = make_model("qwen3", "left")
    rows = samples(8)
    batches = []
    embed = model.embed

    def traced(texts, limit):
        batches.append((len(texts), limit))
        return embed(texts, limit)

    monkeypatch.setattr(model, "embed", traced)
    with torch.no_grad():
        assert model.forward_batch([]) == []
        model.forward_batch(rows)
        model.forward_batch(rows)
    assert batches == [(2, 12), (8, 30), (8, 30)]


def test_oom_discards_partial_gradient_group(monkeypatch):
    """Fail after the first successful sub-batch and verify complete group rollback."""
    from tcin_model.train import accumulate_group, backward_group

    model = make_model("qwen3", "right")
    rows = samples(5)
    params = parameters(model)
    optimizer = torch.optim.SGD(params, lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    expected_loss = backward_group(model, rows, 1, scaler, 1.0)
    truth = [p.grad.clone() for p in params]
    optimizer.zero_grad(set_to_none=True)
    forward = model.forward_batch
    batches = []

    def flaky(chunk):
        batches.append(len(chunk))
        if len(batches) == 2:
            # Simulate a failed kernel after an earlier microbatch wrote gradients.
            assert any(p.grad is not None for p in params)
            raise torch.OutOfMemoryError("simulated rollback check")
        return forward(chunk)

    monkeypatch.setattr(model, "forward_batch", flaky)
    loss, actual = accumulate_group(model, rows, 2, scaler, optimizer, 1.0)
    assert batches == [2, 2, 1, 1, 1, 1, 1] and actual == 1
    assert loss == pytest.approx(expected_loss)
    for p, g in zip(params, truth, strict=True):
        torch.testing.assert_close(p.grad, g)


@pytest.mark.parametrize("fits", [4, 2, 1])
def test_oom_ladder_persists_and_recovers_each_step(tmp_path, monkeypatch, fits):
    """Synthetic OOM after a backward leaves exactly the final group's true gradients."""
    import json
    from functools import partial

    from tcin_model.train import accumulate_group, backward_group, record_reduction

    model = make_model("qwen3", "left")
    rows = samples(8)
    params = parameters(model)
    optimizer = torch.optim.SGD(params, lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    expected = backward_group(model, rows, 1, scaler, 1.0)
    true_grads = [p.grad.clone() for p in params]
    optimizer.zero_grad(set_to_none=True)
    from tcin_model import train

    def simulated(model, group, size, scaler, weight):
        assert all(p.grad is None for p in params)
        loss = backward_group(model, group, size, scaler, weight)
        if size > fits:
            assert all(p.grad is not None for p in params)
            raise torch.OutOfMemoryError("injected after backward")
        return loss

    monkeypatch.setattr(train, "backward_group", simulated)
    path = tmp_path / "run.json"
    meta = {"active_microbatch": 8, "microbatch_reductions": []}
    report = partial(record_reduction, path, meta, 1, 17, 8)
    value, actual = accumulate_group(
        model, rows, 8, scaler, optimizer, 1.0, on_reduction=report
    )
    assert value == pytest.approx(expected) and actual == fits
    assert json.loads(path.read_text()) == meta and meta["active_microbatch"] == fits
    assert [(i["from"], i["to"]) for i in meta["microbatch_reductions"]] == [
        (v, v // 2) for v in (8, 4, 2) if v > fits
    ]
    for p, g in zip(params, true_grads, strict=True):
        torch.testing.assert_close(p.grad, g, rtol=5e-4, atol=5e-6)
