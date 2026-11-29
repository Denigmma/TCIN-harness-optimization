"""Focused regressions for dynamic catalogues, losses and family isolation."""

import json

import pytest

from tcin_model.data import describe_tools, load_records, validate_record


def record(split="train"):
    """Construct one valid labelled state."""
    return {
        "id": f"s-{split}",
        "family": f"f-{split}",
        "split": split,
        "context": "An order is missing its carrier.",
        "aspects": [1, 0.4, 0.1, 1],
        "strategy": "GATHER",
        "tools": [{"name": "order", "parameters": {}}],
        "positive_tools": ["order"],
        "preferences": [],
    }


def test_leakage_and_empty_catalogue(tmp_path):
    """Allow no-tool states and reject family overlap."""
    row = record()
    row.update(tools=[], positive_tools=[])
    assert describe_tools(row) == (["NO_TOOL"], [])
    validate_record(row)
    target = tmp_path / "sample" / "annotated" / "records.jsonl"
    target.parent.mkdir(parents=True)
    rows = [row, record("validation"), record("test")]
    target.write_text("\n".join(map(json.dumps, rows)))
    assert len(load_records(tmp_path)[0]["train"]) == 1
    rows[-1]["family"] = row["family"]
    target.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="family"):
        load_records(tmp_path)


def test_conditional_equivariance():
    """Reordering schemas must only reorder their logits."""
    torch = pytest.importorskip("torch")
    from tcin_model.network import TCINHeads, objective

    torch.manual_seed(1)
    model = TCINHeads(7, width=8).eval()
    state, tools = torch.randn(1, 7), torch.randn(2, 7)
    first = model(state, tools)
    permuted = model(state, tools.flip(0))
    for a, b in zip(first[:2], permuted[:2]):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(first[2], permuted[2][:, [1, 0, 2]])
    assert first[2].shape == (4, 3)
    row = record()
    row["preferences"] = [
        {
            "better": {"strategy": "GATHER", "tool": "order"},
            "worse": {"strategy": "CONTINUE", "tool": "NO_TOOL"},
            "weight": 0.4,
        }
    ]
    names = ["order", "cancel", "NO_TOOL"]
    assert (
        objective(first, row, names).item() > objective(first, row, names, 0.0).item()
    )
    assert model(state, torch.empty(0, 7))[2].shape == (4, 1)


def test_measured_effects_and_abstention():
    """Count support and score silence relative to the no-feedback continuation."""
    torch = pytest.importorskip("torch")
    from tcin_model.evaluate import summarize
    from tcin_model.network import objective

    row = record()
    row["intervention_effects"] = [
        {"strategy": "GATHER", "tool": "order", "delta": -0.5}
    ]
    validate_record(row)
    names = ["order", "NO_TOOL"]
    policy = torch.tensor([0.0, 3.0, 0.0, 0.0])
    choice = torch.tensor([[2.0, 0.0]] * 4)
    effects = torch.full((4, 2), -0.2)
    outputs = (torch.zeros(4), policy, choice, effects)
    metrics = summarize([(row, names, outputs, 0.003)])
    assert metrics["supported_policy_states"] == 1
    assert metrics["supported_policy_advice"] == 0
    assert metrics["supported_policy_gain"] == 0
    assert metrics["effect_mae"] == pytest.approx(0.3)
    assert objective(outputs, row, names) - objective(
        outputs, row, names, cf_weight=0
    ) == pytest.approx(0.09)
    row["intervention_effects"].append(row["intervention_effects"][0])
    with pytest.raises(ValueError, match="duplicate"):
        validate_record(row)


@pytest.mark.parametrize("architecture", ["gemma3_text", "qwen3"])
def test_offline_adapter_roundtrip(tmp_path, monkeypatch, architecture):
    """Reload a tiny untrained fixture for each production architecture without a download."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from tcin_model import load_advisor
    from tcin_model.encoder import EncoderModel
    from tcin_model.predict import Predictor
    from tcin_model.train import save_checkpoint

    torch.manual_seed(1)
    base = tmp_path / architecture
    settings = {
        "vocab_size": 12,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "bos_token_id": 2,
    }
    config = transformers.AutoConfig.for_model(architecture, **settings)
    transformers.AutoModel.from_config(config).save_pretrained(base)
    vocab = ["[PAD]", "[EOS]", "[BOS]", "[UNK]", "order", "missing", "carrier", "Query"]
    tokenizer = Tokenizer(
        WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
    ).save_pretrained(base)
    monkeypatch.setenv("TCIN_BASE_MODEL_DIR", str(base))
    spec = {
        "model_id": "local-fixture",
        "revision": "local",
        "quantized": False,
        "width": 8,
        "context_tokens": 20,
        "tool_tokens": 8,
        "cache_size": 2,
        "effect_supervised": True,
        "variant": "full",
    }
    model = EncoderModel(spec, device="cpu")
    temperatures = {"strategy": 1.5, "tools": 2.0}
    with torch.no_grad():
        model.heads.effect[-2].weight.zero_()
        model.heads.effect[-2].bias.fill_(-1)
    before = Predictor(model, temperatures).predict(record())
    assert not before["intervene"] and before["feedback"] == ""
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(model, checkpoint, temperatures)
    predict = load_advisor(checkpoint, device="cpu")
    assert predict(record()) == before
    result = predict({"context": "carrier", "tools": []})
    assert all(list(scores) == ["NO_TOOL"] for scores in result["tools"].values())
