"""Pinned Hugging Face backbones, context adapters and frozen schema embeddings."""

import os
from collections import OrderedDict
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

from .data import describe_tools
from .network import TCINHeads

QUERY = "Instruct: Evaluate the observed agent step and retrieve useful tools.\nQuery: "


class EncoderModel:
    """Share one backbone across text roles and adapt only the history path."""

    def __init__(self, spec, *, device, training=False, checkpoint=None):
        self.spec = spec
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        quantized = spec["quantized"] and cuda
        dtype = torch.float32
        if cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        revision = spec["revision"]
        root = Path(
            os.getenv(
                "TCIN_BASE_MODEL_ROOT",
                Path(__file__).resolve().parents[2] / "outputs/backbones",
            )
        )
        snapshot = root / spec["model_id"] / revision
        cached = (
            snapshot
            if (snapshot / "tcin-snapshot.json").is_file()
            else spec["model_id"]
        )
        source = os.environ.get("TCIN_BASE_MODEL_DIR") or cached
        kwargs = {
            "revision": revision,
            "trust_remote_code": False,
            "torch_dtype": dtype,
        }
        if quantized:
            kwargs["device_map"] = {"": self.device}
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            source, revision=revision, trust_remote_code=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModel.from_pretrained(source, **kwargs)
        base.config.use_cache = False
        if not quantized:
            base.to(self.device)
        if quantized and training:
            base = prepare_model_for_kbit_training(
                base, gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        width = base.config.hidden_size
        if checkpoint:
            self.backbone = PeftModel.from_pretrained(
                base, str(Path(checkpoint) / "adapter"), is_trainable=training
            )
        else:
            config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
            )
            self.backbone = get_peft_model(base, config)
        self.heads = TCINHeads(width, spec["width"], spec["variant"]).to(self.device)
        self.tool_cache = OrderedDict()
        self.set_training(training)

    def set_training(self, training):
        """Toggle module modes without discarding the frozen schema cache."""
        self.heads.train(training)
        self.backbone.train(training)

    def embed(self, texts, limit):
        """Pool the final real token and preserve both ends of long histories."""
        rows = self.tokenizer(texts, add_special_tokens=True, verbose=False)[
            "input_ids"
        ]
        clipped = []
        for row in rows:
            if len(row) > limit:
                prefix = limit // 3
                row = row[:prefix] + row[-(limit - prefix) :]
            clipped.append({"input_ids": row})
        encoded = self.tokenizer.pad(clipped, padding=True, return_tensors="pt").to(
            self.device
        )
        mask = encoded.attention_mask
        token_positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
        hidden = self.backbone(
            **encoded, position_ids=token_positions, use_cache=False
        ).last_hidden_state
        positions = torch.arange(mask.shape[1], device=self.device).expand_as(mask)
        last = positions.masked_fill(mask == 0, -1).max(dim=1).values
        pooled = hidden[torch.arange(len(rows), device=self.device), last].float()
        return normalize(pooled, dim=-1)

    def tool_vectors(self, texts):
        """Cache detached CPU embeddings of canonical schemas across agent steps."""
        if not texts:
            width = self.heads.tool.in_features
            return torch.empty(0, width, device=self.device)
        missing = list(dict.fromkeys(x for x in texts if x not in self.tool_cache))
        if missing:
            training = self.backbone.training
            try:
                self.backbone.eval()
                with self.backbone.disable_adapter(), torch.no_grad():
                    for start in range(0, len(missing), 4):
                        batch = missing[start : start + 4]
                        vectors = self.embed(batch, self.spec["tool_tokens"]).cpu()
                        self.tool_cache.update(zip(batch, vectors.unbind()))
            finally:
                self.backbone.train(training)
        result = torch.stack([self.tool_cache[x] for x in texts]).to(self.device)
        for key in texts:
            self.tool_cache.move_to_end(key)
        while len(self.tool_cache) > self.spec["cache_size"]:
            self.tool_cache.popitem(last=False)
        return result

    def forward(self, record):
        """Encode the observed state and scores for all current strategies and tools."""
        names, texts = describe_tools(record)
        tools = self.tool_vectors(texts)
        context = self.embed([QUERY + record["context"]], self.spec["context_tokens"])
        return self.heads(context, tools), names

    def forward_batch(self, records):
        """Encode contexts together and score each state's original dynamic catalogue."""
        if not records:
            return []
        if len(records) == 1:
            return [self.forward(records[0])]
        catalogues = [describe_tools(row) for row in records]
        unique = list(dict.fromkeys(text for _, texts in catalogues for text in texts))
        vectors = self.tool_vectors(unique)
        positions = {text: i for i, text in enumerate(unique)}
        contexts = self.embed(
            [QUERY + row["context"] for row in records], self.spec["context_tokens"]
        )
        result = []
        for context, (names, texts) in zip(contexts, catalogues, strict=True):
            tools = vectors[[positions[t] for t in texts]] if texts else vectors[:0]
            result.append((self.heads(context, tools), names))
        return result
