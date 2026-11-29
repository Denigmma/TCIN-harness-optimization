"""Train a TCIN adapter on Kaggle GPU and preserve metrics and best checkpoint."""

import argparse
import gc
import json
import math
import os
import platform
import random
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .data import load_records
from .encoder import EncoderModel
from .evaluate import collect, fit_temperatures, summarize
from .network import VARIANTS, objective
from .predict import format_scores
from .report import observation, write_reports


def write_json(path, value):
    """Atomically replace a small JSON artifact."""
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    staging.replace(path)


def save_checkpoint(model, directory, temperatures):
    """Save adapter and heads; write the manifest after both exist."""
    directory.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(directory / "adapter", safe_serialization=True)
    state = {
        k: v.detach().cpu().contiguous() for k, v in model.heads.state_dict().items()
    }
    save_file(state, str(directory / "heads.safetensors"))
    write_json(
        directory / "model.json",
        {
            "format": 1,
            "encoder": model.spec,
            "temperatures": temperatures,
        },
    )


def backward_group(model, rows, microbatch, scaler, cf_weight):
    """Accumulate each example's loss divided by this optimizer group's actual size."""
    running = 0.0
    for start in range(0, len(rows), microbatch):
        chunk = rows[start : start + microbatch]
        outputs = model.forward_batch(chunk)
        losses = torch.stack(
            [
                objective(logits, row, names, cf_weight)
                for row, (logits, names) in zip(chunk, outputs, strict=True)
            ]
        )
        if not torch.isfinite(losses).all():
            raise FloatingPointError(
                f"Non-finite objective in group starting at {chunk[0]['id']}"
            )
        loss_sum = losses.sum()
        scaler.scale(loss_sum / len(rows)).backward()
        running += loss_sum.item()
    return running


def accumulate_group(
    model, rows, microbatch, scaler, optimizer, cf_weight, on_reduction=None
):
    """Replay an OOM group from its starting RNG and gradients at successively smaller sizes."""
    if not rows or microbatch not in (1, 2, 4, 8):
        raise ValueError("Expected a nonempty group and a supported microbatch size")
    cpu_rng = torch.get_rng_state() if microbatch > 1 else None
    cuda_rng = (
        torch.cuda.get_rng_state(model.device)
        if microbatch > 1 and model.device.type == "cuda"
        else None
    )
    while True:
        try:
            return backward_group(
                model, rows, microbatch, scaler, cf_weight
            ), microbatch
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            if microbatch == 1:
                raise
        # Dispose of the failed activation stack before allocating the smaller attempt.
        gc.collect()
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.empty_cache()
            torch.cuda.set_rng_state(cuda_rng, model.device)
        smaller = microbatch // 2
        if on_reduction is not None:
            on_reduction(microbatch, smaller)
        print(
            f"OOM in microbatch {microbatch}; replaying this entire group at {smaller}.",
            flush=True,
        )
        microbatch = smaller


def record_reduction(path, metadata, epoch, first_example, group_size, before, after):
    """Publish the reduction immediately, including retries within a single group."""
    metadata["active_microbatch"] = after
    metadata["microbatch_reductions"].append(
        {
            "epoch": epoch,
            "first_example": first_example,
            "group_size": group_size,
            "from": before,
            "to": after,
        }
    )
    write_json(path, metadata)


def parse_args():
    """Read notebook or command-line experiment configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit", type=int, default=0, help="Optional random pilot cap per split."
    )
    parser.add_argument("--head-lr", type=float, default=0.001)
    parser.add_argument("--adapter-lr", type=float, default=0.00005)
    parser.add_argument("--context-tokens", type=int, default=384)
    parser.add_argument("--tool-tokens", type=int, default=128)
    return parser.parse_args()


def main():
    """Run minibatch accumulation, select on validation and evaluate once on test."""
    args = parse_args()
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Training requires a Kaggle GPU session")
    if (
        min(args.epochs, args.accumulate, args.context_tokens, args.tool_tokens) < 1
        or args.limit < 0
        or args.microbatch > args.accumulate
    ):
        raise ValueError("Invalid training budget")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    groups, hashes = load_records(args.data)
    if args.limit:
        for split, rows in groups.items():
            groups[split] = rng.sample(rows, min(args.limit, len(rows)))
    spec = json.loads(args.config.read_text())[args.encoder]
    spec.update(
        context_tokens=args.context_tokens,
        tool_tokens=args.tool_tokens,
        width=128,
        cache_size=8192,
        variant=args.variant,
        effect_supervised=(
            args.variant != "without_cf"
            and any(row.get("intervention_effects") for row in groups["train"])
        ),
    )
    model = EncoderModel(spec, device="cuda:0", training=True)
    adapters = [p for p in model.backbone.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in [*adapters, *model.heads.parameters()])
    optimizer = torch.optim.AdamW(
        [
            {"params": adapters, "lr": args.adapter_lr},
            {"params": model.heads.parameters(), "lr": args.head_lr},
        ]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=not torch.cuda.is_bf16_supported())
    cf_weight = 0.0 if args.variant == "without_cf" else 1.0
    metadata = {
        "encoder": spec,
        "variant": args.variant,
        "active_microbatch": args.microbatch,
        "microbatch_reductions": [],
        "seed": args.seed,
        "files_sha256": hashes,
        "split_counts": {k: len(v) for k, v in groups.items()},
        "family_counts": {k: len({r["family"] for r in v}) for k, v in groups.items()},
        "pairs": {
            k: sum(len(r.get("preferences", [])) for r in v) for k, v in groups.items()
        },
        "effect_labels": {
            k: sum(len(row.get("intervention_effects", [])) for row in v)
            for k, v in groups.items()
        },
        "gpu": torch.cuda.get_device_name(0),
        "trainable_parameters": trainable,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "versions": {
            n: version(n) for n in ["transformers", "accelerate", "peft", "safetensors"]
        },
        "budget": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "pid": os.getpid(),
    }
    write_json(args.output / "run.json", metadata)
    print(json.dumps(metadata), flush=True)
    best, history = math.inf, []
    best_path = args.output / "checkpoint"
    microbatch = args.microbatch
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.set_training(True)
        rows = groups["train"]
        rng.shuffle(rows)
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for group_start in range(0, len(rows), args.accumulate):
            group = rows[group_start : group_start + args.accumulate]
            subtotal, microbatch = accumulate_group(
                model,
                group,
                microbatch,
                scaler,
                optimizer,
                cf_weight,
                on_reduction=partial(
                    record_reduction,
                    args.output / "run.json",
                    metadata,
                    epoch,
                    group_start + 1,
                    len(group),
                ),
            )
            running += subtotal
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([*adapters, *model.heads.parameters()], 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            completed = group_start + len(group)
            if group_start // 100 != completed // 100 or completed == len(rows):
                print(
                    f"epoch={epoch} example={completed}/{len(rows)} microbatch={microbatch} loss={running / completed:.4f}",
                    flush=True,
                )
        val = collect(model, groups["validation"])
        metrics = summarize(val, cf_weight=cf_weight)
        item = {
            "epoch": epoch,
            "microbatch_used": microbatch,
            "train_loss": running / len(rows),
            "validation": metrics,
            "seconds": time.perf_counter() - start,
            "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        history.append(item)
        print(json.dumps(item), flush=True)
        write_json(args.output / "history.json", history)
        if metrics["loss"] < best:
            best = metrics["loss"]
            save_checkpoint(model, best_path, fit_temperatures(val))
            write_json(
                args.output / "selection.json",
                {"epoch": epoch, "validation_loss": best},
            )
    del optimizer, adapters, model
    gc.collect()
    torch.cuda.empty_cache()
    best_meta = json.loads((best_path / "model.json").read_text())
    model = EncoderModel(spec, device="cuda:0", checkpoint=best_path)
    model.heads.load_state_dict(load_file(str(best_path / "heads.safetensors")))
    samples = collect(model, groups["test"])
    test = summarize(samples, best_meta["temperatures"], cf_weight)
    observations = [
        observation(
            row,
            format_scores(
                logits, names, best_meta["temperatures"], spec["effect_supervised"]
            ),
        )
        for row, names, logits, _ in samples
    ]
    write_reports(
        args.output / "details" / "test",
        observations,
        {
            "checkpoint": best_meta,
            "split": "test",
            "data_sha256": hashes,
            "pilot_cap": args.limit,
        },
    )
    write_json(args.output / "test.json", test)
    print(json.dumps({"test": test}), flush=True)


if __name__ == "__main__":
    main()
