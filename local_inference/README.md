# Local TCIN inference on Apple Silicon

This directory supports isolated replay and a resident inference worker. Both run offline after preparation. Neither starts a listener or sends actor requests. Replay writes only private comparison files. The resident worker consumes the existing local SQLite queue and publishes separately signed Metal results. Earlier CUDA results remain immutable.

## Resident study worker

The operator activated Metal after physical request 2536. The migration binds the hashes of all 420 finished outcomes and the 30 parked states to a verified archive. The four retired Kaggle probe rows stay in the queue for audit. Both Kaggle launch commands reject a study with this activation. The one-time migration command belongs only to the original transition.

Run the worker from the repository root after restoring the private study files and verified local models.

```sh
OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 .venv/bin/python -m local_inference.worker --home runs/variant-a-v1/advisor
```

On startup it checks both inventories, runs four probes, and validates the 30 transferred decisions against the two independent local replays. Each model stays in memory. A file lock prevents a second writer. The worker signs each receipt and records its hash in the same database transaction as the result. Interrupting the worker lets it finish its current prediction. Restarting reuses verified completed states.

The ordinary dispatcher requires both `--gpu-waves` and `--local-metal`. The first flag preserves the original checkpoint and replay protocol. The second binds execution to this local transition. The worker can serve a fresh state while the current turn waits. After 15 seconds, an unresolved request uses the same durable parking procedure as earlier versions. No provider decision can be purchased until the worker passes its readiness check. An unavailable worker stops admissions.

The analysis follows the original producer of each consumed state, even on a cache hit. It reports CUDA, Metal, mixed episodes and episodes without an advisor call separately. The transition coincides with task order and time, so comparisons across devices are descriptive. The main analysis still uses all paired outcomes in complete blocks. See the [replay measurements](measurement.md).

## Local files

* `artifacts/kaggle/` holds the complete outputs downloaded from the [Harrier training run](https://www.kaggle.com/code/denismuradyan/tcin-harrier-0-6b/versions/1) and [Qwen training run](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-8b/versions/1). The private verification file lists the checksums.
* `artifacts/models/<tier>/` contains the pinned backbone, tokenizer, learned heads, PEFT adapter and calibration. The base models come from the original pinned [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b/tree/f9b9dc8d367d443f2479d27aa5d8d2850c0774ee) and [Qwen](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af) snapshots. APFS copies can share disk blocks until a write.
* `artifacts/packets/<version>/` holds the downloaded private notebook, input records in submitted order, manifest and any available signed CUDA result.
* `results/<run>/<tier>/` contains the runtime configuration, timings, memory samples, individual predictions, summaries and indices of disagreements. These folders are excluded from Git.

## Reproduce the comparison

Run from the repository root using the project environment on a Metal-capable Mac. Preparation requires the retained version-pinned notebooks and released snapshots. Use a fresh run name each time. Run the models one at a time.

```sh
.venv/bin/python -m local_inference.prepare 15 14 --weights
.venv/bin/python -m local_inference.replay --name repeat --tier harrier-0.6b --precision float16 15 14
OMP_NUM_THREADS=6 .venv/bin/python -m local_inference.replay --name repeat --tier qwen3-8b --precision float16 --nf4 15 14
.venv/bin/python -m local_inference.compare --name repeat --tier harrier-0.6b 15 14
.venv/bin/python -m local_inference.compare --name repeat --tier qwen3-8b 15 14
```

Once a pending reference is downloaded and verified by the original worker, repeat preparation for that version without `--weights` and run the comparison again. The saved predictions are sufficient. Missing references have an explicit pending status. For the original December 4 replay use the names `metal-fp16` for Harrier and `metal-nf4-fp16` for Qwen.

## Numerical scope

The loader preserves the released tokenizer, token limits, pooling, adapter routing, schema cache, calibrated heads and feedback template. The Qwen option reproduces the NF4 and nested scale quantization on CPU, then uses dense FP16 projections on Metal. This requires roughly 15.3 GB of sampled Metal driver memory. The heads use FP32. This implementation follows the [bitsandbytes 0.49.2 kernels](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/csrc/kernels.cu) and [scale codebook](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/bitsandbytes/functional.py). Rounding and matrix operations can change decisions. The default dense BF16 run without `--nf4` is a diagnostic comparison.

Each state is scored separately. Timing includes synchronization around prediction, with model loading and the two probes per tier recorded separately. Driver memory is sampled after predictions. It can share physical memory with the process. Do not add the two figures. A match on intervention, strategy and tool can still change the actor prompt if a printed score changes. Report the execution environment alongside any future ordinary result.

## Three-tier continuation

The [4B preparation and verification notes](../docs/variant-a-4b.md) describe the separate local loader for Harrier 0.6B, Qwen3 4B and Qwen3 8B. The commands above reproduce the original two-tier collection.
