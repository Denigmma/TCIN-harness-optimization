# Local TCIN inference on Apple Silicon

This directory runs the two released advisors on a saved Workbench packet. It can run offline after preparation. It starts no listener, sends no actor requests and cannot insert results into the CUDA queue. The original model files and study records stay intact.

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
