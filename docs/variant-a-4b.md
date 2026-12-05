# Adding the Qwen3 4B advisor

The extension uses the existing full TCIN release trained on a Tesla T4. We downloaded the [Kaggle training output, version 1](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-4b/versions/1) again on 5 December 2026. SHA-256 matched the retained export for all 18 files, including the adapter, task heads, calibration, notebook, log and evaluation records. Kaggle supplied the trained components. The two base weight shards and tokenizer came from the locally retained [Qwen3-Embedding-4B snapshot](https://huggingface.co/Qwen/Qwen3-Embedding-4B/tree/5cf2132abc99cad020ac570b19d031efec650f2b). The runtime verifies 13 backbone files and five checkpoint files.

The 4B model is an advisor. It adds no OpenRouter actor and needs no separate API key. Each advisor gets the same public Workbench schema and visible trajectory format. The restored 4B release uses 384 context tokens, 128 tokens per tool, width 128, an effect head and temperatures of 2.0 for strategy and 0.5 for tools. On 492 held-out training-domain records the released checkpoint reported 86.79% joint accuracy and 0.934 tool MRR. These numbers do not measure downstream Workbench success.

## Local precision and isolation

The two Qwen releases were trained with NF4 and nested scale quantization. The loader reconstructs that original weight representation once on the CPU, stores the resulting matrices densely in FP16 on Metal and attaches the trained adapter. It applies no further compression. Harrier uses the original FP16 path. All TCIN heads run in FP32. GPU arithmetic can vary between CUDA and Metal. The extension reuses the original pooling, tool cache, decision rule and literal feedback rendering.

The original signed queue and its source pins remain unchanged. The extension verifies the frozen inference code, package versions, approved model inventories and each physical file. The two original tiers retain their state IDs. A 4B identity includes its own checkpoint metadata hash. The panel validator accepts only the original Workbench v2 goals and catalogues. Any future panel expansion must register its own validated inputs.

Use a single resident model owner per machine. The loader serializes Metal predictions and synchronizes the device around each measurement. Keep network workers separate from model ownership. Loading all three advisors in every process would multiply memory usage.

## Restore and check

The ignored paths under `local_inference/artifacts/kaggle/qwen3-4b` and `local_inference/artifacts/models/qwen3-4b` hold the downloaded export and inference bundle respectively. The private `local_inference/artifacts/kaggle/verified-qwen3-4b.json` records all digests. The canonical checkpoint file map hashes to `652b0bd6e3c786337e1f76fce4227fe9ee835739af10774bad13208d74a22b2d`.

From the repository root, restore the original export and backbone only if missing. The comparison expects the retained training files and the independently downloaded versioned export.

```sh
.venv/bin/python scripts/collect_run.py qwen3-4b 1
.venv/bin/python scripts/fetch_backbones.py qwen3-4b
.venv/bin/kaggle kernels output denismuradyan/tcin-qwen3-4b/1 -p local_inference/artifacts/kaggle/qwen3-4b -q
.venv/bin/python -m local_inference.extension --prepare-four
```

For the private regression check, restore both original model bundles and the retained local replay evidence described in the [inference notes](../local_inference/README.md). Pick a fresh output directory name. The check runs offline and writes only to ignored local results. It never starts a notebook, opens a port, calls an actor or changes the study database.

```sh
OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 .venv/bin/python -m local_inference.extension --smoke local-check
```

The dispatcher can instantiate `local_inference.extension.MetalPredictors(tiers)` once and call `predict(job(tier, record))` to receive the checked value and elapsed inference seconds. Store the job's state ID and runtime metadata with each new observation. The dispatcher owns durable storage and recovery.

## Offline check on 5 December 2026

We loaded all three models together on the 48 GB Mac and replayed the 32 distinct synthetic states in archived packet 15 twice per advisor. The private evidence is in `local_inference/results/extension-20261205/`. All 192 predictions passed the structural and decision checks. Comparing the saved JSON values after the run gave 96 identical pairs, including the numerical scores. The two historical control states for each original model reproduced the previous action and exact feedback. The 4B advisor had no historical reference.

| Advisor | Median seconds per prediction | First-pass interventions out of 32 | Matching repeats |
| --- | ---: | ---: | ---: |
| Harrier 0.6B | 0.094 | 15 | 32 |
| Qwen3 4B | 0.488 | 11 | 32 |
| Qwen3 8B | 0.864 | 21 | 32 |

The medians cover both passes, including cache reuse. They exclude model loading, inventory verification and queue time. The largest sampled Metal driver allocation was 24.84 GB, below the device recommendation of 40.20 GB. Other applications and parallel harness processes also use unified memory. These observations establish local feasibility on this sample. Intervention counts on a selected replay packet do not estimate improvements in task success.

Transformers emitted the known tokenizer warning for Harrier. We kept the released tokenizer and the same library versions to preserve continuity with the original collection. Both historical Harrier controls matched. No paid actor calls were made.
