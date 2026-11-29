# CPU inference on Kaggle

The two trained full TCIN checkpoints ran on the same frozen 32-state panel in a Kaggle CPU notebook. Each checkpoint ran in a fresh process. The benchmark uses FP32 and a batch size of one.

Hardware: Intel(R) Xeon(R) CPU @ 2.20GHz. Linux 6.18.55+, PyTorch 2.11.0+cpu. The host reported 4 logical CPUs, with affinity to 4 CPUs and cgroup quota/period 400000 100000. The benchmark fixed two Torch intra-op threads and one inter-op thread.

| Trained checkpoint | Base fetch (s) | Local model load (s) | Cold p50 / p95 (ms) | Warm p50 / p95 (ms) | Process peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| harrier-270m | 20.4 | 2.68 | 2328.8 / 3611.0 | 445.0 / 759.4 | 2795.9 |
| harrier-0.6b | 41.9 | 1.91 | 8902.2 / 13286.4 | 1746.3 / 2983.1 | 4613.7 |

The two sources have different catalogues and input histories. Each row below contains 16 states.

| Model | Source | Available tools | Cold p50 / p95 (ms) | Warm p50 / p95 (ms) |
|---|---|---:|---:|---:|
| harrier-270m | service-world/proxy-v2 | 6 | 1269.6 / 1440.0 | 603.2 / 760.6 |
| harrier-270m | tau-retail-train | 14 | 3370.7 / 3779.0 | 340.6 / 575.3 |
| harrier-0.6b | service-world/proxy-v2 | 6 | 4576.7 / 5327.4 | 2294.4 / 2979.0 |
| harrier-0.6b | tau-retail-train | 14 | 12772.8 / 13744.5 | 1232.4 / 2269.3 |

![CPU latency by schema-cache condition](../testing/bench/results/cpu-inference/latency.png)

The panel contains 16 held-out retail states spanning four observation scenarios and 16 Service World states spanning eight tasks. Both models processed the same IDs in the same order. For every state, the cold measurement starts with an empty schema-embedding cache. The warm measurement immediately repeats that state with its populated cache. Context encoding runs on both passes. Timing covers the full predictor call, including tokenization, conditional ranking and feedback assembly. It excludes model download, loading and actor generation.

Peak RSS is the Linux process high-water mark through the audit, including the Python runtime, base encoder, adapter, heads and temporary tensors. Linux reports ru_maxrss in KiB; the benchmark divides by 1,024 to obtain MiB. Native harness verification runs after the memory measurement. With 32 observations, tail latency describes this sample and its two catalogues. The executed notebook preserves a Transformers tokenizer regex warning raised when loading the pinned base snapshots. The benchmark used the tokenizer files as distributed for these revisions.

Runtime integration used the native harness, the offline scripted actor and case library-77-book. The advised arm executed 6 tool calls and 6 trained predictor calls, emitting 6 hints. The control made 6 tool calls and 0 predictor calls. The outcome checker recorded control=True and advised=True.

[Kaggle run, version 1](https://www.kaggle.com/code/denismuradyan/tcin-harrier-cpu-inference) · [Executed notebook](../notebooks/executed/tcin-harrier-cpu-inference-v1.ipynb) · [Frozen states and checkpoint digests](../testing/bench/manifests/cpu-harrier-v1.json) · [Per-state predictions and measurements](../testing/bench/results/cpu-inference/) · [Native smoke](../testing/bench/results/cpu-inference/native-smoke.json)

To regenerate the notebook bundle, run `.venv/bin/python scripts/prepare_cpu_inference.py`. To verify the downloaded results and rebuild this report, run `.venv/bin/python scripts/collect_cpu_inference.py --version 1 --local-only`.
