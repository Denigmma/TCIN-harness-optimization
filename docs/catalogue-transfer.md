# Retrieval as the tool catalogue grows

The trained Harrier 270M checkpoint ran on Kaggle CPU on 36 distinct test states representing 24 original requests. The panel extends the deployment latency study's 16 retail and 16 Service World states with the four remaining test states labelled NO_TOOL. The weak retail labels and replay-derived Service World targets stay fixed throughout the comparison.

| Source | Target | Tier | States / requests | Hit@1 | MRR | Recall@3 | Distractor@1, gold / chosen strategy | Warm p50 / p95, ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| service-world/proxy-v2 | API | 6 | 15 / 8 | 1.000 | 1.000 | 1.000 | 0.000 / 0.000 | 757.9 / 1089.4 |
| service-world/proxy-v2 | API | 16 | 15 / 8 | 0.500 | 0.736 | 0.733 | 0.500 / 0.500 | 760.2 / 1044.4 |
| service-world/proxy-v2 | API | 32 | 15 / 8 | 0.233 | 0.526 | 0.633 | 0.767 / 0.767 | 764.4 / 1019.1 |
| service-world/proxy-v2 | API | 64 | 15 / 8 | 0.200 | 0.372 | 0.200 | 0.800 / 0.800 | 779.5 / 1011.1 |
| service-world/proxy-v2 | NO_TOOL | 6 | 5 / 3 | 0.000 | 0.143 | 0.000 | 0.000 / 0.000 | 954.7 / 995.8 |
| service-world/proxy-v2 | NO_TOOL | 16 | 5 / 3 | 0.000 | 0.123 | 0.000 | 0.000 / 0.200 | 958.0 / 1038.9 |
| service-world/proxy-v2 | NO_TOOL | 32 | 5 / 3 | 0.000 | 0.096 | 0.000 | 0.000 / 0.200 | 965.5 / 1035.2 |
| service-world/proxy-v2 | NO_TOOL | 64 | 5 / 3 | 0.000 | 0.060 | 0.000 | 0.000 / 0.200 | 962.4 / 1033.8 |
| tau-retail-train | API | 14 | 16 / 16 | 0.562 | 0.781 | 1.000 | 0.000 / 0.000 | 397.9 / 836.0 |
| tau-retail-train | API | 16 | 16 / 16 | 0.562 | 0.781 | 1.000 | 0.000 / 0.000 | 385.0 / 832.9 |
| tau-retail-train | API | 32 | 16 / 16 | 0.562 | 0.781 | 1.000 | 0.000 / 0.000 | 384.9 / 808.7 |
| tau-retail-train | API | 64 | 16 / 16 | 0.562 | 0.781 | 1.000 | 0.000 / 0.000 | 389.2 / 828.2 |

![MRR by catalogue size](../testing/bench/results/catalogue-transfer/retrieval.png)

On service-world/proxy-v2 (API), expanding to 64 external APIs changed MRR by -0.628 and Recall@3 by -0.800.
On service-world/proxy-v2 (NO_TOOL), expanding to 64 external APIs changed MRR by -0.083 and Recall@3 by +0.000.
On tau-retail-train (API), expanding to 64 external APIs changed MRR by +0.000 and Recall@3 by +0.000.

Each tier preserves all original tools, with NO_TOOL as one separate internal candidate. The 64 distractors combine archive-only order, profile, reservation and policy operations with unrelated sensor, map and media APIs. Their disjoint registries contain none of the live task records. Tier labels count external APIs only. A fixed seed controls membership and order, and the larger tiers contain each smaller catalogue in the same relative order. The two seeds per state are repeated measurements. Request counts group repeated proxy checkpoints and retail variants derived from the same request.

MRR and Hit@1 use the first labelled relevant tool under the gold strategy. Recall@3 is the fraction of all labelled positives among the first three. Distractor@1 is reported separately under the gold strategy and the model's own strategy, before the gate decides whether to emit advice. Each timed predictor call follows an untimed warm-up on the same catalogue. Context encoding, set attention, ranking and template generation run again. Wall time includes no network call or model loading. The sample has five NO_TOOL states and two held-out proxy domains. This stress test measures interference from synthetic decoys. It cannot establish selection of genuinely novel useful APIs or task-level agent improvement.

[Kaggle version 1](https://www.kaggle.com/code/denismuradyan/tcin-catalogue-transfer/versions/1) · [Executed notebook](../notebooks/executed/tcin-catalogue-transfer-v1.ipynb) · [Complete results](../testing/bench/results/catalogue-transfer/)
