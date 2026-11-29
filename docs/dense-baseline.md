# Original Harrier cosine retrieval versus TCIN

This comparison uses the frozen Microsoft Harrier 270M release and the trained TCIN 270M checkpoint on the same observed states. The original baseline disables the context adapter, applies the same instruction, tokenizer, head/tail truncation and last-token L2 normalization, then ranks schemas by cosine similarity. The same frozen schema vectors are available to TCIN. Each method computes its own context representation.

| Source | Call states / requests | Similarity or TCIN rule | Hit@1 | MRR | Recall@3 |
|---|---:|---|---:|---:|---:|
| api-bank/level-1-given-desc | 24 / 23 | Original cosine | 0.292 | 0.523 | 0.667 |
| api-bank/level-1-given-desc | 24 / 23 | TCIN, predicted strategy | 0.000 | 0.037 | 0.000 |
| api-bank/level-1-given-desc | 24 / 23 | TCIN, marginalized | 0.000 | 0.036 | 0.000 |
| service-world/proxy-v2 | 43 / 8 | Original cosine | 0.558 | 0.756 | 0.721 |
| service-world/proxy-v2 | 43 / 8 | TCIN, predicted strategy | 0.977 | 0.988 | 1.000 |
| service-world/proxy-v2 | 43 / 8 | TCIN, marginalized | 0.977 | 0.988 | 1.000 |
| service-world/proxy-v2 | 43 / 8 | TCIN, labelled strategy | 1.000 | 1.000 | 1.000 |
| tau-retail-train | 444 / 111 | Original cosine | 0.320 | 0.545 | 0.727 |
| tau-retail-train | 444 / 111 | TCIN, predicted strategy | 0.637 | 0.816 | 0.983 |
| tau-retail-train | 444 / 111 | TCIN, marginalized | 0.637 | 0.817 | 0.983 |
| tau-retail-train | 444 / 111 | TCIN, labelled strategy | 0.637 | 0.816 | 0.983 |
| Internal pooled | 487 / 119 | Original cosine | 0.341 | 0.563 | 0.726 |
| Internal pooled | 487 / 119 | TCIN, predicted strategy | 0.667 | 0.832 | 0.985 |
| Internal pooled | 487 / 119 | TCIN, marginalized | 0.667 | 0.832 | 0.985 |
| Internal pooled | 487 / 119 | TCIN, labelled strategy | 0.669 | 0.833 | 0.985 |

The primary retrieval comparison removes the NO_TOOL sentinel from both lists and evaluates cases with at least one labelled real API. For multiple relevant tools, Hit@1 counts membership in the positive set, MRR uses the best positive rank, and Recall@3 counts the fraction of all positives in the first three. The predicted strategy and marginal distribution are deployable decisions. The labelled strategy is an internal diagnostic. API-Bank contains only observed next-call targets. Its 24 call states are evaluated with the complete 53-API catalogue. Alphabetical tool name breaks exact score ties.

For Internal pooled, the paired change in MRR from cosine to marginalized TCIN is +0.269 (95% request-cluster bootstrap [+0.242, +0.296], 2,000 resamples).

For api-bank/level-1-given-desc, the paired change in MRR from cosine to marginalized TCIN is -0.487 (95% request-cluster bootstrap [-0.622, -0.350], 2,000 resamples).

The sign reverses on the external catalogue. The trained policy's advantage is specific to the internal tasks in this comparison. The original embeddings retrieve the correct API in their first three on 16 of 24 external calls; the learned policy does so on none. This experiment compares complete decision paths and cannot identify how much of the reversal comes from the adapter, choice of strategy or supervised tool head.

## Call versus NO_TOOL

The original cosine model supplies no embedding or learned score for NO_TOOL. A separate rule predicts NO_TOOL when the highest real-tool similarity is below 0.67897555. Only internal validation states were used (4 no-call and 88 call). Threshold selection maximized balanced accuracy over 93 distinct candidate boundaries, with ties resolved in favor of the smaller threshold. Validation correctly classified 4/4 no-call and 1/88 call states, balanced accuracy 0.506. The threshold was written before scoring the external data. The selected threshold suppressed 87 of the 88 known validation calls. A single cutoff on maximum similarity had little ability to separate these two categories here.

| Source | Method | Correct no-call / no-call | Calls incorrectly suppressed / calls | Exact top decision, all states |
|---|---|---:|---:|---:|
| api-bank/level-1-given-desc | Original cosine | 136 / 172 | 24 / 24 | 0.694 |
| api-bank/level-1-given-desc | TCIN, predicted strategy | 0 / 172 | 0 / 24 | 0.000 |
| api-bank/level-1-given-desc | TCIN, marginalized | 0 / 172 | 0 / 24 | 0.000 |
| service-world/proxy-v2 | Original cosine | 5 / 5 | 41 / 43 | 0.125 |
| service-world/proxy-v2 | TCIN, predicted strategy | 0 / 5 | 0 / 43 | 0.875 |
| service-world/proxy-v2 | TCIN, marginalized | 0 / 5 | 0 / 43 | 0.875 |
| tau-retail-train | Original cosine | 0 / 0 | 444 / 444 | 0.000 |
| tau-retail-train | TCIN, predicted strategy | 0 / 0 | 0 / 444 | 0.637 |
| tau-retail-train | TCIN, marginalized | 0 / 0 | 0 / 444 | 0.637 |

TCIN uses its calibrated native NO_TOOL mass for these decision rows. The separate intervention-effect gate determines whether to send a message to the actor. The no-call target describes whether the recorded actor next used a tool, while the intervention gate describes whether advice is worth sending.

## Computational cost

| Source | Timed states | Original cosine p50 / p95, ms | TCIN p50 / p95, ms |
|---|---:|---:|---:|
| api-bank/level-1-given-desc | 196 | 489.1 / 809.0 | 507.5 / 829.8 |
| service-world/proxy-v2 | 48 | 579.6 / 790.8 | 585.7 / 824.9 |
| tau-retail-train | 444 | 371.7 / 633.0 | 387.7 / 669.4 |

Kaggle CPU, Intel(R) Xeon(R) CPU @ 2.20GHz, FP32, batch size one, 2 intra-op threads and 1 inter-op thread. The model, adapter and heads occupied one shared process. Startup, including checkpoint resolution/loading, took 10.7 s. Shared schema precomputation took 4.7 s for 20 internal schemas and 11.5 s for 53 external schemas. Validation encoding took 51.2 s. Reported call latencies include tokenization, encoding, cache lookup and scoring. TCIN also formats the public feedback output. Offline metric calculation is outside both timers. The two methods ran in separate sequential passes on the same host. Latency differences are descriptive.

[Frozen Kaggle version 1](https://www.kaggle.com/code/denismuradyan/tcin-dense-baseline/versions/1) · [Executed notebook](../notebooks/executed/tcin-dense-baseline-v1.ipynb) · [Predictions, validation scores and metric counts](../testing/bench/results/dense-baseline/)
