# Measured Kaggle training results

The test split contains 444 constructed retail states and 48 service simulator states. It evaluates supervision and tool ranking. Each run selects its checkpoint on validation loss. The GPU time below sums epoch training and validation; download, final evaluation and notebook start-up are additional.

| Encoder | Variant | Epoch | Strategy accuracy | Joint accuracy | MRR | Recall@3 | Effect MAE | p50 / p95 ms | Peak GiB | Epoch total, min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m) | full | 2/3 | 0.980 | 0.659 | 0.826 | 0.975 | 0.119 | 61.5 / 66.5 | 0.88 | 12.7 |
| [harrier-0.6b](https://www.kaggle.com/code/denismuradyan/tcin-harrier-0-6b) | full | 3/3 | 0.980 | 0.843 | 0.923 | 0.987 | 0.085 | 101.9 / 190.7 | 2.18 | 19.6 |

![TCIN held-out quality and latency](training-comparison.png)

Latency is a GPU-synchronized encoder/heads measurement for one state with the schema cache in its actual state. The harness and actor add their own latency. Machine-readable metrics include per-aspect error, calibration and pairwise accuracy. Feedback utility is measured separately from matching supervised labels. [Metrics](../testing/bench/results/trained-summary.json)
