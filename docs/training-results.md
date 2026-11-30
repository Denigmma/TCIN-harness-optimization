# Measured Kaggle training results

The test split contains 444 constructed retail states and 48 service simulator states. It evaluates supervision and tool ranking. Each run selects its checkpoint on validation loss. The GPU time below sums epoch training and validation; download, final evaluation and notebook start-up are additional.

| Encoder | Variant | Epoch | Strategy accuracy | Joint accuracy | MRR | Recall@3 | Effect MAE | p50 / p95 ms | Peak GiB | Epoch total, min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m/versions/1) | full | 2/3 | 0.980 | 0.659 | 0.826 | 0.975 | 0.119 | 61.5 / 66.5 | 0.88 | 12.7 |
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-matched-reference/versions/1) | matched_reference | 2/3 | 0.980 | 0.663 | 0.828 | 0.975 | 0.121 | 47.5 / 49.9 | 0.88 | 11.2 |
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-parallel/versions/1) | parallel | 2/3 | 0.980 | 0.669 | 0.834 | 0.975 | 0.137 | 43.5 / 46.2 | 0.88 | 10.1 |
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-cf/versions/1) | without_cf | 2/3 | 0.980 | 0.663 | 0.832 | 0.965 | n/a | 44.5 / 47.0 | 0.88 | 10.4 |
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-diagnosis/versions/1) | without_diagnosis | 2/3 | 0.974 | 0.654 | 0.826 | 0.976 | 0.102 | 45.5 / 47.8 | 0.88 | 10.6 |
| [harrier-270m](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-strategy/versions/1) | without_strategy | 3/3 | 0.980 | 0.846 | 0.918 | 0.947 | 0.106 | 46.4 / 49.5 | 0.88 | 11.0 |
| [harrier-0.6b](https://www.kaggle.com/code/denismuradyan/tcin-harrier-0-6b/versions/1) | full | 3/3 | 0.980 | 0.843 | 0.923 | 0.987 | 0.085 | 101.9 / 190.7 | 2.18 | 19.6 |
| [qwen3-4b](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-4b/versions/1) | full | 3/3 | 0.990 | 0.868 | 0.934 | 0.989 | 0.093 | 710.2 / 1376.2 | 5.34 | 290.9 |
| [qwen3-8b](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-8b/versions/1) | full | 3/3 | 0.980 | 0.848 | 0.925 | 0.988 | 0.093 | 1438.0 / 2775.0 | 6.81 | 375.7 |

![TCIN held-out quality and latency](training-comparison.png)

Latency is a GPU-synchronized encoder/heads measurement for one state with the schema cache in its actual state. The harness and actor add their own latency. Machine-readable metrics include per-aspect error, calibration and pairwise accuracy. Feedback utility is measured separately from matching supervised labels. [Metrics](../testing/bench/results/trained-summary.json)
