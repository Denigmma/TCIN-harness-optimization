# Held-out checkpoint comparison

Reference: harrier-270m. Differences are reference minus comparison.

| Comparison | Source | States / tasks | Metric | Reference | Comparison | Difference [95% CI] | W / T / L |
|---|---|---:|---|---:|---:|---:|---:|
| ensemble | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8958 | -0.0208 [-0.0625, +0.0000] | 0 / 47 / 1 |
| ensemble | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.9375 | -0.0268 [-0.0605, -0.0005] | 0 / 43 / 5 |
| ensemble | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8958 | -0.0208 [-0.0625, +0.0000] | 0 / 47 / 1 |
| ensemble | tau-retail-train | 444 / 111 | joint_accuracy | 0.6351 | 0.7207 | -0.0856 [-0.1081, -0.0631] | 0 / 406 / 38 |
| ensemble | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8164 | 0.8611 | -0.0447 [-0.0567, -0.0334] | 1 / 404 / 39 |
| ensemble | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
| harrier-0.6b | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8750 | +0.0000 [-0.0625, +0.0625] | 1 / 46 / 1 |
| harrier-0.6b | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.9427 | -0.0320 [-0.0744, -0.0022] | 0 / 43 / 5 |
| harrier-0.6b | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8750 | +0.0000 [-0.0625, +0.0625] | 1 / 46 / 1 |
| harrier-0.6b | tau-retail-train | 444 / 111 | joint_accuracy | 0.6351 | 0.8401 | -0.2050 [-0.2230, -0.1847] | 1 / 351 / 92 |
| harrier-0.6b | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8164 | 0.9208 | -0.1044 [-0.1137, -0.0942] | 2 / 349 / 93 |
| harrier-0.6b | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
