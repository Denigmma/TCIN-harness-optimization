# Baseline integration smoke

Reference: lexical. Differences are reference minus comparison.

| Comparison | Source | States / tasks | Metric | Reference | Comparison | Difference [95% CI] | W / T / L |
|---|---|---:|---|---:|---:|---:|---:|
| fixed | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.2292 | 0.1042 | +0.1250 [+0.0208, +0.2083] | 11 / 32 / 5 |
| fixed | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.5010 | 0.3715 | +0.1295 [+0.0193, +0.2223] | 27 / 16 / 5 |
| fixed | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.5417 | 0.1042 | +0.4375 [+0.3333, +0.5417] | 26 / 17 / 5 |
| fixed | tau-retail-train | 444 / 111 | joint_accuracy | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
| fixed | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.3220 | 0.2183 | +0.1037 [+0.0935, +0.1141] | 324 / 80 / 40 |
| fixed | tau-retail-train | 444 / 111 | strategy_accuracy | 0.2590 | 0.2500 | +0.0090 [+0.0023, +0.0180] | 115 / 218 / 111 |
