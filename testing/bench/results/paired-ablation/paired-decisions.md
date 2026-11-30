# Held-out checkpoint comparison

Reference: harrier-270m-matched_reference. Differences are reference minus comparison.

| Comparison | Source | States / tasks | Metric | Reference | Comparison | Difference [95% CI] | W / T / L |
|---|---|---:|---|---:|---:|---:|---:|
| harrier-270m-parallel | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8333 | +0.0417 [+0.0000, +0.1042] | 2 / 46 / 0 |
| harrier-270m-parallel | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.9010 | +0.0097 [-0.0179, +0.0417] | 2 / 41 / 5 |
| harrier-270m-parallel | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8750 | +0.0000 [+0.0000, +0.0000] | 0 / 48 / 0 |
| harrier-270m-parallel | tau-retail-train | 444 / 111 | joint_accuracy | 0.6396 | 0.6509 | -0.0113 [-0.0586, +0.0338] | 52 / 335 / 57 |
| harrier-270m-parallel | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8194 | 0.8270 | -0.0075 [-0.0323, +0.0158] | 53 / 330 / 61 |
| harrier-270m-parallel | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
| harrier-270m-without_cf | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8750 | +0.0000 [-0.0625, +0.0625] | 1 / 46 / 1 |
| harrier-270m-without_cf | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.9444 | -0.0337 [-0.0744, -0.0040] | 0 / 43 / 5 |
| harrier-270m-without_cf | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8750 | +0.0000 [-0.0625, +0.0625] | 1 / 46 / 1 |
| harrier-270m-without_cf | tau-retail-train | 444 / 111 | joint_accuracy | 0.6396 | 0.6396 | +0.0000 [-0.0068, +0.0068] | 1 / 442 / 1 |
| harrier-270m-without_cf | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8194 | 0.8202 | -0.0008 [-0.0043, +0.0028] | 2 / 438 / 4 |
| harrier-270m-without_cf | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
| harrier-270m-without_diagnosis | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8125 | +0.0625 [+0.0000, +0.1250] | 3 / 45 / 0 |
| harrier-270m-without_diagnosis | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.9003 | +0.0104 [+0.0000, +0.0312] | 1 / 47 / 0 |
| harrier-270m-without_diagnosis | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8125 | +0.0625 [+0.0000, +0.1250] | 3 / 45 / 0 |
| harrier-270m-without_diagnosis | tau-retail-train | 444 / 111 | joint_accuracy | 0.6396 | 0.6374 | +0.0023 [+0.0000, +0.0068] | 1 / 443 / 0 |
| harrier-270m-without_diagnosis | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8194 | 0.8183 | +0.0011 [+0.0000, +0.0034] | 1 / 443 / 0 |
| harrier-270m-without_diagnosis | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
| harrier-270m-without_strategy | service-world/proxy-v2 | 48 / 8 | joint_accuracy | 0.8750 | 0.8333 | +0.0417 [-0.0417, +0.1047] | 3 / 44 / 1 |
| harrier-270m-without_strategy | service-world/proxy-v2 | 48 / 8 | gold_strategy_tool_mrr | 0.9107 | 0.8979 | +0.0128 [-0.0137, +0.0440] | 2 / 41 / 5 |
| harrier-270m-without_strategy | service-world/proxy-v2 | 48 / 8 | strategy_accuracy | 0.8750 | 0.8750 | +0.0000 [-0.0625, +0.0625] | 1 / 46 / 1 |
| harrier-270m-without_strategy | tau-retail-train | 444 / 111 | joint_accuracy | 0.6396 | 0.8468 | -0.2072 [-0.2297, -0.1846] | 6 / 340 / 98 |
| harrier-270m-without_strategy | tau-retail-train | 444 / 111 | gold_strategy_tool_mrr | 0.8194 | 0.9200 | -0.1005 [-0.1134, -0.0860] | 6 / 339 / 99 |
| harrier-270m-without_strategy | tau-retail-train | 444 / 111 | strategy_accuracy | 0.9910 | 0.9910 | +0.0000 [+0.0000, +0.0000] | 0 / 444 / 0 |
