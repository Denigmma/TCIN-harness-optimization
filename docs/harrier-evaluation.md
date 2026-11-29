# Held-out evaluation of the Harrier checkpoints

The two full checkpoints and their equal-weight ensemble were scored on the same held-out states. Their selected validation epochs were 2 (270M) and 3 (0.6B). [Executed Kaggle notebook, version 1](https://www.kaggle.com/code/denismuradyan/tcin-harrier-policy-evaluation/versions/1)

| Policy | Source | States | Strategy accuracy | Tool MRR | Joint accuracy | Hints |
|---|---|---:|---:|---:|---:|---:|
| harrier-270m | service-world/proxy-v2 | 48 | 0.875 | 0.911 | 0.875 | 37 |
| harrier-270m | tau-retail-train | 444 | 0.991 | 0.816 | 0.635 | 396 |
| harrier-0.6b | service-world/proxy-v2 | 48 | 0.875 | 0.943 | 0.875 | 35 |
| harrier-0.6b | tau-retail-train | 444 | 0.991 | 0.921 | 0.840 | 240 |
| ensemble | service-world/proxy-v2 | 48 | 0.896 | 0.938 | 0.896 | 35 |
| ensemble | tau-retail-train | 444 | 0.991 | 0.861 | 0.721 | 405 |

The replay experiment used 48 post-tool checkpoints from 8 separate requests across 2 held-out domains. The scripted actor completed each checkpoint under 4 fresh paired seeds. The interval resamples whole requests and includes all of their states and repetitions.

| Policy | Timing | Success without / with TCIN | Paired change | 95% request bootstrap | Wins / losses | Hints / changed actions |
|---|---|---:|---:|---|---:|---:|
| harrier-270m | once | 0.901 / 0.917 | +0.016 | [+0.000, +0.036] | 4 / 1 | 148 / 54 |
| harrier-270m | repeat | 0.901 / 0.958 | +0.057 | [+0.021, +0.099] | 15 / 4 | 714 / 249 |
| harrier-0.6b | once | 0.901 / 0.917 | +0.016 | [+0.000, +0.036] | 4 / 1 | 140 / 39 |
| harrier-0.6b | repeat | 0.901 / 0.964 | +0.062 | [+0.010, +0.125] | 13 / 1 | 556 / 185 |
| ensemble | once | 0.901 / 0.917 | +0.016 | [+0.000, +0.036] | 4 / 1 | 140 / 45 |
| ensemble | repeat | 0.901 / 0.969 | +0.068 | [+0.016, +0.130] | 15 / 2 | 610 / 198 |

The positive bootstrap intervals belong to harrier-270m (repeat), harrier-0.6b (repeat), ensemble (repeat). This experiment measures a stochastic simulator with a fixed compliance policy. The two test domains share training-time tool signatures. Transfer to LLM actors and new APIs requires the separate harness benchmark.

In a separate native harness smoke, the offline scripted actor made 7 actor decisions and 6 tool calls without TCIN. With the trained 270M checkpoint it made 7 decisions, 6 tool calls and 6 actual advisor calls. 6 suggestions reached its history. The grading outcomes were True and True, respectively. This smoke checks the integration point and checkpoint loading.
