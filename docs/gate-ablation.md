# Does the learned effect threshold help?

The threshold changed zero task outcomes in either mode. Relative to always sending, it saved 44 messages on the first-decision comparison and 246 messages under repeated advice. All rescues and harmful outcomes relative to silence occurred on the same paired trials. The measured success gain over silence therefore also occurs when the gate is disabled.

We loaded the full trained Harrier 270M once on Kaggle CPU in FP32. For each observed history the checkpoint selected its preferred strategy and its highest-ranked tool under that strategy. The deployed policy sent that pair when its estimated effect was strictly positive. The always-send policy passed the same pair to the actor at every eligible decision. One shared cache served both policies and both modes. The checkpoint, calibration and scores were fixed throughout.

## Paired outcomes

| Advice opportunity | Policy | Success / 192 | Wins / losses vs silence | Hints sent | Next actions changed by hints | Mean tool calls |
|---|---|---:|---:|---:|---:|---:|
| once | Silence | 173 | 0 / 0 | 0 | 0 | 3.40 |
| once | gated | 176 | 4 / 1 | 148 | 54 | 3.49 |
| once | always | 176 | 4 / 1 | 192 | 61 | 3.53 |
| repeat | Silence | 173 | 0 / 0 | 0 | 0 | 3.40 |
| repeat | gated | 184 | 15 / 4 | 715 | 248 | 3.89 |
| repeat | always | 184 | 15 / 4 | 961 | 308 | 4.01 |

| Gated minus always-send | Difference, pp | 95% request-cluster interval, pp | Wins / losses / ties | Different tool histories | Different final answers | Different environment side effects |
|---|---:|---:|---:|---:|---:|---:|
| once | +0.00 | [+0.00, +0.00] | 0 / 0 / 192 | 7 | 0 | 0 |
| repeat | +0.00 | [+0.00, +0.00] | 0 / 0 / 192 | 48 | 0 | 0 |

Each mode used 48 held-out snapshots from eight original requests in two Service World families, with four fresh continuations per snapshot. A single policy consultation occurred at restored turn zero in once mode. In repeat mode the actor could receive feedback at every step. Every branch used the same fixed seeds, separate compliance draws and eleven-decision ceiling. Each bootstrap replicate sampled eight requests with replacement and retained all their snapshots and seeds. Intervals are percentile intervals from 2,000 replicates with seed 9702. When all observed pairs tie, every resample has difference zero. That degenerate interval does not establish equivalence on new requests.

## Actions and harm

| Mode | Suggested strategy / tool | Sent, gate | Changed action, gate | Sent, always | Changed action, always |
|---|---|---:|---:|---:|---:|
| once | GATHER/inspect_offer | 116 | 36 | 116 | 36 |
| once | REPLAN/inspect_offer | 32 | 18 | 32 | 18 |
| once | RETRY/reserve_offer | 0 | 0 | 44 | 7 |
| repeat | GATHER/inspect_offer | 626 | 198 | 591 | 197 |
| repeat | REPLAN/inspect_offer | 88 | 49 | 143 | 57 |
| repeat | RETRY/inspect_offer | 1 | 1 | 7 | 5 |
| repeat | RETRY/reserve_offer | 0 | 0 | 220 | 49 |

A changed next action means that the actor, on that exact visible history and random draw, selected a different call, arguments or final answer from its no-hint choice. Once an action differs, repeated advice can lead the actor to different subsequent histories. The table reports actual visits along each policy's trajectories. Both policies still require a checkpoint prediction at an eligible state. Sending fewer hints measures a reduction in messages; end-to-end LLM latency and token savings await a live actor.

| Mode | Gate avoids harm from always-send | Gate causes harm where always-send preserves success | Gate forgoes a rescue by always-send | Gate rescues where always-send also fails |
|---|---:|---:|---:|---:|
| once | 0 | 0 | 0 | 0 |
| repeat | 0 | 0 | 0 | 0 |

The four columns condition on the same silent outcome and classify policy disagreements. A rescue turns a silent failure into success. Harm turns a silent success into failure. The summary file also contains all joint outcome counts, counts by independent request, and first differing action names in each paired trajectory.

## Reproduction and scope

Across both modes, the two policies consulted the cache 2,283 times on 371 distinct histories. The source dataset and trained component hashes were verified before inference. We replayed every downloaded trajectory from its stored visible-context prediction and verified full state and log equality. Silent control histories also matched both modes and the archived Harrier GPU policy evaluation v1, byte-for-byte under canonical serialization. There were no calls to a language model or updates to weights.

The experiment isolates the inference-time send decision for this checkpoint and scripted actor. The proxy consumes the strategy and tool symbolically. It does not interpret the natural-language template or the four diagnostic scores. Training without counterfactual losses changes the fitted weights and answers a different ablation question. The eight independent requests and one proxy actor limit extrapolation to real LLM behavior.

[Kaggle CPU version 1](https://www.kaggle.com/code/denismuradyan/tcin-gate-ablation/versions/1) · [Executed notebook](../notebooks/executed/tcin-gate-ablation-v1.ipynb) · [Verified counts and hashes](../testing/bench/results/gate-ablation/summary.json)
