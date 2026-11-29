# Internal evaluation of tool selection and feedback

## Decision protocol

Each state includes the preceding dialogue, action history and available schemas. The evaluator sees weak strategy and tool targets after prediction. Family identifiers stay within one split. The tau-retail source uses locally authored variants of training tasks from τ-bench. Its held-out split is internal to this corpus. Service World holds out two domains with the same six tool signatures. Both sources test interpolation or transfer between cases; unseen API signatures need a separate benchmark.

The first comparison uses three policies with no parameter fitting. Silence withholds every hint. Fixed advice sends CONTINUE with NO_TOOL and orders remaining tool names alphabetically. Lexical retrieval always selects GATHER, ranks schema names, descriptions and parameter JSON by BM25 against the history, and recommends the highest-ranked tool. Scores use a per-state catalogue, k1=1.2 and b=0.75. Ties sort by name; no term overlap selects NO_TOOL. These choices are available in the source for replication.

Strategy accuracy counts matches to the supplied label. MRR, NDCG@3 and Recall@3 evaluate the tool list for the labelled strategy. With multiple positive tools, Recall@3 divides by the number of positive tools. Joint accuracy requires the chosen strategy to match and the chosen tool to be among the positives. An explicit suggestion to proceed without a tool still sends the agent a message. Silence has no strategy or retrieval targets of its own.

## Results on the held-out states

Computed on 29 November 2026. Counts are states; several states can come from one request. The same 492 test states went to every policy.

| Source | States | Method | Strategy accuracy | MRR | Recall@3 | NDCG@3 | Joint accuracy |
|---|---:|---|---:|---:|---:|---:|---:|
| τ-retail variants | 444 | Fixed | 0.250 | 0.218 | 0.224 | 0.113 | 0.000 |
| τ-retail variants | 444 | Lexical | 0.259 | 0.322 | 0.571 | 0.323 | 0.000 |
| Service World proxy-v2 | 48 | Fixed | 0.104 | 0.372 | 0.563 | 0.362 | 0.104 |
| Service World proxy-v2 | 48 | Lexical | 0.542 | 0.501 | 0.729 | 0.516 | 0.229 |
| Both sources | 492 | Fixed | 0.236 | 0.233 | 0.257 | 0.137 | 0.010 |
| Both sources | 492 | Lexical | 0.287 | 0.339 | 0.587 | 0.342 | 0.022 |

Lexical retrieval raises Recall@3 on both sources. In the retail cases, a GATHER label and a correct top-ranked tool never coincide for this policy, even though the right tool appears among its first three on many states. A method that gets the tool list right can still select the wrong kind of correction. The weak test labels include only five states whose complete positive tool set is NO_TOOL. Subgroup scores for that case change by 20 percentage points for one decision.

The separate 92-state validation split contains 44 retail states and 48 proxy states. Fixed / lexical MRR is 0.204 / 0.376 on retail and 0.361 / 0.529 on the proxy. The distribution of sources differs from test. Source-specific comparisons should accompany pooled results.

## Proxy effects against silence

Service World executes a stochastic scripted actor for three paired seeds per arm on each test state. The effect is the difference in task success probability from the corresponding no-feedback branch. For silence this difference is zero by definition. The retail states have no paired continuations.

| Policy | Active hints among 48 proxy states | States with identifiable policy outcome | Mean observed effect in identifiable states | Worst-case interval over 48 states |
|---|---:|---:|---:|---:|
| Silence | 0 | 48 | 0.000 | [0.000, 0.000] |
| Fixed CONTINUE + NO_TOOL | 48 | 48 | -0.597 | [-0.597, -0.597] |
| Lexical GATHER | 48 | 26 | 0.000 | [-0.458, 0.458] |

For 22 lexical decisions the simulator did not execute the chosen intervention. The support interval allows each missing effect to vary from -1 to +1. It bounds the empirical comparison under missing outcomes. Seed variability and generalization to other requests require additional uncertainty estimates. On these 48 states the fixed instruction to continue reduces success by nearly 60 percentage points on average. This result describes the scripted proxy with its defined compliance rule. Transfer to an LLM requires paired task-level runs with that actor.

## Reproduction and checkpoint comparisons

Run from the repository root with the project environment active.

```bash
PYTHONPATH=src python -m tcin_model.baselines --data data --split validation --output outputs/baselines
PYTHONPATH=src python -m tcin_model.baselines --data data --split test --output outputs/baselines
```

Each method produces report.json with aggregate metrics, a strategy confusion matrix and slices by source, labelled strategy, NO_TOOL target and whether the policy intervened. Predictions.jsonl contains one record per state with predicted and labelled decisions, available outcome support, selected rankings and calibrated strategy probabilities where available. It omits raw prompts and dialogue. The two input SHA-256 digests for this comparison are:

| Source | Annotated records SHA-256 |
|---|---|
| service-world | `4e15fcf0bdc73daa33f4b7a4334a1c5f1424d6faf6e8c482fa5863d3806d7c7b` |
| tau-retail | `2745d25ef4850eda3b6511bc28af19afc0de25fc5063aa03a1b316ca9530865b` |

Current training code writes the same detailed reports under details/test inside the chosen run. Earlier training bundles can be evaluated independently. Run the following in a Kaggle GPU session with the project source, the data and an existing checkpoint available:

```bash
PYTHONPATH="$TCIN_PROJECT_ROOT/src" python -m tcin_model.postevaluate \
  --checkpoint "$TCIN_CHECKPOINT" --data "$TCIN_DATA_ROOT" \
  --split test --output "$TCIN_OUTPUT_DIR/details"
```

The standalone command evaluates the complete selected split regardless of any training pilot cap. Compare only identical state IDs when assessing model differences. For the human and LLM-agent studies, report paired task success, latency, token cost and harmful interventions by actor and harness. State-level ranking and proxy comparisons above measure separate outcomes.

## Executed paired continuations

The live simulator test can execute every selected arm, including choices missing from the logged comparison. A checkpoint-bound advisor receives the request, the observed event log and the six public schemas. It has no access to hidden offers, the grader or stored outcome labels. Both branches start from independent copies of the same post-tool state. The same proxy policy receives identical per-turn action draws and has eleven decision slots. A separate stream controls whether the proxy accepts a suggestion, with probability 0.76. The actor handles a limited set of suggestions and can still choose its ordinary action.

In **once**, the advisor has one opportunity at the initial checkpoint. In **repeat**, the advisor runs after each subsequent tool observation. In both modes the actor executes actual tool calls and the grader checks the final answer and mutations. A stored decision is reused only when a deterministic advisor would receive the identical complete visible state. The timing log distinguishes unique model evaluations and cache hits. Use per-step runtime measurements from the separate harness for deployment latency.

Four fresh paired seeds per state gave 192 pairs per policy and mode. There are 48 test checkpoints, six per request, from eight held-out requests in two domains. The table uses the empirical mean across pairs. The interval resamples whole requests with all their checkpoints and seeds together (2,000 draws, seed 9702). With eight independent request clusters it describes this particular simulator sample.

| Method | Feedback timing | Control success | Advised success | Paired change | 95% request bootstrap | Wins / losses | Tool calls control / advised |
|---|---|---:|---:|---:|---|---:|---:|
| Silence | Once or repeated | 0.901 | 0.901 | 0.000 | [0.000, 0.000] | 0 / 0 | 3.40 / 3.40 |
| CONTINUE + NO_TOOL | Once | 0.901 | 0.260 | -0.641 | [-0.771, -0.484] | 0 / 123 | 3.40 / 0.70 |
| CONTINUE + NO_TOOL | Repeated | 0.901 | 0.120 | -0.781 | [-0.927, -0.594] | 0 / 150 | 3.40 / 0.21 |
| Lexical GATHER | Once | 0.901 | 0.901 | 0.000 | [-0.021, 0.021] | 2 / 2 | 3.40 / 3.80 |
| Lexical GATHER | Repeated | 0.901 | 0.771 | -0.130 | [-0.203, -0.063] | 11 / 36 | 3.40 / 5.10 |

Changing how frequently the actor hears the same retrieval policy changes task success. The repeated lexical condition produces more tool calls and a lower completion rate. Each test seed belongs to the namespace heldout-policy-eval-v1, separate from the seeds used to generate labels. These measurements describe the fixed and lexical controls. The learned TCIN policies require their trained checkpoints.

```bash
PYTHONPATH=src:. python -m tcin_model.proxy_eval --baseline lexical --data data \
  --output outputs/proxy/lexical --mode both --repetitions 4
```

To run the trained policy on Kaggle, provide the project and its source directory on the import path so the evaluator can reuse the exact actor and environment:

```bash
PYTHONPATH="$TCIN_PROJECT_ROOT/src:$TCIN_PROJECT_ROOT" python -m tcin_model.proxy_eval \
  --checkpoint "$TCIN_CHECKPOINT" --data "$TCIN_DATA_ROOT" \
  --output "$TCIN_OUTPUT_DIR/proxy" --mode both --repetitions 4
```

Each mode writes summary.json and pairs.jsonl with observed actions, side effects, acceptance draws and final grades for both branches. The proxy consumes the structured strategy and tool, while the LLM testing harness receives the rendered template. Its results measure control of this specific simulated policy.

## How much improvement was available in a single intervention?

The original held-out branch data contain a silence control and five candidate messages for each of 48 states, with three shared random draws each. Silence solved 129 of 144 continuations (89.6%). Even a selector allowed to see the outcome of every candidate on the current draw could rescue just three of the 15 failed continuations (132/144, 91.7%). This 2.08 percentage-point gap is an empirical ceiling on this finite table of single interventions. It applies to these candidates, seeds, actor and timing.

A second calculation chose one treatment per state using two of the three draws, then evaluated it on the held-out draw. Ties favored silence, followed by the fixed candidate order. Rotating the held-out draw yielded two rescues and zero harm, or +1.39 percentage points across 144 folds; the request-cluster interval was [0.00, 4.17] points. This diagnostic requires a resettable environment and access to alternate futures. The learned policies are assessed separately on four fresh paired draws per state. Repeated advice at later steps has a different reachable set of trajectories. [Raw diagnostic](../testing/bench/results/oracle-diagnostic.json) · [Trained policy comparisons](paired-policies.md)
