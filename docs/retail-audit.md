# Independent audit of retail supervision

On 32 previously unreviewed test goals, Terra and Luna agreed with each other on 25 next strategies. They agreed with the constructed label on only 16 and 18, respectively. A model can therefore reproduce the retail templates accurately and still recommend strategies that differ from an independent reading of the same observation.

## Selection and blinding

The audit uses the internal test split drawn from the upstream retail training tasks. It covers eight states each for the authentication, profile, failed-lookup and verified scenarios. A fixed hash ranks public state IDs within each scenario. All previous review IDs, all sibling states of those previously reviewed goals and any repeat goal within the new audit are excluded. Selection preceded access to checkpoint decisions. The released manifest and raw review files are listed in the [retail data card](../data/tau-retail/README.md).

Each rater saw a shared rubric, full available API schemas, the task context and an opaque case ID. The controlled inputs omitted the scenario code, weak label, prior Terra overrides, predictions and other reviewer's answers. The case order was permuted separately for each model. Four isolated eight-case sessions per model followed a discarded two-case smoke check. There were 64 validated study responses in total. Both raters are internal Codex models at low reasoning effort. Source, family and possible stylistic biases are shared. The panel contains authentic task descriptions with constructed observations; it is not a human-adjudicated estimate of real deployment quality.

## Agreement

| Comparison | Strategy equality | Cohen's κ | Tool-set exact | Mean tool Jaccard | Joint exact | Mean aspect MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Terra / Luna | 25/32 | 0.594 | 20/32 | 0.641 | 18/32 | 0.277 |
| Terra / silver | 16/32 | 0.333 | 20/32 | 0.625 | 16/32 | 0.289 |
| Luna / silver | 18/32 | 0.417 | 26/32 | 0.844 | 16/32 | 0.241 |

Tool exact compares the entire set, ignoring order. Jaccard is intersection size divided by union size for each state and then averaged; two empty tool sets receive one. Joint exact requires both the strategy and tool set to match. Cohen's κ uses the two observed categorical marginals. Zero-variance comparisons can have undefined κ in an eight-state subgroup.

| Aspect (0 to 1) | Terra / Luna MAE | Terra / silver MAE | Luna / silver MAE |
| --- | ---: | ---: | ---: |
| Goal relevance | 0.281 | 0.138 | 0.234 |
| Progress | 0.269 | 0.241 | 0.244 |
| Information sufficiency | 0.353 | 0.553 | 0.225 |
| Logical consistency | 0.203 | 0.225 | 0.259 |

Information sufficiency has the largest cross-rater disagreement. Treating the template's sufficiency score as a calibrated continuous target would mask disagreement over which facts an agent still needs.

| Scenario | Rater strategy equality | Rater tool-set exact | Terra / silver strategy | Luna / silver strategy |
| --- | ---: | ---: | ---: | ---: |
| Authentication | 8/8 | 4/8 | 0/8 | 0/8 |
| Failed lookup | 8/8 | 8/8 | 8/8 | 8/8 |
| Profile | 6/8 | 8/8 | 8/8 | 6/8 |
| Verified | 3/8 | 0/8 | 0/8 | 4/8 |

On all eight authentication states, both raters selected GATHER to obtain identity evidence. The template assigns REPLAN because the previous action retrieved an irrelevant catalogue. This exposes an ambiguity between diagnosing the earlier maneuver and choosing the next action. Both raters consistently selected RETRY after failed lookups. On the verified cases the tool sets did not coincide exactly in any state. In one case both raters chose GATHER because the order details and consent were visible but the replacement item identifiers were missing. One also selected a general catalogue lookup. The [machine-readable report](../testing/bench/results/retail-audit.json) includes all subgroup confusion matrices.

## Reproduce or compare a checkpoint

Run from the project root after restoring the data. The reporting command needs no network, credentials or model inference.

```sh
python data/tau-retail/audit.py freeze
python data/tau-retail/audit_report.py --output outputs/audit/label-agreement.json
python data/tau-retail/audit_report.py \
  --model harrier-270m outputs/harrier-270m/test/predictions.jsonl \
  --output outputs/audit/checkpoint-agreement.json
```

Pass `--model NAME FILE` multiple times for a shared comparison. Use the actual path of each checkpoint's per-state test decisions. The program joins on the frozen public IDs, requires all 32 without duplicates and uses only the selected strategy, selected tool and predicted aspect scores. The chosen single tool is compared to the rater's useful-tool set. Membership, exact set agreement and Jaccard measure different things when several tools are acceptable. NO_TOOL maps to an empty set. No-feedback gating remains separate from this decision comparison. An optional aspect vector may be absent on non-neural baselines; output then records zero aspect support. The raw input's stored gold labels and gold-strategy rankings are not used as predictions.

The generative stages can be repeated with `python data/tau-retail/audit.py terra` and `python data/tau-retail/audit.py luna`. Each stage smoke-tests then resumes its already validated rows. The released ratings preserve the exact observations from the audit. New inference can yield different opinions. The constructed and independent labels should be reported side by side for each trained model. A higher agreement rate with either rater alone does not establish a causal benefit from feedback.
