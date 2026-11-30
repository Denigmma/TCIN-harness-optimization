# Paired comparison of test decisions

Each row in the report compares the full Harrier 270M checkpoint with a named ablation, size or trained ensemble, on one source and one metric. The command reads previously saved predictions, their adjacent reports and the frozen data corpus. It runs on CPU without model inference.

```bash
.venv/bin/python -m testing.bench.compare_decisions \
  --reference "full270=$TCIN_FULL270_TEST/predictions.jsonl" \
  --compare "without_cf=$TCIN_NO_CF_TEST/predictions.jsonl" \
  --compare "harrier600=$TCIN_600_TEST/predictions.jsonl" \
  --data data --bootstrap 5000 --seed 42 --output outputs/paired-decisions
```

## Controlled comparisons between trained variants

The [matched ablation decision table](../testing/bench/results/paired-ablation/paired-decisions.md) uses the full 270M checkpoint trained with the same code as the four simplified variants. The table separates 444 constructed retail observations from 48 service states. Removing the strategy embedding increased retail joint accuracy by 20.72 percentage points and reduced service joint accuracy by 4.17 points. The 95% interval includes zero for the smaller service panel. Rebuild the complete reports, including the data checks and paired downstream outcomes, with `python scripts/study_reports.py --require-complete` in the workspace holding the verified artifacts. [Matched task outcomes](ablation-results.md)

Set the three directory variables to the actual **test** directories collected from Kaggle. Supply only available comparisons. Each directory needs its original `report.json`. Training notebooks record the checkpoint manifest in that report. The multi-checkpoint evaluation notebook records the member names in each report and the manifests in its shared `members.json`. Preserve that directory layout when collecting evaluation outputs.

The command validates each model against every expected test ID and the independently loaded gold strategy, positive tool set, source, family and available tool names. It checks the per-state metrics against the decisions and rankings and checks their means against the adjacent report. It compares both input corpus SHA-256 digests with the evaluator's recorded digests, accounting for Kaggle mount prefixes. Output JSON records the SHA-256 of each predictions file and report, plus the model revision and variant. To verify predictions against a separately recorded checksum, also pass `--sha256 full270=HEX_DIGEST` (repeat for other aliases). An unscored silence policy or a partial report cannot provide these three paired metrics.

## Quantities and intervals

- **Strategy accuracy** checks the stored selected strategy against the target.
- **Joint accuracy** requires the target strategy and membership of the selected tool in the positive tool set. The catalogue includes the no-tool option.
- **Gold-strategy tool MRR** uses the reciprocal rank of the first positive tool in the ranking conditional on the target strategy. The saved evaluator orders equal tool scores by tool name. The comparison reproduces that ordering.
- **W/T/L** gives state counts where the reference metric is greater, equal or lower. Equal scores contribute zero to the difference and remain in its denominator. The report compares decision heads before feedback gating. These quantities measure agreement with held-out labels.

Differences use reference minus comparison. Each source's point estimate is the average per-state difference. Bootstrap replicates sample original tasks with replacement within that source. Every draw carries all the corresponding states from both runs, then recomputes the state-weighted mean. The interval is the pair of 2.5th and 97.5th percentiles. A single task yields an undefined interval. Replicates use the same seed for corresponding metrics and configurations.

For retail, the corpus builder appends one observation line to the original goal. The cluster ID hashes the complete goal preceding that final line. The current test split has 111 goals, each with four observations. It comes from the project's held-out families of upstream retail training tasks. For Service World, removing the final `-sN` from a state ID recovers the simulator case. There are 48 states across eight held-out cases. Intervals for that source have few independent units. Model-size and ablation intervals are marginal, with no correction for multiple comparisons or variation across training seeds. Predictions from this test are reserved for reporting.

## Baseline integration smoke

The checked-in smoke report uses the real saved lexical and fixed baseline decisions. It exercises pairing, provenance validation, task grouping and tie counting. Its estimates describe only these two baselines. For example, both had zero retail joint accuracy, so the report records all 444 rows as ties, zero difference and a zero-width interval. [Smoke table](../testing/bench/results/paired-baseline-smoke/paired-decisions.md) · [Digests and results](../testing/bench/results/paired-baseline-smoke/paired-decisions.json)

```bash
.venv/bin/python -m testing.bench.compare_decisions --baseline-smoke \
  --reference lexical=outputs/baselines/test/lexical/predictions.jsonl \
  --compare fixed=outputs/baselines/test/fixed/predictions.jsonl \
  --output outputs/paired-baseline-smoke
```
