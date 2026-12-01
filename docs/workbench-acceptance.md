# Trained acceptance on Workbench v2

A private Kaggle CPU notebook ran the normal native Workbench command on the first case from each of ten held-out families. Each arm received the same two sequential user messages. The treatment loaded Harrier 0.6B full. The offline actor followed its deterministic policy. The collector verified all prefixed histories and recalculated every grade from the recorded final state.

| Condition | Passed turns | Decisions | Tool calls | Advisor calls | Hints | Runtime (s) | Advisor (s) | Median local token estimate per decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| silence | 20/20 | 90 | 70 | 0 | 0 | 0.03 | 0.00 | 1150 |
| checkpoint | 20/20 | 90 | 70 | 70 | 48 | 257.56 | 257.52 | 1260 |

The model was selected by validation loss during the upstream training run. The linked measurements pin the corpus and trained components by SHA-256. Native prefix bytes count the compact JSON array of messages and exposed schemas at each decision. The o200k_base column counts that same serialization under a public tokenizer. Provider templates, response tokens and paid usage require a live run. Both arms recorded zero dollars in actor charges. Wall time sums completed turns and excludes initial model loading. Runtime acceptance on this scripted panel measures integration and overhead.

[Versioned Kaggle run](https://www.kaggle.com/code/denismuradyan/tcin-workbench-acceptance/versions/1) · [Executed notebook](../notebooks/executed/tcin-workbench-acceptance-v1.ipynb) · [Complete measurements](../testing/bench/results/workbench-v2/trained-acceptance.json)

After restoring the versioned raw output, run the collector to verify it locally.

```bash
.venv/bin/python scripts/collect_workbench_acceptance.py --version 1 --local-only
```
