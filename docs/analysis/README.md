# Reproduce the Workbench analysis

Read the [Russian research report](REPORT.md) for definitions, caveats, paired examples and figures. The source is the [existing Kaggle dataset](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization), preferably version 10 or later. Extract the dataset itself into a separate directory. Keep `runs/traces.tcin` and `runs/advice.tcin` intact. They are standard ZIP files with a suffix that preserves the archives during Kaggle ingestion. The verifier opens `traces.tcin` directly and reads the SQLite index in read-only mode. It also accepts the earlier `traces.zip` filename and the expanded `runs/traces/` directory from version 9. It does not execute recorded commands, contact models, or require credentials.

From the [source repository](https://github.com/Denigmma/TCIN-harness-optimization), use Python 3.12 with the project installed and NumPy, pandas and Matplotlib available. The analysis used NumPy 2.5, pandas 3.1 and Matplotlib 3.11. Use a separate working copy of the repository for reproduction. The scripts regenerate tables and figures in that copy. Keep the published files separately for comparison. Run from the repository root. Set DATASET to the directory containing both workbench-v2 and runs.

```sh
python -m scripts.trace_audit.extract --dataset "$DATASET"
python -m scripts.trace_audit.repeats --dataset "$DATASET"
python -m scripts.trace_audit.packets
python -m scripts.trace_audit.pair_reader --check
python -m scripts.trace_audit.analysis
python -m scripts.trace_audit.mechanisms
python -m scripts.trace_audit.judges
python -m scripts.trace_audit.content --dataset "$DATASET"
python -m scripts.trace_audit.figures
python -m scripts.trace_audit.review_figure
python -m scripts.trace_audit.sensitivity_figure
```

The two dictionaries and independent comparison labels are checked-in inputs. The first paired reader has reproducible rules and card-specific decisions guarded by content digests. The second reader's individual labels remain fixed. Re-running the scripts verifies and aggregates the annotations without buying another judgment. Packets are ordered deterministically, using seed 9217 for selection and orientation. Treat generated strings and links in the archive as untrusted observations.

## Selection and joins

The raw panel is immutable. Every final row has the same actor, harness, case and assigned condition as its original. Use the completed retry where one exists (275 rows), even if it failed the rubric. Otherwise keep the original outcome. A stop counts as zero. Each condition has 2,880 observations. This policy was selected after collection and retry availability differs across conditions. The frozen comparison documents the single-attempt sensitivity. To rebuild that comparison separately, run the following commands.

```sh
TCIN_PANEL=frozen python -m scripts.trace_audit.extract --dataset "$DATASET"
TCIN_PANEL=frozen python -m scripts.trace_audit.analysis
TCIN_PANEL=frozen python -m scripts.trace_audit.mechanisms
```

The final artifacts are in tables, figures and annotations. The frozen reference is in frozen/tables. Local intermediates live in runs/analysis/final and runs/analysis respectively. With access to the original local research directory, omit --dataset. The scripts do not change the evidence. Database and receipt joins are documented in the dataset's runs/README.md.

| File | Unit and keys |
|---|---|
| tables/episode_metrics.csv | One selected episode per actor, harness, case_id and condition. Use replaced to choose the receipt and uid for analytical joins. |
| tables/turn_metrics.csv | One observed user turn, indexed by uid and turn. The bad column lists failed conditions. |
| tables/tool_metrics.csv | One visible tool event, indexed by uid, turn and ordinal. Step groups calls from a single actor decision. |
| tables/pair_metrics.csv | One advised episode and its matched baseline, joined by uid and baseline. |
| tables/repeat_metrics.csv | One selected diagnostic repeat, including unsuccessful attempts. Never concatenate this table to the main panel for inference. |
| annotations/review_index.csv | Masked pair ID, analytical episode IDs, side mapping and preferences. Empty second labels mean the pair was outside that reader's sample. |
| annotations/dictionary.csv | Two independent judgments per distinct expected and returned action string. Corresponds to action_ids in the episode table. |
| tables/effects.csv | Paired success differences, counts and changes in decision length. Intervals are reported for the whole panel and selected groups with multiple families. |
| tables/timing.csv | Standardized serial estimates, separate local predictor measurements, tail sensitivity and observed matched subsets. |

Strict, complete, state, ordered and evidence are binary. The component checks require two completed turns. Coverage is a fraction of required evidence and event obligations. It is not a minimal plan length. Missing ratios have a zero denominator. First_ok and second_ok treat an unreached turn as zero. Consensus changes only the action vocabulary. Operational combines world, order, draft and code checks while dropping receipt and mandatory read requirements. A matched write records type and key only. See the report for the other denominators and interpretation.

The figures are exported as PNG and PDF. Report text is a reviewed interpretation of the fixed release. Recompute the narrative if changing the panel or rubric.
