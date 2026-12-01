# Workbench v2

An evaluation-only MIT dataset from the TCIN project. It contains 80 synthetic two-turn user scenarios. The eight variants in each of ten task families share the same workflow. The released paper datasets and TCIN training examples are separate from this panel. There are no participant records or third-party API credentials.

| Files | Use |
|---|---|
| original/cases.jsonl | Public user messages, initial state and inputs for local tools. The actor sees user messages, exposed schemas and observations it obtains by using tools. |
| annotated/outcomes.jsonl | Independent expected results and state checks for each turn. The grader alone reads this file. |
| manifest.json | Frozen ID order, family inventory, size and SHA-256 for both payloads. |
| prepare.py and sources.py | Deterministic generation of the two files, including the bounded source-search and repository tasks. No LLM labeler was used. |

The cases cover quotes, reservation changes, invoice auditing, stock reconciliation, scheduling, rescheduling, draft revision, a calendar-to-draft handoff, bounded code repair with tests, and source retrieval with conflicting or superseded information. The second message can change a constraint or depend on an earlier observation. State is private to each evaluated branch.

To reproduce the files run `python data/workbench-v2/prepare.py` from the repository root. To validate both checksums and exercise a single silent scenario locally use `python -m testing.bench.run_v2 --actor offline-scripted --harness native --condition silence --case-id code-repair-01 --output outputs/workbench-demo`. The repository supplies the isolated environment and grader. File edits, drafts, bookings and search results exist only in the simulated workspace.

[Project and benchmark runner](https://github.com/Denigmma/TCIN-harness-optimization) · [Kaggle dataset](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization)

