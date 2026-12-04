# Variant A collection record

Collection closed on 5 December 2026 at 01:32 Moscow time. The primary archive closed at 00:40. The original outcomes are frozen. This record covers data completeness and execution costs. Task quality analysis is a separate step.

## Primary panel

All 45 combinations contain the same 80 scenarios, with one observation per combination and scenario. Each harness has 1,200 episodes. Each controller condition has 1,200 episodes. Native, LangGraph and Codex CLI used the same actors, local Workbench tools and task definitions. The three conditions were silence, Harrier 0.6B TCIN and Qwen3-Embedding-8B TCIN.

| Actor | Primary episodes | Early stops | Fresh repeats | Repeats reaching normal completion |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 14B | 720 | 252 | 252 | 119 |
| Qwen3 32B | 720 | 175 | 175 | 90 |
| DeepSeek V4.1 Flash | 720 | 199 | 199 | 42 |
| GPT-6 Luna | 720 | 27 | 27 | 24 |
| Claude Haiku 5.5 | 720 | 0 | 0 | 0 |
| Total | 3,600 | 653 | 653 | 275 |

The primary receipts contain 6,844 observed turns. Early stops can end an episode after the first turn. The 653 repeats contain 1,071 more turns. A normal completion can still fail the task contract. Every primary early stop remains in the primary denominator. Repeats are conditional on an earlier stop. They must remain separate in the main paired comparison.

| Terminal outcome | Primary | Repeat |
| --- | ---: | ---: |
| Normal completion | 2,947 | 275 |
| Output limit | 544 | 323 |
| Other actor stop | 92 | 39 |
| Episode action budget exhausted | 17 | 16 |
| Outstanding infrastructure failures | 0 | 0 |

## Execution ledger

| Phase | Physical requests | Recorded cost in USD |
| --- | ---: | ---: |
| Qualification | 73 | 0.011279041560 |
| Primary episodes | 19,594 | 7.001791227504 |
| Separate repeats | 3,263 | 1.412935792000 |
| Total | 22,930 | 8.426006061064 |

The final key usage delta agreed with the ledger within USD 0.000001. The conservative reserve of USD 4.128945824 covers 93 historical attempts with incomplete individual billing evidence. These include 89 rate refusals, one price refusal, two undelivered responses and one delivered output-limit stop with conflicting usage. The reserve is an upper bound on additional exposure. It is excluded from the recorded cost column. No further requests are scheduled.

The maximum observed number of simultaneous ordinary reservations was 30. Blocks 3 through 8 delivered 2,700 outcomes in about 122 minutes, including interruptions. Earlier blocks used different scheduling and device configurations. Retain the block, provider, runtime and actual advisor source when comparing latency. See the [protocol amendments](variant-a-protocol.md), [device check](../local_inference/measurement.md) and [repeat rules](variant-a-retry-once.md).

## Checks and local files

The final code passed 548 offline tests. Five warnings concerned fork in multiprocess tests. Each primary archive was restored and verified against its SHA-256, ZIP checksums, database integrity, receipt index and independent grading. The separate repeat archive was restored and checked against the continuation ledger and all 653 original and repeated receipt hashes. No logical assignment has a second repeat.

Transformers 4.57.6 emitted a Mistral regex warning while loading the pinned Harrier tokenizer. The local Harrier config specifies Qwen3. The loaded pre-tokenizer matched the supplied tokenizer file. For both checkpoints, token IDs without special tokens matched the original tokenizer JSON on all 160 user messages. The tokenizer was unchanged throughout collection. This check covers user messages only.

The private file index is `runs/variant-a-v1-retry-once/paired-files.csv`. Resolve its paths from `runs/`. Each row has the primary receipt, its SHA-256, billing scope, terminal status and optional repeat fields. The primary outcome index is `runs/variant-a-v1/outcomes.sqlite3`. Full payment history, including the primary prefix, is in `runs/variant-a-v1-retry-once/billing.sqlite3`. Adding both ledgers would double-count primary spending. Raw trajectories, the local index, archives and account evidence remain outside Git.
