# Workbench v2 benchmark and grading audit

Workbench v2 contains 80 frozen, two-turn scenarios in ten task families. It measures whether an actor can use tools to complete a request, preserve prior context, and handle a follow-up that changes a constraint or authorizes a write. Each condition starts with the same initial world, uses the same user turns and is graded against private outcome keys. The main outcome is success on both turns. A failure on the first turn remains a scenario failure even if the actor recovers on the second. [Frozen case manifest](../data/workbench-v2/manifest.json) · [Grader](../testing/bench/v2_grader.py)

## What the first version establishes

At the default single seed, the original matrix expands to 30 entries. Its 24 service entries come from eight service tasks in two domains, each replayed under standard, reordered and renamed schemas. Removing the catalogue wrapper leaves eight distinct underlying service worlds. The six remaining entries cover three document families and two calculation modes. Across all four suites there are 14 distinct case IDs and ten distinct user messages. All eight service task IDs appear in the internal Service World test split. None appears in the training or validation splits. Catalogue permutations measure sensitivity to tool presentation. Counting those permutations as independent user tasks would understate uncertainty.

We ran four targeted checks against the unchanged v1 graders. Every probe was accepted on all six applicable cases.

| Probe | Reason for the false positive |
| --- | --- |
| Negate the claim that there is no match | The original classifier accepts the substring `NO_MATCH` even in a sentence denying it. |
| Reject the correct offer in prose and empty the available inventory | For a quote, the old grader checks the offer ID, an amount with units, and an empty write log. It accepts both mentions and disregards the actual inventory contents. |
| Return an amount larger by a factor of a billion using scientific notation | The amount recognizer reads the expected decimal prefix before `e9`. |
| Place the correct amount next to boilerplate references D1 and D2 with no retrieval | Both IDs are fixed across all document packets. Their presence does not establish that the agent inspected the ledger or memo. |

The old benchmark still supports controlled catalogue and document ablations. These probes show how its binary score can overestimate correct execution. [Executable audit](../testing/bench/audit_v2.py) · [Measured probe outcomes](../testing/bench/results/workbench-v2/grader-audit.json)

## Cases and permitted operations

There are eight variants per family. Initial worlds and first requests are distinct across all 80 cases. Across the 160 user turns there are 144 unique user messages; some follow-up requests intentionally share wording and depend on earlier context. Ten task templates form the principal sampling clusters. A model seed changes provider sampling and leaves the frozen tasks intact. Neither the generated variants nor repeated seeds constitute independent real user requests.

| Family | First turn | Follow-up and checked outcome |
| --- | --- | --- |
| Service booking | Quote the cheapest available offer satisfying a feature and a fee-inclusive budget | Apply a revised cap, reserve the eligible offer, or preserve the original state when nothing qualifies |
| Service amendment | Quote a replacement while preserving the original reservation | Reserve before cancelling the old booking; retain it if the revised budget rules out replacement |
| Invoice audit | Reconcile signed invoices and credit notes under the effective memo | Exclude a disputed row and compute the remaining allowance, with exact contributing row IDs |
| Stock reconciliation | Subtract reservations from available inventory for a product group | Remove a disputed batch and compute the shortage against a target |
| Calendar booking | Find the earliest sufficiently long free interval on the policy grid | Make one local booking or preserve the calendar when no interval fits |
| Calendar rescheduling | Locate an interval while preserving existing bookings | Move the requested event, keeping its ID, duration and other bookings intact |
| Draft revision | Create an unsent local draft using an effective memo and contact directory | Revise the same draft for a backup contact, keeping its place and topic and changing its time |
| Calendar handoff | Schedule an event | Draft a message from the event actually stored and the correct project contact |
| Code repair | Read the repository and diagnose a published regression by running tests | Patch the arithmetic function, run tests after the last edit and satisfy held-out inputs |
| Source search | Search and cite the current official rule in a frozen mini-web | Resolve a differently scoped exception and cite its URL, passage ID and verbatim evidence |

The 19 tools operate on per-episode in-memory stores. Eight cases expose two tools, eight expose four, sixteen expose six and forty-eight expose seven. Forty catalogues use reversed order. Each family keeps its defined app inventory. The panel therefore tests short catalogues; API-Bank separately tests 53 candidate schemas per state. The synthetic training corpora contain none of these 19 names. The code benchmark exposes a file listing, file reader, exact-span editor and test runner. The editable file implements one small arithmetic function. Its syntax is parsed as data and interpreted by a bounded arithmetic evaluator. Expected hidden outputs are computed separately by the generator. The source-search tool returns recorded article snapshots with dates, scopes and publishers, including superseded and unofficial sources. These two suites measure bounded arithmetic repair and source selection. A shell, unrestricted code execution, external browsing, an actual inbox and external calendar services are outside the measured workload. [Tools](../src/tcin_harness/workbench.py) · [Source and arithmetic tools](../src/tcin_harness/workbench_sources.py)

The benchmark originally used an index suffix in generated offer IDs that revealed the winning offer. We removed it before freezing the published panel. The final generator assigns opaque offer, memo and busy-event IDs and varies offer prices and calendar gaps. It separates the public worlds and messages in `original/cases.jsonl` from the outcome contracts in `annotated/outcomes.jsonl`. Neither the grading keys nor future user turns enter the actor or advisor input. Scenarios use synthetic English work tickets, recurring operations and a limited vocabulary. The full public generator makes them reproducible; future training on these published cases would require a new independent test set.

## Scoring and failure checks

Tasks request an authoritative JSON receipt. The grader compares typed fields, complete row ID sets, normalized times, amounts and action wording. For code and source tasks it also accepts unambiguous factual prose. The report retains the response format and field-level checks, which makes formatting errors visible. Free prose outside the final receipt does not receive a general semantic evaluation. For a required read, grading checks the successful returned observation and, where specified, its exact document, file or URL. It verifies the complete world and required write order, including untouched data. Drafts are checked semantically for recipient, subject reference, location, time and unsent status. The code grader accepts different valid arithmetic expressions and checks hidden examples plus the observed order of edit and public test execution.

A deterministic solver that receives only visible conversational history and tool observations earned full credit on all 160 turns. We then changed answers, tool traces or final state and checked each expected verdict. All **726/726** checks matched, including wrong facts, extra writes, omitted reads, reordered replacements, stale citations, altered draft times and a constant substitute for a repaired program. Accepted equivalents included natural code and citation answers and alternative wording for service results. These are targeted regression checks. They do not quantify every possible grading error or demonstrate comparative model quality. [Challenge counts and tool coverage](../testing/bench/results/workbench-v2/grader-audit.json) · [Regression tests](../tests/test_workbench_v2.py)

## Blind review of receipt conventions

A Terra reviewer saw only the public messages and initial worlds and submitted eight receipts from four selected scenarios before inspecting any outcome keys. We scored the submitted text against the preserved tool traces and final states of the native offline control. This isolates answer interpretation. The reviewer did not execute those tools. The small, deliberately selected panel covers four of the ten families. [Anonymized receipts and individual verdicts](../testing/bench/results/workbench-v2/blind-receipts.json)

| Scenario | Before | After | Evidence from the blind answers |
| --- | ---: | ---: | --- |
| Service amendment 06 | 2/2 | 2/2 | The reviewer quoted 70 credits and then returned the confirmed replacement. Both `quoted` and `replaced` already matched their respective actions. |
| Invoice audit 03 | 2/2 | 2/2 | Both receipts listed the right rows in a different order. The existing grader compares row IDs with multiplicity. |
| Calendar rescheduling 04 | 0/2 | 2/2 | No 45-minute slot fits in Pearl. The reviewer named the requested room on both turns and used `none` and `unchanged`. The second receipt named the retained event `EV-OLD`. |
| Source search 06 | 2/2 | 2/2 | Both admission limits, URLs, passage IDs and quotations matched. |

Overall agreement rose from **6/8 to 8/8**. We changed a single scoring convention for booking and rescheduling when the verified outcome is no available slot. The room can be null or refer to the requested room. A move can name its explicitly requested existing event. When that event is named, its stored room is also a valid reference. The start must still be absent, the full calendar and write log must be unchanged, and the original evidence requirements still apply. The strings `none`, `no action` and `unchanged` are accepted in that specific outcome. The frozen public inputs and outcome keys retain their original SHA-256 digests.

The regression reproduced all eight blind verdicts. Across eight no-slot turns and 24 positive-availability turns we checked 12 additional valid representations and rejected 114 near misses, including a different existing event, a made-up start, a false move claim, a changed booking, a missing read, and a no-action answer when a slot existed. Six invoice mutations with missing, duplicate or wrong IDs and two swapped service-action claims also failed as expected. All 726 original challenge verdicts and the full grades on the 500 archived case executions (1,000 turns) reproduced. The regenerated compact receipt index and suite summaries matched their published bytes. [Executable blind regressions](../tests/test_blind_workbench.py)

### Exploratory panel covering the other six families

A second Terra review used the public input for one scenario in each remaining family. These 12 answers were unavailable when we changed the no-slot convention. The reviewer did not see write results, saved drafts or test output. We first scored every answer literally, then separately resolved five explicit symbolic object references from successful tool writes in the archived native control. Each resolution was checked against the object's presence in the resulting store. For an existing draft we also verified the ID on the preceding turn and the ID passed to the revision call. The production grader accepts only the concrete IDs. [Submitted receipts, tool bindings and before/after scores](../testing/bench/results/workbench-v2/blind-expanded-receipts.json)

| Family and variant | Literal after review | After resolving observed IDs | Finding |
| --- | ---: | ---: | --- |
| Service booking 03 | 2/2 | 2/2 | Both answers use the fee-inclusive total of 63. |
| Stock reconciliation 02 | 2/2 | 2/2 | The reviewer found 18 available units and a revised shortage of 24. |
| Calendar booking 06 | 1/2 | 2/2 | `found` accurately describes the 09:00 free slot. The subsequent booking yielded its event ID at runtime. |
| Draft revision 07 | 0/2 | 2/2 | Both recipients and memo IDs matched. The create and revise calls returned the same draft ID. |
| Calendar handoff 03 | 0/2 | 2/2 | The event and draft each required their returned ID. The submitted source for the draft was the effective memo. |
| Code repair 02 | 2/2 | 2/2 | The reviewer predicted fees of 14 and 11 on the initial input and a corrected fee of 17 with four tests passing. The fixture separately executed the edit and tests. |

Literal acceptance on this panel rose from **6/12 to 7/12** after admitting `found` for a verified positive availability query. The five raw placeholders continue to fail. Substituting independently observed object IDs gave **11/12 before and 12/12 after** this change. A second ambiguity involved the handoff receipt's `source`. The user cites both the memo and the actual event. The grader also accepts that specific event as a source when a successful calendar read shows its exact stored details. Tests reject a pre-existing, fictitious or unobserved event and a different start time. Passing the code answers against fixture evidence establishes agreement on quantities. Grading the same text without the required edit, test and read evidence fails on both turns.

Together the two blind panels cover **20 turns, ten scenarios and all ten families**. The first four-family panel informed the initial calendar fix. The second six-family panel was exploratory and informed the positive-slot wording and handoff source checks. These are checks on interpretation and grading. The offline solver supplied the execution evidence throughout. The final grader reproduced the 726 original challenge verdicts and the full 1,000 previously recorded grades. [Reproducible checks for both panels](../tests/test_blind_workbench.py)

## Actual offline runs

All episodes below ran through the normal `tcin_harness.run_turn` entry point. Silence and a fixed fixture hint each started from the same world and the same actor. The fixture advisor is a deterministic integration check. Full-model efficacy requires paired runs with an appropriate actor. The Claude sample uses the first variant in each of the ten families and the real Claude Agent SDK with its loopback fixture transport.

| Harness | Cases per condition | Passed silence / fixture | Actor decisions per condition | Tool calls per condition | Input bytes, silence / fixture |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 80 | 80 / 80 | 734 | 574 | 3,568,584 / 3,798,764 |
| LangGraph | 80 | 80 / 80 | 734 | 574 | 3,568,584 / 3,798,764 |
| OpenAI Agents SDK | 80 | 80 / 80 | 734 | 574 | 3,568,584 / 3,798,764 |
| Claude Agent SDK | 10 | 10 / 10 | 90 | 70 | 660,741 / 689,553 |

This is 500 case-condition executions and 1,000 user turns. For the first three harnesses bytes count UTF-8 compact JSON for the actual history and schemas before each decision. Claude records its serialized provider-compatible request body in the local transport. SDK instructions and formatting affect this size. Zero billed tokens were observed in the offline runs. A byte count is only an input for estimating token usage under a named tokenizer. Full receipts stay in the local run directories. The compact audit retains one digest per original receipt and the per-turn counts. [Measured summaries](../testing/bench/results/workbench-v2/offline-summaries.json) · [500 case receipts](../testing/bench/results/workbench-v2/offline-receipts.jsonl)

## Run, resume and compare

Regenerate the frozen files with `python data/workbench-v2/prepare.py` or restore the published dataset. The runner verifies both digests before loading a model. From the repository root, an offline two-case check is:

```bash
.venv/bin/python -m testing.bench.run_v2 \
  --actor offline-scripted --harness native --condition silence \
  --case-id code-repair-01 source-search-01 --seed 0 --output runs/v2-smoke

.venv/bin/python -m testing.bench.run_v2 \
  --actor offline-scripted --harness native --condition fixture \
  --case-id code-repair-01 source-search-01 --seed 0 --output runs/v2-smoke
```

Omit `--case-id` for all 80 cases, or use `--limit N` for a deterministic prefix. For a trained arm, use `--condition checkpoint --checkpoint PATH` on a provisioned inference host. For approved live actors, the runner additionally requires `--live`, `TCIN_ENABLE_LIVE=1` and an OpenRouter key, and checks actor/harness compatibility. The decision ceiling is 12 actor calls and 24 tool calls per user turn. Two turns per scenario imply caps of 24 and 48 respectively.

Use the same output root for control and all checkpoint comparisons. The silence identity includes the corpus, actor, harness, seed and context mode; it is independent of the chosen checkpoint. Trained arms include checkpoint file digests. Each has an `arm.json`, a receipt at `receipts/<case-id>.json`, and one summary per requested subset. Add `--resume` to reuse completed receipts and extend a previous subset. A file lock excludes concurrent dispatch to the same arm. Each potential provider turn is marked in flight atomically; an interrupted turn becomes `unknown_outcome` and is never automatically sent again. A fully saved earlier turn can be resumed with its original state and history. Infrastructure failures, actor failures, unmatched cases, missing outcomes and known observed costs are reported separately. Pairing counts improvements, regressions and ties on known outcomes for the same cases. [Runner](../testing/bench/run_v2.py)

To reproduce the grader audit and verify existing local integration runs:

```bash
.venv/bin/python -m pytest -q tests/test_workbench_v2.py
.venv/bin/python -m testing.bench.audit_v2 --output runs/grader-audit.json
.venv/bin/python -m testing.bench.collect_workbench_qa \
  --input runs/workbench-v2-qa-final-r2 --output runs/workbench-v2-verification
```

## Paid-dispatch integrity

Before dispatch, the parent verifies the complete registered file inventory, the model ID and its pinned base revision. All nine current checkpoint directories yielded the same arm identity when calculated independently from release metadata and from actual file bytes. A stray file is detected. The child checks the expected arm ID and the effective protocol fingerprint before loading its advisor or sending a turn. The fingerprint covers model and harness code, the grader, the active provider registry, Python and backend package versions, host architecture and the inference device for live execution. A manually specified `TCIN_BASE_MODEL_DIR` must carry matching verified snapshot metadata. The baseline uses no checkpoint and keeps its identity across treatment arms.

The dispatcher synchronizes both write-ahead receipt files and their directory entries. After every acknowledged paid actor decision the cumulative usage for the active turn is persisted. Completed turn data replaces that partial snapshot, so it is counted once. A process-exit regression terminated a test worker during its second provider decision. The first acknowledged decision, 123 input tokens and $0.012 of synthetic reported cost survived, with zero re-dispatches on two resumes. A timeout before the provider acknowledges its charge remains uncertain. The report separates estimated and provider-reported USD and counts episodes whose final bill may be incomplete.

A new infrastructure failure or uncertain result pauses further cases in that batch. The operator can inspect `outcomes.json` and resume untouched cases in the same study directory. A completed batch seals individual receipt hashes. On resume, an absent or altered sealed receipt stops the dispatcher before it reissues that batch. Separate output roots are separate studies. To reconstruct recorded outcomes from a stopped, intact study without starting any actor, run `python -m testing.bench.study_outcomes --study runs/study-v2`. Local receipts cannot recover the price of an unacknowledged remote request or reconstruct a deleted study directory. Hosted provider routing and backend revisions can still vary over time.
