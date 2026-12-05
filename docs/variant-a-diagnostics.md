# What the first 3,600 episodes measure

The [audit](../scripts/variant_a_diagnostics.py) opened the sealed eighth-block archive read-only, checked its digest, matched every scheduled combination to one receipt, checked all 3,600 receipt hashes and regraded all 6,844 observed turns. Every result matched the original receipt and SQLite index. All 653 actor stops count as failures. The 653 later attempts are excluded.

Run `.venv/bin/python -m scripts.variant_a_diagnostics` with the private archive in its original location or pass `--archive PATH`. It prints aggregate JSON including actor by harness, matched transitions, task families and component checks. The [frozen grader](../testing/bench/v2_grader.py), task texts and original outcomes are unchanged.

## Main observation

The registered comparison was Native with Qwen3 14B, Harrier against silence. Strict success rose from 5 to 8 of 80, with five gains and two losses. The estimate is +3.75 percentage points. Its 95% family bootstrap interval runs from −2.5 to +12.5 points under the [registered protocol](variant-a-protocol.md). This leaves the direction uncertain. Reusing the same 80 scenarios across actors, harnesses and conditions creates dependent observations. All pooled figures below are descriptive.

| Both turns, out of 1,200 per column | Silence | Harrier 0.6B | Qwen3 8B |
| --- | ---: | ---: | ---: |
| Normal completion | 986 | 980 | 981 |
| Strict success | 279 (23.25%) | 287 (23.92%) | 308 (25.67%) |
| Strict gains / losses against matched silence | | 57 / 49 | 70 / 41 |
| Strict with four extra verb forms | 337 | 355 | 369 |
| Ignore only the value check on action | 458 | 485 | 495 |
| Workspace state check | 784 | 796 | 789 |
| Ordered writes check | 804 | 813 | 803 |
| Required evidence check | 650 | 643 | 658 |
| Only evidence failed | 113 | 128 | 116 |
| At least one visible hint, including stopped episodes | 0 | 1,047 | 1,150 |

Each component row requires two normally completed turns that pass the named check. Some cases have no required read or write. The grader stores independent tests for draft content and repaired code. Passing workspace state alone therefore cannot establish task success. Advice delivery depends on the trajectory. Comparing only episodes that received advice would introduce selection bias.

## Where the differences occur

Each triplet is silence / Harrier / Qwen3 8B. Gains and losses pair the same actor, harness and case with its silent control. A gain means that only the advised arm succeeded. Each case has one observation per condition, so random variation can also produce these changes.

| Actor, 240 per arm | Strict | Ignore action value | Harrier gains / losses | 8B gains / losses |
| --- | --- | --- | --- | --- |
| Qwen3 14B | 19 / 28 / 38 | 28 / 42 / 49 | 19 / 10 | 26 / 7 |
| Qwen3 32B | 39 / 38 / 45 | 52 / 61 / 65 | 11 / 12 | 19 / 13 |
| DeepSeek V4.1 Flash | 62 / 68 / 70 | 116 / 119 / 119 | 11 / 5 | 12 / 4 |
| GPT-6 Luna | 79 / 76 / 79 | 123 / 122 / 120 | 14 / 17 | 10 / 10 |
| Claude Haiku 5.5 | 80 / 77 / 76 | 139 / 141 / 142 | 2 / 5 | 3 / 7 |

| Harness, 400 per arm | Strict | Ignore action value | Harrier gains / losses | 8B gains / losses |
| --- | --- | --- | --- | --- |
| Native | 96 / 102 / 110 | 155 / 159 / 172 | 23 / 17 | 28 / 14 |
| LangGraph | 95 / 103 / 105 | 157 / 175 / 169 | 22 / 14 | 23 / 13 |
| Codex CLI | 88 / 82 / 93 | 146 / 151 / 154 | 12 / 18 | 19 / 14 |

| Family, 120 per arm | Strict | Ignore action value | State | Ordered writes | Evidence |
| --- | --- | --- | --- | --- | --- |
| Calendar book | 2/2/2 | 12/13/10 | 24/23/22 | 24/23/22 | 53/52/51 |
| Calendar reschedule | 0/1/0 | 35/35/37 | 74/70/70 | 94/87/84 | 64/66/66 |
| Code repair | 76/70/79 | 76/70/79 | 80/84/85 | 80/84/85 | 83/75/85 |
| Draft revise | 1/2/2 | 1/2/2 | 96/92/100 | 96/92/100 | 22/25/23 |
| Handoff | 0/0/1 | 0/0/1 | 3/7/2 | 3/7/2 | 39/30/29 |
| Invoice audit | 88/97/101 | 88/97/101 | 100/108/110 | 100/108/110 | 97/105/107 |
| Service amend | 6/5/6 | 71/72/70 | 85/85/84 | 85/85/84 | 85/80/83 |
| Service book | 16/11/11 | 85/97/89 | 97/102/98 | 97/102/98 | 105/106/101 |
| Source search | 3/2/1 | 3/2/1 | 113/110/102 | 113/110/102 | 10/5/3 |
| Stock reconcile | 87/97/105 | 87/97/105 | 112/115/116 | 112/115/116 | 92/99/110 |

Invoice and stock together explain +31 of the net +29 strict successes with 8B and +19 of Harrier's net +8. Across the other eight families the changes are −2 and −11 respectively. The stronger aggregate result with 8B gives a reason to investigate arithmetic and evidence selection. A universal improvement across workloads remains unsupported.

## Three distinct sources of low scores

**Action vocabulary.** The prompts name the field but leave the allowed values implicit. In 564 completed episodes the only failed check across both turns was `fact_action`, affecting 757 turn values. Among those mismatches, the model wrote `replace` for `replaced` 95 times, `book` or `reserve` for `booked` 128 times and `move` for `moved` 61 times. Accepting just those four verb forms while retaining every other check adds 187 episodes. In Haiku / Codex CLI / Harrier / calendar-reschedule-01 the agent found the slot and moved the correct event. It reported `find_slot` and `move`. These describe the requested operations but leave outcome status less explicit. The narrow verb diagnostic still fails this example on turn one.

Ignoring `fact_action` altogether keeps field presence, other facts, evidence, state, write order, draft and code checks. This exploratory bound also admits questionable answers. Across those same mismatches, 100 quote responses and 94 unavailable responses had a JSON null action. Seven responses said `book` when the expected result was unavailable. Treat both scoring variants as sensitivity checks chosen after inspection. A future semantic audit should blind reviewers to actor and condition, use a fixed rubric, include likely false positives and report disagreement.

**Evidence policy.** In source search, 198 additional episodes meet every other check and have all required observations available by the second answer when earlier reads count. This would change that family from 3/2/1 to 67/71/66. The catalogue is immutable. In Haiku / Codex CLI / Harrier / source-search-01, the agent searched on turn one, opened the applicable night bulletin on turn two and gave its exact value, URL, passage and quote. The grader requires a new search on turn two. In draft revision, 131 episodes failed only evidence. For example, the same configuration revised the correct draft in draft-revise-01 without calling `desk_drafts` on turn two. Reads of mutable objects need their own freshness policy.

**Actual execution failures.** The [calendar tool](../src/tcin_harness/workbench.py) creates an event only with the empty ID. Its description omits that convention. In 509 of the 720 calendar-book and handoff episodes, including stops, at least one call supplied a nonempty ID absent from the final calendar and received an invalid-slot-or-event error. Calendar IDs cannot be deleted in this simulator. This count tracks attempted calls at episode level, including later recoveries. In Haiku / Codex CLI / Harrier / calendar-book-01 two such attempts left the calendar unchanged. The state check correctly failed. In Luna / Codex CLI / Harrier / invoice-audit-04, the agent selected the correct rows but returned 63 instead of 54 and 197 instead of 205. Relaxing action wording would fix neither example.

## Decision for the extension

Keep the same 80 cases and strict contracts across all 144 combinations. Publish component counts, gains, losses and the two labelled sensitivity checks for each condition. Preserve collection dates, inference hardware and provider epochs. In particular, four-billion-parameter observations have a later collection date than the original controls. The old DeepSeek block on Baidu merits a separate sensitivity cut. Mark the added hypotheses as exploratory. Avoid tuning the advisor on this panel.

A useful future challenge would vary what the actor can know. For example, prepare 12 separate synthetic cases, three each with an explicit action enum, a documented empty creation ID, reusable immutable evidence, and a mandatory fresh read after a simulated change. Pair each with a matched control prompt and change one factor at a time. Require exact final state, identify unsupported action claims, and test both compliant and near-miss traces with a deterministic solver before collecting data. Use only in-memory fixtures. Keep that panel separate because it targets issues observed here. Adding more variants of the existing templates to the primary table would leave the ambiguous contracts intact and make actor comparisons harder.
