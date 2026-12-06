Variant A extension audit
=========================

The full panel passed the closure checks.
Recorded 11520 of 11520 planned episodes.
Qualified 21 of 21 new actor and harness combinations.
Regraded 21485 primary turns. Excluded 653 selected repeats.
Extension only, including probes, has 48311 physical request records, USD 11.955475705 confirmed and USD 2.676992 held.

The strict outcome requires both turns to pass. Actor stops count as failures. Pending outcomes have no score.
Pairs share the actor, harness and scenario. Intervals resample whole task families 2,000 times with seed 1701.
The original registered comparison retains its frozen panel. Expansion followed inspection of earlier outcomes.
Additional contrasts are exploratory and share controls. Partial intersections can differ in composition.
There are ten task families. Intervals are descriptive for exploratory comparisons, without multiplicity correction.
Provider and execution period can differ across arms. The same 80 scenarios appear in multiple conditions.
Same-route sensitivity uses reported providers and tags of delivered decisions only. Costs include all physical attempts.
Token counts cover reported ledger fields only. Cell spending covers terminal cases. Ledger totals include unfinished work.
The full expanded panel shares 8 consecutive complete blocks.

Physical requests by collection group
-------------------------------------

| Group | Requests | Confirmed USD | Held USD |
|---|---:|---:|---:|
| extension_qualification | 137 | 0.013790484 | 0.08465408 |
| new_4b | 6436 | 1.360786768 | 0.62311424 |
| new_claude | 7823 | 1.55178595 | 0.421888 |
| new_legacy | 19110 | 4.063580752 | 1.46965504 |
| old_4b | 6415 | 2.34109571 | 0.06711296 |
| old_claude | 8390 | 2.624436041 | 0.01056768 |
| original | 19594 | 7.001791227504 | 4.123661984 |
| original_qualification | 73 | 0.01127904156 | 0.00528384 |
| selected_repeats | 3263 | 1.412935792 | 0 |

Registered comparison
---------------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen/qwen3-14b / native / harrier-0.6b | 80 / 80 | 5 | 8 | 5 | 2 | 3.75 | -2.50 to 12.50 |

Original panel
--------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b | 1200 / 1200 | 279 | 287 | 57 | 49 | 0.67 | -1.75 to 3.25 |
| qwen3-8b | 1200 / 1200 | 279 | 308 | 70 | 41 | 2.42 | -0.67 to 6.00 |

Expanded available pairs
------------------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b | 2880 / 2880 | 552 | 559 | 105 | 98 | 0.24 | -0.69 to 1.22 |
| qwen3-4b | 2880 / 2880 | 552 | 551 | 103 | 104 | -0.03 | -0.83 to 0.80 |
| qwen3-8b | 2880 / 2880 | 552 | 587 | 123 | 88 | 1.22 | -0.28 to 3.09 |

Near AI returned repeated rate refusals during serial recovery. For GLM on calendar-book-07 we retained every delivered decision and routed the remaining requests to SiliconFlow. Both routes served the pinned FP8 revision. The CSV records all attempted routes and the subset that delivered model decisions separately.

| Delivered routes in this block | Episodes |
|---|---:|
| near-ai/fp8 | 2 |
| near-ai/fp8 + siliconflow/fp8 | 8 |
| siliconflow/fp8 | 6 |

Sensitivity excluding all 16 GLM cells for calendar-book-07
-----------------------------------------------------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b | 2876 / 2876 | 552 | 559 | 105 | 98 | 0.24 | -0.69 to 1.22 |
| qwen3-4b | 2876 / 2876 | 552 | 551 | 103 | 104 | -0.03 | -0.83 to 0.80 |
| qwen3-8b | 2876 / 2876 | 552 | 587 | 123 | 88 | 1.22 | -0.28 to 3.09 |

Consecutive blocks shared by the full panel
-------------------------------------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b | 2880 / 2880 | 552 | 559 | 105 | 98 | 0.24 | -0.69 to 1.22 |
| qwen3-4b | 2880 / 2880 | 552 | 551 | 103 | 104 | -0.03 | -0.83 to 0.80 |
| qwen3-8b | 2880 / 2880 | 552 | 587 | 123 | 88 | 1.22 | -0.28 to 3.09 |

Matched across all four arms
----------------------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b | 2880 / 2880 | 552 | 559 | 105 | 98 | 0.24 | -0.69 to 1.22 |
| qwen3-4b | 2880 / 2880 | 552 | 551 | 103 | 104 | -0.03 | -0.83 to 0.80 |
| qwen3-8b | 2880 / 2880 | 552 | 587 | 123 | 88 | 1.22 | -0.28 to 3.09 |

Direct comparisons on the four-arm intersection
------------------------------------------------

Changes use the second model as the reference. All three comparisons share the same observations.

| Contrast | Pairs | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|
| qwen3-8b vs harrier-0.6b | 2880 | 114 | 86 | 0.97 | -0.10 to 2.12 |
| qwen3-4b vs harrier-0.6b | 2880 | 101 | 109 | -0.28 | -1.32 to 0.62 |
| qwen3-4b vs qwen3-8b | 2880 | 91 | 127 | -1.25 | -2.78 to 0.10 |

Actor
-----

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| anthropic/claude-haiku-5.5 / harrier-0.6b | 320 / 320 | 105 | 101 | 2 | 6 | -1.25 | -3.12 to 0.00 |
| anthropic/claude-haiku-5.5 / qwen3-4b | 320 / 320 | 105 | 101 | 2 | 6 | -1.25 | -3.44 to 0.62 |
| anthropic/claude-haiku-5.5 / qwen3-8b | 320 / 320 | 105 | 101 | 4 | 8 | -1.25 | -3.12 to 0.00 |
| deepseek/deepseek-v4.1-flash / harrier-0.6b | 320 / 320 | 87 | 90 | 13 | 10 | 0.94 | 0.00 to 2.50 |
| deepseek/deepseek-v4.1-flash / qwen3-4b | 320 / 320 | 87 | 88 | 13 | 12 | 0.31 | -0.62 to 1.25 |
| deepseek/deepseek-v4.1-flash / qwen3-8b | 320 / 320 | 87 | 92 | 14 | 9 | 1.56 | -1.25 to 5.94 |
| google/gemma-4-26b-a4b-it / harrier-0.6b | 320 / 320 | 79 | 75 | 3 | 7 | -1.25 | -3.44 to 0.00 |
| google/gemma-4-26b-a4b-it / qwen3-4b | 320 / 320 | 79 | 78 | 5 | 6 | -0.31 | -0.94 to 0.00 |
| google/gemma-4-26b-a4b-it / qwen3-8b | 320 / 320 | 79 | 79 | 6 | 6 | 0.00 | -0.94 to 0.94 |
| meta-llama/llama-4-scout / harrier-0.6b | 320 / 320 | 9 | 15 | 11 | 5 | 1.88 | 0.00 to 5.00 |
| meta-llama/llama-4-scout / qwen3-4b | 320 / 320 | 9 | 14 | 8 | 3 | 1.56 | 0.00 to 3.44 |
| meta-llama/llama-4-scout / qwen3-8b | 320 / 320 | 9 | 14 | 9 | 4 | 1.56 | -0.62 to 4.69 |
| mistralai/ministral-14b-2512 / harrier-0.6b | 320 / 320 | 6 | 9 | 6 | 3 | 0.94 | 0.00 to 2.81 |
| mistralai/ministral-14b-2512 / qwen3-4b | 320 / 320 | 6 | 6 | 5 | 5 | 0.00 | -0.94 to 0.94 |
| mistralai/ministral-14b-2512 / qwen3-8b | 320 / 320 | 6 | 6 | 5 | 5 | 0.00 | -1.56 to 1.25 |
| openai/gpt-6-luna / harrier-0.6b | 320 / 320 | 106 | 103 | 17 | 20 | -0.94 | -4.38 to 1.88 |
| openai/gpt-6-luna / qwen3-4b | 320 / 320 | 106 | 106 | 14 | 14 | 0.00 | -2.50 to 2.81 |
| openai/gpt-6-luna / qwen3-8b | 320 / 320 | 106 | 105 | 12 | 13 | -0.31 | -2.81 to 2.50 |
| qwen/qwen3-14b / harrier-0.6b | 320 / 320 | 22 | 32 | 23 | 13 | 3.12 | -0.31 to 8.44 |
| qwen/qwen3-14b / qwen3-4b | 320 / 320 | 22 | 31 | 21 | 12 | 2.81 | 0.00 to 6.88 |
| qwen/qwen3-14b / qwen3-8b | 320 / 320 | 22 | 42 | 30 | 10 | 6.25 | 0.94 to 14.06 |
| qwen/qwen3-32b / harrier-0.6b | 320 / 320 | 45 | 46 | 17 | 16 | 0.31 | -3.44 to 4.69 |
| qwen/qwen3-32b / qwen3-4b | 320 / 320 | 45 | 39 | 18 | 24 | -1.88 | -9.06 to 3.12 |
| qwen/qwen3-32b / qwen3-8b | 320 / 320 | 45 | 60 | 29 | 14 | 4.69 | -0.62 to 10.94 |
| z-ai/glm-5.3-flash / harrier-0.6b | 320 / 320 | 93 | 88 | 13 | 18 | -1.56 | -3.44 to 0.31 |
| z-ai/glm-5.3-flash / qwen3-4b | 320 / 320 | 93 | 88 | 17 | 22 | -1.56 | -4.69 to 1.25 |
| z-ai/glm-5.3-flash / qwen3-8b | 320 / 320 | 93 | 88 | 14 | 19 | -1.56 | -4.06 to 0.94 |

Harness
-------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| claude-agent-sdk / harrier-0.6b | 720 / 720 | 132 | 131 | 21 | 22 | -0.14 | -1.11 to 0.97 |
| claude-agent-sdk / qwen3-4b | 720 / 720 | 132 | 126 | 16 | 22 | -0.83 | -2.08 to 0.42 |
| claude-agent-sdk / qwen3-8b | 720 / 720 | 132 | 138 | 24 | 18 | 0.83 | -0.97 to 2.78 |
| codex-cli / harrier-0.6b | 720 / 720 | 131 | 125 | 23 | 29 | -0.83 | -1.67 to 0.00 |
| codex-cli / qwen3-4b | 720 / 720 | 131 | 122 | 24 | 33 | -1.25 | -4.03 to 0.97 |
| codex-cli / qwen3-8b | 720 / 720 | 131 | 134 | 28 | 25 | 0.42 | -1.81 to 3.47 |
| langgraph / harrier-0.6b | 720 / 720 | 146 | 152 | 28 | 22 | 0.83 | -1.25 to 3.61 |
| langgraph / qwen3-4b | 720 / 720 | 146 | 153 | 31 | 24 | 0.97 | -0.42 to 2.64 |
| langgraph / qwen3-8b | 720 / 720 | 146 | 153 | 30 | 23 | 0.97 | -1.53 to 3.61 |
| native / harrier-0.6b | 720 / 720 | 143 | 151 | 33 | 25 | 1.11 | -0.69 to 3.19 |
| native / qwen3-4b | 720 / 720 | 143 | 150 | 32 | 25 | 0.97 | -0.69 to 2.64 |
| native / qwen3-8b | 720 / 720 | 143 | 162 | 41 | 22 | 2.64 | -0.28 to 5.56 |

Family
------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| calendar-book / harrier-0.6b | 288 / 288 | 3 | 3 | 2 | 2 | 0.00 | n/a |
| calendar-book / qwen3-4b | 288 / 288 | 3 | 2 | 2 | 3 | -0.35 | n/a |
| calendar-book / qwen3-8b | 288 / 288 | 3 | 2 | 1 | 2 | -0.35 | n/a |
| calendar-reschedule / harrier-0.6b | 288 / 288 | 1 | 1 | 1 | 1 | 0.00 | n/a |
| calendar-reschedule / qwen3-4b | 288 / 288 | 1 | 1 | 1 | 1 | 0.00 | n/a |
| calendar-reschedule / qwen3-8b | 288 / 288 | 1 | 2 | 2 | 1 | 0.35 | n/a |
| code-repair / harrier-0.6b | 288 / 288 | 146 | 145 | 17 | 18 | -0.35 | n/a |
| code-repair / qwen3-4b | 288 / 288 | 146 | 146 | 24 | 24 | 0.00 | n/a |
| code-repair / qwen3-8b | 288 / 288 | 146 | 155 | 30 | 21 | 3.12 | n/a |
| draft-revise / harrier-0.6b | 288 / 288 | 6 | 4 | 4 | 6 | -0.69 | n/a |
| draft-revise / qwen3-4b | 288 / 288 | 6 | 9 | 8 | 5 | 1.04 | n/a |
| draft-revise / qwen3-8b | 288 / 288 | 6 | 5 | 5 | 6 | -0.35 | n/a |
| handoff / harrier-0.6b | 288 / 288 | 0 | 0 | 0 | 0 | 0.00 | n/a |
| handoff / qwen3-4b | 288 / 288 | 0 | 0 | 0 | 0 | 0.00 | n/a |
| handoff / qwen3-8b | 288 / 288 | 0 | 1 | 1 | 0 | 0.35 | n/a |
| invoice-audit / harrier-0.6b | 288 / 288 | 180 | 186 | 34 | 28 | 2.08 | n/a |
| invoice-audit / qwen3-4b | 288 / 288 | 180 | 174 | 28 | 34 | -2.08 | n/a |
| invoice-audit / qwen3-8b | 288 / 288 | 180 | 190 | 28 | 18 | 3.47 | n/a |
| service-amend / harrier-0.6b | 288 / 288 | 9 | 7 | 7 | 9 | -0.69 | n/a |
| service-amend / qwen3-4b | 288 / 288 | 9 | 5 | 3 | 7 | -1.39 | n/a |
| service-amend / qwen3-8b | 288 / 288 | 9 | 6 | 4 | 7 | -1.04 | n/a |
| service-book / harrier-0.6b | 288 / 288 | 18 | 11 | 5 | 12 | -2.43 | n/a |
| service-book / qwen3-4b | 288 / 288 | 18 | 16 | 7 | 9 | -0.69 | n/a |
| service-book / qwen3-8b | 288 / 288 | 18 | 15 | 9 | 12 | -1.04 | n/a |
| source-search / harrier-0.6b | 288 / 288 | 14 | 17 | 13 | 10 | 1.04 | n/a |
| source-search / qwen3-4b | 288 / 288 | 14 | 15 | 9 | 8 | 0.35 | n/a |
| source-search / qwen3-8b | 288 / 288 | 14 | 12 | 7 | 9 | -0.69 | n/a |
| stock-reconcile / harrier-0.6b | 288 / 288 | 175 | 185 | 22 | 12 | 3.47 | n/a |
| stock-reconcile / qwen3-4b | 288 / 288 | 175 | 183 | 21 | 13 | 2.78 | n/a |
| stock-reconcile / qwen3-8b | 288 / 288 | 175 | 199 | 36 | 12 | 8.33 | n/a |

Actor Harness
-------------

| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| anthropic/claude-haiku-5.5 / claude-agent-sdk / harrier-0.6b | 80 / 80 | 25 | 24 | 0 | 1 | -1.25 | -3.75 to 0.00 |
| anthropic/claude-haiku-5.5 / claude-agent-sdk / qwen3-4b | 80 / 80 | 25 | 24 | 0 | 1 | -1.25 | -3.75 to 0.00 |
| anthropic/claude-haiku-5.5 / claude-agent-sdk / qwen3-8b | 80 / 80 | 25 | 25 | 1 | 1 | 0.00 | 0.00 to 0.00 |
| anthropic/claude-haiku-5.5 / codex-cli / harrier-0.6b | 80 / 80 | 24 | 25 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| anthropic/claude-haiku-5.5 / codex-cli / qwen3-4b | 80 / 80 | 24 | 24 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| anthropic/claude-haiku-5.5 / codex-cli / qwen3-8b | 80 / 80 | 24 | 24 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| anthropic/claude-haiku-5.5 / langgraph / harrier-0.6b | 80 / 80 | 27 | 27 | 1 | 1 | 0.00 | 0.00 to 0.00 |
| anthropic/claude-haiku-5.5 / langgraph / qwen3-4b | 80 / 80 | 27 | 26 | 1 | 2 | -1.25 | -3.75 to 0.00 |
| anthropic/claude-haiku-5.5 / langgraph / qwen3-8b | 80 / 80 | 27 | 26 | 2 | 3 | -1.25 | -7.50 to 3.75 |
| anthropic/claude-haiku-5.5 / native / harrier-0.6b | 80 / 80 | 29 | 25 | 0 | 4 | -5.00 | -12.50 to 0.00 |
| anthropic/claude-haiku-5.5 / native / qwen3-4b | 80 / 80 | 29 | 27 | 1 | 3 | -2.50 | -6.25 to 2.50 |
| anthropic/claude-haiku-5.5 / native / qwen3-8b | 80 / 80 | 29 | 26 | 1 | 4 | -3.75 | -7.50 to 0.00 |
| deepseek/deepseek-v4.1-flash / claude-agent-sdk / harrier-0.6b | 80 / 80 | 25 | 22 | 2 | 5 | -3.75 | -10.00 to 0.00 |
| deepseek/deepseek-v4.1-flash / claude-agent-sdk / qwen3-4b | 80 / 80 | 25 | 24 | 3 | 4 | -1.25 | -5.00 to 2.50 |
| deepseek/deepseek-v4.1-flash / claude-agent-sdk / qwen3-8b | 80 / 80 | 25 | 22 | 2 | 5 | -3.75 | -7.50 to 0.00 |
| deepseek/deepseek-v4.1-flash / codex-cli / harrier-0.6b | 80 / 80 | 21 | 20 | 2 | 3 | -1.25 | -3.75 to 0.00 |
| deepseek/deepseek-v4.1-flash / codex-cli / qwen3-4b | 80 / 80 | 21 | 19 | 3 | 5 | -2.50 | -8.75 to 2.50 |
| deepseek/deepseek-v4.1-flash / codex-cli / qwen3-8b | 80 / 80 | 21 | 24 | 3 | 0 | 3.75 | 0.00 to 11.25 |
| deepseek/deepseek-v4.1-flash / langgraph / harrier-0.6b | 80 / 80 | 22 | 24 | 3 | 1 | 2.50 | 0.00 to 6.25 |
| deepseek/deepseek-v4.1-flash / langgraph / qwen3-4b | 80 / 80 | 22 | 23 | 3 | 2 | 1.25 | 0.00 to 3.75 |
| deepseek/deepseek-v4.1-flash / langgraph / qwen3-8b | 80 / 80 | 22 | 20 | 2 | 4 | -2.50 | -6.25 to 0.00 |
| deepseek/deepseek-v4.1-flash / native / harrier-0.6b | 80 / 80 | 19 | 24 | 6 | 1 | 6.25 | 0.00 to 17.50 |
| deepseek/deepseek-v4.1-flash / native / qwen3-4b | 80 / 80 | 19 | 22 | 4 | 1 | 3.75 | 0.00 to 10.00 |
| deepseek/deepseek-v4.1-flash / native / qwen3-8b | 80 / 80 | 19 | 26 | 7 | 0 | 8.75 | 0.00 to 22.50 |
| google/gemma-4-26b-a4b-it / claude-agent-sdk / harrier-0.6b | 80 / 80 | 21 | 19 | 0 | 2 | -2.50 | -6.25 to 0.00 |
| google/gemma-4-26b-a4b-it / claude-agent-sdk / qwen3-4b | 80 / 80 | 21 | 18 | 0 | 3 | -3.75 | -11.25 to 0.00 |
| google/gemma-4-26b-a4b-it / claude-agent-sdk / qwen3-8b | 80 / 80 | 21 | 21 | 2 | 2 | 0.00 | 0.00 to 0.00 |
| google/gemma-4-26b-a4b-it / codex-cli / harrier-0.6b | 80 / 80 | 21 | 21 | 1 | 1 | 0.00 | 0.00 to 0.00 |
| google/gemma-4-26b-a4b-it / codex-cli / qwen3-4b | 80 / 80 | 21 | 20 | 0 | 1 | -1.25 | -3.75 to 0.00 |
| google/gemma-4-26b-a4b-it / codex-cli / qwen3-8b | 80 / 80 | 21 | 20 | 0 | 1 | -1.25 | -3.75 to 0.00 |
| google/gemma-4-26b-a4b-it / langgraph / harrier-0.6b | 80 / 80 | 19 | 17 | 0 | 2 | -2.50 | -6.25 to 0.00 |
| google/gemma-4-26b-a4b-it / langgraph / qwen3-4b | 80 / 80 | 19 | 20 | 2 | 1 | 1.25 | 0.00 to 3.75 |
| google/gemma-4-26b-a4b-it / langgraph / qwen3-8b | 80 / 80 | 19 | 18 | 1 | 2 | -1.25 | -3.75 to 0.00 |
| google/gemma-4-26b-a4b-it / native / harrier-0.6b | 80 / 80 | 18 | 18 | 2 | 2 | 0.00 | -5.00 to 7.50 |
| google/gemma-4-26b-a4b-it / native / qwen3-4b | 80 / 80 | 18 | 20 | 3 | 1 | 2.50 | -3.75 to 11.25 |
| google/gemma-4-26b-a4b-it / native / qwen3-8b | 80 / 80 | 18 | 20 | 3 | 1 | 2.50 | -3.75 to 11.25 |
| meta-llama/llama-4-scout / claude-agent-sdk / harrier-0.6b | 80 / 80 | 0 | 2 | 2 | 0 | 2.50 | 0.00 to 6.25 |
| meta-llama/llama-4-scout / claude-agent-sdk / qwen3-4b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| meta-llama/llama-4-scout / claude-agent-sdk / qwen3-8b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| meta-llama/llama-4-scout / codex-cli / harrier-0.6b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| meta-llama/llama-4-scout / codex-cli / qwen3-4b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| meta-llama/llama-4-scout / codex-cli / qwen3-8b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| meta-llama/llama-4-scout / langgraph / harrier-0.6b | 80 / 80 | 6 | 8 | 5 | 3 | 2.50 | 0.00 to 7.50 |
| meta-llama/llama-4-scout / langgraph / qwen3-4b | 80 / 80 | 6 | 10 | 7 | 3 | 5.00 | 0.00 to 11.25 |
| meta-llama/llama-4-scout / langgraph / qwen3-8b | 80 / 80 | 6 | 5 | 2 | 3 | -1.25 | -5.00 to 2.50 |
| meta-llama/llama-4-scout / native / harrier-0.6b | 80 / 80 | 3 | 5 | 4 | 2 | 2.50 | -2.50 to 11.25 |
| meta-llama/llama-4-scout / native / qwen3-4b | 80 / 80 | 3 | 4 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| meta-llama/llama-4-scout / native / qwen3-8b | 80 / 80 | 3 | 9 | 7 | 1 | 7.50 | 0.00 to 21.25 |
| mistralai/ministral-14b-2512 / claude-agent-sdk / harrier-0.6b | 80 / 80 | 0 | 1 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| mistralai/ministral-14b-2512 / claude-agent-sdk / qwen3-4b | 80 / 80 | 0 | 0 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| mistralai/ministral-14b-2512 / claude-agent-sdk / qwen3-8b | 80 / 80 | 0 | 1 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| mistralai/ministral-14b-2512 / codex-cli / harrier-0.6b | 80 / 80 | 5 | 5 | 3 | 3 | 0.00 | 0.00 to 0.00 |
| mistralai/ministral-14b-2512 / codex-cli / qwen3-4b | 80 / 80 | 5 | 5 | 4 | 4 | 0.00 | -3.75 to 3.75 |
| mistralai/ministral-14b-2512 / codex-cli / qwen3-8b | 80 / 80 | 5 | 1 | 1 | 5 | -5.00 | -12.50 to 0.00 |
| mistralai/ministral-14b-2512 / langgraph / harrier-0.6b | 80 / 80 | 1 | 1 | 0 | 0 | 0.00 | 0.00 to 0.00 |
| mistralai/ministral-14b-2512 / langgraph / qwen3-4b | 80 / 80 | 1 | 0 | 0 | 1 | -1.25 | -3.75 to 0.00 |
| mistralai/ministral-14b-2512 / langgraph / qwen3-8b | 80 / 80 | 1 | 3 | 2 | 0 | 2.50 | 0.00 to 7.50 |
| mistralai/ministral-14b-2512 / native / harrier-0.6b | 80 / 80 | 0 | 2 | 2 | 0 | 2.50 | 0.00 to 7.50 |
| mistralai/ministral-14b-2512 / native / qwen3-4b | 80 / 80 | 0 | 1 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| mistralai/ministral-14b-2512 / native / qwen3-8b | 80 / 80 | 0 | 1 | 1 | 0 | 1.25 | 0.00 to 3.75 |
| openai/gpt-6-luna / claude-agent-sdk / harrier-0.6b | 80 / 80 | 27 | 27 | 3 | 3 | 0.00 | -3.75 to 3.75 |
| openai/gpt-6-luna / claude-agent-sdk / qwen3-4b | 80 / 80 | 27 | 25 | 2 | 4 | -2.50 | -8.75 to 3.75 |
| openai/gpt-6-luna / claude-agent-sdk / qwen3-8b | 80 / 80 | 27 | 26 | 2 | 3 | -1.25 | -5.00 to 2.50 |
| openai/gpt-6-luna / codex-cli / harrier-0.6b | 80 / 80 | 22 | 18 | 2 | 6 | -5.00 | -11.25 to 0.00 |
| openai/gpt-6-luna / codex-cli / qwen3-4b | 80 / 80 | 22 | 23 | 4 | 3 | 1.25 | 0.00 to 3.75 |
| openai/gpt-6-luna / codex-cli / qwen3-8b | 80 / 80 | 22 | 20 | 3 | 5 | -2.50 | -7.50 to 2.50 |
| openai/gpt-6-luna / langgraph / harrier-0.6b | 80 / 80 | 28 | 27 | 5 | 6 | -1.25 | -11.25 to 6.25 |
| openai/gpt-6-luna / langgraph / qwen3-4b | 80 / 80 | 28 | 29 | 4 | 3 | 1.25 | 0.00 to 3.75 |
| openai/gpt-6-luna / langgraph / qwen3-8b | 80 / 80 | 28 | 29 | 4 | 3 | 1.25 | -6.25 to 8.75 |
| openai/gpt-6-luna / native / harrier-0.6b | 80 / 80 | 29 | 31 | 7 | 5 | 2.50 | -3.75 to 7.50 |
| openai/gpt-6-luna / native / qwen3-4b | 80 / 80 | 29 | 29 | 4 | 4 | 0.00 | -6.25 to 7.50 |
| openai/gpt-6-luna / native / qwen3-8b | 80 / 80 | 29 | 30 | 3 | 2 | 1.25 | -2.50 to 7.50 |
| qwen/qwen3-14b / claude-agent-sdk / harrier-0.6b | 80 / 80 | 3 | 4 | 4 | 3 | 1.25 | -2.50 to 5.00 |
| qwen/qwen3-14b / claude-agent-sdk / qwen3-4b | 80 / 80 | 3 | 8 | 7 | 2 | 6.25 | 0.00 to 15.00 |
| qwen/qwen3-14b / claude-agent-sdk / qwen3-8b | 80 / 80 | 3 | 4 | 4 | 3 | 1.25 | 0.00 to 3.75 |
| qwen/qwen3-14b / codex-cli / harrier-0.6b | 80 / 80 | 7 | 9 | 6 | 4 | 2.50 | -2.50 to 8.75 |
| qwen/qwen3-14b / codex-cli / qwen3-4b | 80 / 80 | 7 | 6 | 3 | 4 | -1.25 | -5.00 to 2.50 |
| qwen/qwen3-14b / codex-cli / qwen3-8b | 80 / 80 | 7 | 14 | 9 | 2 | 8.75 | 0.00 to 21.25 |
| qwen/qwen3-14b / langgraph / harrier-0.6b | 80 / 80 | 7 | 11 | 8 | 4 | 5.00 | 0.00 to 15.00 |
| qwen/qwen3-14b / langgraph / qwen3-4b | 80 / 80 | 7 | 8 | 4 | 3 | 1.25 | -2.50 to 5.00 |
| qwen/qwen3-14b / langgraph / qwen3-8b | 80 / 80 | 7 | 12 | 7 | 2 | 6.25 | 1.25 to 11.25 |
| qwen/qwen3-14b / native / harrier-0.6b | 80 / 80 | 5 | 8 | 5 | 2 | 3.75 | -2.50 to 12.50 |
| qwen/qwen3-14b / native / qwen3-4b | 80 / 80 | 5 | 9 | 7 | 3 | 5.00 | 0.00 to 10.00 |
| qwen/qwen3-14b / native / qwen3-8b | 80 / 80 | 5 | 12 | 10 | 3 | 8.75 | 0.00 to 22.50 |
| qwen/qwen3-32b / claude-agent-sdk / harrier-0.6b | 80 / 80 | 6 | 8 | 6 | 4 | 2.50 | 0.00 to 7.50 |
| qwen/qwen3-32b / claude-agent-sdk / qwen3-4b | 80 / 80 | 6 | 5 | 2 | 3 | -1.25 | -8.75 to 6.25 |
| qwen/qwen3-32b / claude-agent-sdk / qwen3-8b | 80 / 80 | 6 | 15 | 10 | 1 | 11.25 | 0.00 to 22.50 |
| qwen/qwen3-32b / codex-cli / harrier-0.6b | 80 / 80 | 14 | 10 | 1 | 5 | -5.00 | -8.75 to -1.25 |
| qwen/qwen3-32b / codex-cli / qwen3-4b | 80 / 80 | 14 | 10 | 3 | 7 | -5.00 | -16.25 to 2.50 |
| qwen/qwen3-32b / codex-cli / qwen3-8b | 80 / 80 | 14 | 11 | 4 | 7 | -3.75 | -11.25 to 2.50 |
| qwen/qwen3-32b / langgraph / harrier-0.6b | 80 / 80 | 11 | 14 | 5 | 2 | 3.75 | -1.25 to 10.00 |
| qwen/qwen3-32b / langgraph / qwen3-4b | 80 / 80 | 11 | 12 | 6 | 5 | 1.25 | -7.50 to 10.00 |
| qwen/qwen3-32b / langgraph / qwen3-8b | 80 / 80 | 11 | 18 | 8 | 1 | 8.75 | -1.25 to 20.00 |
| qwen/qwen3-32b / native / harrier-0.6b | 80 / 80 | 14 | 14 | 5 | 5 | 0.00 | -7.50 to 7.50 |
| qwen/qwen3-32b / native / qwen3-4b | 80 / 80 | 14 | 12 | 7 | 9 | -2.50 | -6.25 to 0.00 |
| qwen/qwen3-32b / native / qwen3-8b | 80 / 80 | 14 | 16 | 7 | 5 | 2.50 | -2.50 to 8.75 |
| z-ai/glm-5.3-flash / claude-agent-sdk / harrier-0.6b | 80 / 80 | 25 | 24 | 3 | 4 | -1.25 | -7.50 to 5.00 |
| z-ai/glm-5.3-flash / claude-agent-sdk / qwen3-4b | 80 / 80 | 25 | 22 | 2 | 5 | -3.75 | -11.25 to 2.50 |
| z-ai/glm-5.3-flash / claude-agent-sdk / qwen3-8b | 80 / 80 | 25 | 24 | 2 | 3 | -1.25 | -7.50 to 3.75 |
| z-ai/glm-5.3-flash / codex-cli / harrier-0.6b | 80 / 80 | 17 | 17 | 7 | 7 | 0.00 | -3.75 to 3.75 |
| z-ai/glm-5.3-flash / codex-cli / qwen3-4b | 80 / 80 | 17 | 15 | 7 | 9 | -2.50 | -10.00 to 5.00 |
| z-ai/glm-5.3-flash / codex-cli / qwen3-8b | 80 / 80 | 17 | 20 | 8 | 5 | 3.75 | -2.50 to 12.50 |
| z-ai/glm-5.3-flash / langgraph / harrier-0.6b | 80 / 80 | 25 | 23 | 1 | 3 | -2.50 | -8.75 to 2.50 |
| z-ai/glm-5.3-flash / langgraph / qwen3-4b | 80 / 80 | 25 | 25 | 4 | 4 | 0.00 | -7.50 to 7.50 |
| z-ai/glm-5.3-flash / langgraph / qwen3-8b | 80 / 80 | 25 | 22 | 2 | 5 | -3.75 | -11.25 to 2.50 |
| z-ai/glm-5.3-flash / native / harrier-0.6b | 80 / 80 | 26 | 24 | 2 | 4 | -2.50 | -8.75 to 2.50 |
| z-ai/glm-5.3-flash / native / qwen3-4b | 80 / 80 | 26 | 26 | 4 | 4 | 0.00 | -5.00 to 6.25 |
| z-ai/glm-5.3-flash / native / qwen3-8b | 80 / 80 | 26 | 22 | 2 | 6 | -5.00 | -15.00 to 3.75 |
