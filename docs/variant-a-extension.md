# Extending the Variant A panel

Prepared on 5 December 2026, after inspecting the first 3,600 outcomes. The extension was approved for all 80 cases on 5 December. It adds conditions to the same Workbench v2 panel. The [original registration](variant-a-protocol.md), its primary contrast and its closed archive remain the reference for confirmatory analysis. The added contrasts are exploratory. Collection date, provider, cache origin, hardware and concurrency may affect comparisons with historical controls.

[Original diagnostics](variant-a-diagnostics.md) · [4B weights and Metal checks](variant-a-4b.md) · [Claude Code configuration](claude-agent-sdk.md) · [Endpoint evidence](variant-a-extension-routes.md) · [Amendment](../configs/variant-a-extension.json)

Collection is closed. The [summary](variant-a-expanded-summary.md), [paired results](variant-a-expanded-results.md) and [operational measurements](variant-a-expanded-operations.md) supersede the forecast below. The execution instructions document the historical collection. The final admission guard restricts dispatch to the registered suffixes, which are now complete.

## Design

Every actor uses Native, LangGraph, Codex CLI and restricted Claude Code. Each pair uses silence, Harrier 0.6B, Qwen3 4B and Qwen3 8B. All 144 cells use the same 80 two-turn cases, eight original blocks, public tools, initial state and strict grader. The limits remain 12 actor decisions and 24 local tool calls per turn, 1,536 generated tokens per decision including reasoning. An actor stop is an observed failure. A technical hold stays unresolved. No selected repeat replaces an original outcome.

There are 11,520 primary observations in a complete panel. We retain all 3,600 existing observations. The remaining 7,920 are split into 2,800 for the five original actors and 5,120 for the four added actors. Each phase has eight blocks of ten cases spanning all ten families. Within a case the scheduler uses a reproducible hash ordering, prioritizing interrupted work and skipping temporarily occupied CLI slots. Live compatibility checks use separate synthetic inventory exercises. Their results stay outside task scores.

Retain the original 80 cases. The largest interpretability issues concern label vocabulary, evidence freshness and the undocumented empty ID needed to create an event. More instances of those templates would reproduce the ambiguity. Every combined export includes the same component scores and exploratory sensitivity checks for every arm. The four additional verb forms and action-value omission are sensitivity checks selected after seeing outcomes. Preserve strict success, all stops, both directions of paired changes and uncertainty clustered by family. Report provider-matched sensitivity for the ten earlier DeepSeek cases served by Baidu. Historical controls and the later 4B observations are time-separated. Expanded coverage does not create independent repetitions of the same tasks.

A future panel can isolate these ambiguities using the [proposed matched probes](variant-a-diagnostics.md). Twelve extra cases across all conditions alone would add 1,728 episodes, about 9,405 calls and $4.14 at the present task mix. Matched variants would cost more. This proposal excludes both new cases and another selected repeat.

## Forecast in USD

These rows are disjoint. Counts of requests are rounded independently. The first three harnesses are Native, LangGraph and Codex CLI.

| Increment | Episodes | Requests | Mean input / output tokens per call | USD |
|---|---:|---:|---:|---:|
| Original actors, first three harnesses, 4B | 1,200 | 6,563 | 3,249 / 361 | 3.1771 |
| Original actors, Claude Code, all four conditions | 1,600 | 8,676 | 2,096 / 355 | 3.1068 |
| Added actors, first three harnesses, silence and two original advisors | 2,880 | 15,675 | 3,198 / 359 | 7.1909 |
| Added actors, first three harnesses, 4B | 960 | 5,250 | 3,249 / 361 | 2.4403 |
| Added actors, Claude Code, all four conditions | 1,280 | 6,941 | 2,096 / 355 | 2.3514 |
| Separate qualification | 21 | 85 | 1,314 / 113 | 0.0154 |
| Total | 7,920 plus 21 checks | 43,191 | 2,810 / 358 | 18.2819 |

The aggregate projection is 121.35 million input and 15.45 million output tokens. Across overlapping subsets, all 4B episodes cost about $7.01 and all Claude Code episodes about $5.46. Each subset contains 2,880 observations. Their intersection contains 720 observations. The four added actors account for $11.98. The original actors account for $6.28. Both figures exclude qualification.

| Actor | Additional cases | Estimated ordinary requests | USD |
|---|---:|---:|---:|
| Qwen3 14B | 560 | 2,511 | 1.10 |
| Qwen3 32B | 560 | 2,979 | 1.05 |
| DeepSeek V4.1 Flash | 560 | 3,179 | 1.86 |
| GPT-6 Luna | 560 | 3,432 | 0.84 |
| Claude Haiku 5.5 | 560 | 3,141 | 1.44 |
| GLM 5.3 Flash | 1,280 | 6,967 | 2.88 |
| Gemma 4 26B A4B | 1,280 | 6,967 | 2.28 |
| Ministral 14B 2512 | 1,280 | 6,967 | 4.59 |
| Llama 4 Scout | 1,280 | 6,967 | 2.23 |

The [estimator](../scripts/variant_a_extension_budget.py) uses the first 19,594 ordinary physical attempts across 45 cells. It imputes missing usage at the same cell mean. It retains the corresponding source actor when available and otherwise averages all five. It averages the two original advised arms for 4B. Claude Code starts with the mean of Native and LangGraph traffic, then multiplies input by 160,190 / 138,868 from 106 matched decisions. The [replay](../testing/bench/claude_chat_replay.py) measures serialization with a proxy tokenizer. New actor lengths, stops and tool choices remain unknown. Qualification uses the observed 73 attempts across 18 previous checks. Prices use the pinned short-context rates and assume no cache discount. Billing uses actual receipts.

At equal Claude input volume the ordinary projection falls to $17.80. At twice the reference volume it rises to $20.84. A uniform 25% cost increase including qualification gives $22.85. These are planning scenarios. Longer trajectories, refusals, temporary reservations and route changes can stop collection early. A separate repeat at the first collection's repeat-to-ordinary cost ratio would add about $3.69. It is excluded.

The approved extension has its own $36 operating allowance and $40 hard ceiling. Both start after physical request 22,930 and include the transport probes. The historical key delta was $8.426005774. The ledger recorded $8.426006061064 plus $4.128945824 of reserved exposure. These amounts remain in lifetime and account checks. The scope guard and frozen prefix authenticate this one boundary across restarts.

## Live compatibility checks

Before ordinary collection we found that Claude replayed canonical function names from the earlier turn while advertising MCP names. Qwen reproduced the shorter name. The adapter now serializes earlier assistant calls with the advertised prefix. Stored canonical histories and user text stay unchanged.

Scout initially returned empty messages or examples of function syntax as plain text on all four harnesses. Its wire adapter now specifies the bracketed list syntax from the [Meta prompt format](https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md). The instruction applies equally to all Scout conditions. Automatic tool choice remains enabled. Only structured calls reach the tools. This model-specific formatting is a limitation for absolute cross-actor comparisons.

Earlier probes stay in the ledger. All 12 affected pairs require fresh checks starting at 94. Each check requires calls, observations, attached feedback and matching facts over two turns. A failed behavioral check can be followed by a probe naming the operation, then a parameterized document read. No diagnostic example enters the benchmark. A qualified-only dispatch leaves every unsupported pair pending. Runtime transitions record the previous fingerprint, changed hashes, reason and last physical request.

## Data continuity

The private primary path stays `runs/variant-a-v1`. The preparation command saves the original outcomes database, checks all 3,600 original and 653 repeat hashes and installs an additive plan and view in the existing `outcomes.sqlite3`. It protects original observations against ordinary update and deletion. The existing `episodes` and `turns` tables receive real observations only. Query `combined_panel` for the full schedule including pending rows. Each new observation uses the same deterministic episode identity and canonical case ID. The financial suffix adds `extend-` only to the case portion of the billing scope to prevent collisions with sealed blocks. Use the explicit billing ID for joins.

The private `combined-panel.csv` is regenerated at checkpoints. It adds request counts, charges, separate holds, actual route tags and diagnostics to the shared view. Original receipt paths are relative to the study directory. Repeat links are relative to its parent, as in the historical paired index. Each primary observation still points to the authoritative JSON. Repeat links are auxiliary. The original sealed ZIP files and the repeat directory remain unchanged. Historical scripts expecting exactly 3,600 records should use the original archive after activation.

The original payment file ends at 19,667. The repeat file contains the identical prefix plus subsequent calls through 22,930. Preparation verifies both logical prefixes and stages a complete copy with all new scopes closed. On the first approved invocation the dispatcher verifies it again, backs up the shorter payment file and atomically installs the complete continuation at the original payment path. It never sums the two ledgers. Only explicitly admitted new scopes can acquire a reservation. The original repeat-only ledger remains sealed. Two consecutive promotions were tested on disposable copies and preserved all historical amounts. The old study and repeat launchers must remain retired.

## Execution and recovery

The default command reads the plan. Preparation and rehearsals cannot buy actor responses. The production switch requires explicit study approval, the matching design digest and a separate environment switch. Use the local project interpreter.

```sh
.venv/bin/python -m scripts.variant_a_extension_budget --output runs/extension-budget.json
.venv/bin/python -m scripts.variant_a_extend --prepare
.venv/bin/python -m scripts.variant_a_extend
.venv/bin/python -m scripts.variant_a_extension_status
.venv/bin/python -m scripts.rehearse_extension
```

The isolated rehearsal uses a copied ledger, a dummy key, synthetic Chat and Responses replies and actual local runtimes. It exercised 21 qualification pairs and 17 two-turn episodes with 26 TCIN callbacks and 152 simulated decisions. It repeated receipt reads and found no additional sends. The deliberately wrong final receipts all scored zero despite normal completion. These observations stay outside the study. A second rehearsal exercised activation and restart on disposable copies of both databases. The first qualification used 84 simulated decisions. Reopening required zero additional qualification sends. Three ordinary episodes then added exactly six simulated decisions and produced a consistent checkpoint.

After approval, first run the dispatcher with `TCIN_ENABLE_LIVE=1`, `--live`, `--approved DIGEST` and `--qualify-only`. Review all 21 new two-turn pairs, actual providers, token charges, Flex compatibility and the hints. Verify short runs using `--limit` before removing it. Preserve their observations. Increase to at most 30 concurrent requests with `--workers 30`. A separate CLI limit protects unified memory. The pilot used four slots. The first full dispatch used ten. The global request ceiling stays at 30. All advisors share one local Metal instance. The extension maintains its own verified prediction cache. It recomputes newly encountered states on Metal, including any state seen only in the original signed CUDA or Metal queue. Historical predictions remain unchanged. Temporary authenticated listeners bind only to 127.0.0.1. The runner creates no tunnel or public service. API credentials remain in the parent. No additional Kaggle session is needed.

Use `python -m scripts.variant_a_extension_status --watch` to inspect the read-only progress and exposure summary. The watcher exits for technical holds and overdue sends. The dispatcher stops admissions on failed validation and drains submitted work. Creating the private file `extension/STOP` under the study directory requests a cooperative drain. Each completed turn has a durable receipt. The dispatcher appends events to the original log and saves consistent database copies, receipts, advice and metadata at block boundaries. Before each block it prices remaining cells using the largest of the source forecast, observed mean and most recent block mean, then applies the 25% margin. Each actual request is separately reserved under transaction.

Investigate any hold before using `--recover`. Verified identical requests replay from the ledger. A documented eligible 429 can receive a bounded transport retry under the original accounting checks. Ambiguous charges, incompatible routes, changed request bodies and unsupported recovery cases require review. The dispatcher never selects a more expensive endpoint automatically. A failed live compatibility check blocks full collection until resolved. No statistical repeat of an unsuccessful agent is scheduled.

## Provider changes during collection

Near AI returned repeated HTTP 429 responses for GLM, including when only one episode was active. The original calendar-book-07 scenario was reserved for separate recovery. For all 1,264 untouched GLM observations on the remaining 79 scenarios, we pinned [SiliconFlow FP8](../configs/variant_a_glm_route.json) after physical request 38,065. Four fresh compatibility checks passed. Both endpoints serve the same canonical GLM revision. New input and output rates are $0.10 and $0.40 per million tokens. Provider changes remain visible in the combined table and financial ledger.

The dispatcher limits Qwen 14B to six active episodes after a shared-pool refusal during backfill. GLM initially used eight slots. We reduced that to four on SiliconFlow after timeouts and reserved one serial worker for Near AI. We recheck quotes between blocks, defer unavailable routes and fill earlier gaps when capacity returns. A temporary absence leaves the corresponding cells pending. A normal process exit can therefore leave incomplete coverage. Use the offline audit with its completeness check to verify the final panel.

An isolated provider rate limit can trigger a bounded recovery after draining the active workers, checkpointing both databases and checking the exact generation and account. Simultaneous refusals require separate review. Missing generations retain full reserves. Replayed paid decisions must match their original payload hashes. Task-level failures never trigger a new sample.

The last 15 cells all belonged to the original Near scenario. For these sends the dispatcher spaces requests by 35 seconds and reads the key and wallet before each purchase. The shared cash balance fell below the sum of historical and current worst-case reserves. We kept every reserve in the study ledger. For the live cash check alone we recognized a subset of old, output-free 429 refusals under [OpenRouter's failed-attempt pricing](https://openrouter.ai/pricing). Eligibility requires two matching missing-generation checks at least a minute apart, age over 24 hours, a reconciled key counter and the sealed historical boundary. We kept an additional USD 0.15 margin. All extension holds still count in full. The adjustment was USD 3.61686592 when serial recovery began.

For compatibility the financial status named `quarantined_undelivered_504` also groups individually verified Mistral 520 and SiliconFlow 503 interruptions. Read `error_code` and the wire evidence to distinguish actual errors. Initially the two non-timeout records lacked output flags. Their exact identities are pinned and the missing flags remain unknown. The agent received no answer. Each replacement requires two negative lookup rounds, another check just before sending, a full reserve and an identical request. Later responses carry explicit output and cooldown evidence.

As the shared balance declined, we checked 27 additional output-free rate refusals from the extension once more. All third generation lookups returned 404. The same cash-only rule now includes these pre-serial records after six hours and a third lookup at least five hours after the earlier pair. The resulting adjustment was USD 4.71039552 including the cushion. All reserves remain in the study exposure. A lagging key counter must catch up before dispatch.

Near AI returned five more shared-pool refusals during serial recovery. At physical request 71,142 two GLM cells for calendar-book-07 were complete. We moved the remaining 14 suffixes to the qualified SiliconFlow FP8 endpoint. Previously delivered decisions stayed intact. Each new wire changes only the provider pin and its price ceiling. We verify quotes, both request hashes, actual provider and prior refusal evidence. The combined table distinguishes attempted routes from delivered routes. The report also excludes all 16 GLM cells of this scenario in a sensitivity analysis.

The key usage counter can lag the ledger. During the final serial suffix the dispatcher accepts a counter matching an exact prefix only when all omitted debits are settled and less than 15 minutes old. It subtracts the entire delayed amount from available cash until the counter catches up.
