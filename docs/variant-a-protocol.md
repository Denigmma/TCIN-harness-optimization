# Variant A field study

The frozen design tests an unmodified API actor with a silent controller, Harrier 0.6B TCIN and Qwen3-Embedding-8B TCIN. Each actor uses Native, LangGraph and the official Codex CLI. Every combination starts with the same world, two user messages and tool catalogue for a given case. Codex uses a common external model capability profile and the registered OpenRouter model ID on the wire. The local Workbench tools simulate business actions and return actual state transitions. Corpus construction and grading are documented in the [benchmark report](workbench-v2.md).

## Registered panel

The 80 cases cover ten families. Each block contains one case per family and all 45 conditions. The first 40 form the reduced panel if the budget stops execution there. A completed block contributes 450 episodes. Both treatment arms reuse the same observed control in each actor and harness. The nominal full count is 3,600 episodes. The central estimate at registration was 36,000 actor decisions and $20.47 for the main study. It assumes ten decisions per episode and 220 output tokens per decision. Measured totals come from billed decisions.

The primary contrast is Harrier against silence with Qwen3-14B on the native harness. Success requires meeting the task contract on both user turns. The uncertainty estimate uses paired resampling of entire task families with seed 1701 and 2,000 draws. All 30 treatment comparisons retain improvements, regressions and ties on the same case IDs. Report actor stops, missing cases and infrastructure holds separately. The plan includes one repetition. The 80 cases do not constitute 80 independent business domains. [Frozen design](../testing/bench/manifests/variant-a-v1.json)

## Compute and cost

The Mac orchestrates the requests and persists the receipts. Actor generations go to their pinned OpenRouter routes. The two registered TCIN checkpoints ran first on Kaggle CUDA and then locally on Apple Metal. The experiment bounds each user turn to twelve paid decisions and 24 tool actions. Each actor decision has a 1,536-token output cap, including any tokens used by its reasoning mode. A separate two-turn stock task checks the fifteen combinations of actor and harness with a fixed engineering hint. These records are excluded from task outcomes.

The cumulative qualification allowance is $1. The ordinary allowance, including qualification, is $36. The absolute ceiling is $40. Provider selection and price ceilings are set in each paid request. The controller reserves exposure before dispatch and audits acknowledged usage. An interrupted request stays reserved until its outcome can be identified. Before a new block, allowance is compared with 1.25 times the sum over cells of the greater of their mean previous block cost and latest block cost. A partial block remains available for transport and cost accounting. [Routes and limits](../configs/variant-a.json)

## Amendments during the first block

The original DeepSeek V4.1 Flash cap on Baidu FP8 was $0.0507 per million input tokens and $0.2028 per million output tokens. The provider declined physical request 956 after the promotion ended. The study owner approved ceilings of $0.30 and $1.20 on that same route. At the original volume assumptions, using the higher rate for the whole panel would give $31.86. The payment ledger uses the charges on each individual receipt. The original registration remains available for audit. [Provider endpoints](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints) · [OpenRouter price controls](https://openrouter.ai/docs/guides/routing/provider-selection)

The amendment records the refused request, route, authorization digest and budget in the private protocol archive. Replaying an earlier decision requires matching the registered request. The billing layer additionally binds each new Baidu dispatch to its actual price fields and wire digest. The blocked request keeps its original liability. For future block admission, earlier Baidu usage is priced at the amended ceiling with the actual charge as a floor. The ordinary and absolute limits are $36 and $40 across every tariff period.

At billing record 2153 the controller also moved GPU work to private Kaggle input and output files. The restored archive contains 418 episode receipts, 757 turn records and 333 known outcomes. Later sessions have separate manifests. For latency comparisons, distinguish model computation, time waiting for a batch and end-to-end wall time. [GPU execution](variant-a-gpu-waves.md)

The catalogue later returned a fractional `discount` alongside the effective token prices. Revision 015 validates that fraction in the interval [0, 1] and uses the quoted rates directly. All fee ceilings still apply. One opening in Codex had stopped during the price check after a verified upstream refusal. A single further admission is allowed when the same refusal is still the latest durable send, the opening and its archives match, and all billing checks pass again. The original price refusal, failed admission, subsequent physical attempt and earlier reserves remain traceable.

## Local inference from December 4

After physical request 2536 the study owner moved future inference to Apple Metal. The [worker and replay notes](../local_inference/README.md) describe model precision, signed results and restart behavior. CUDA cache entries retain their original provenance. The report checks all 420 sealed outcomes against the transition record and rejects later charges to those episodes. A sensitivity analysis groups paired results by the actual source of advice. Actor settings, controls, tasks, grading and budget rules remain fixed.

## Prospective provider changes

Revision 016 adds an optional pause after a complete block. The study owner allowed a provider change following service failures. Choose using availability, token prices and the exposure from unresolved sends. Keep outcomes out of this decision. Register a single endpoint and retain the model identifier, precision, context, tool interface, generation settings and study cases. No automatic fallback is enabled.

The preferred cut is a complete block. Verify its archive and the full set of receipts before admitting later cases. A candidate must pass a separate two-turn inventory task with Native, LangGraph and Codex CLI. Each attempt counts against the shared qualification and study budgets. Candidate episodes stay outside the 3,600 ordinary episodes. A Codex qualification left between turns across a UTC date change stops for review. Each trial and activation records the software revision. A successful trial alone leaves the study route unchanged.

At activation the ledger freezes a physical cutoff, the archived prefix digest and the terms of the new route. A resumed call must still match its canonical body. Only provider selection and price ceilings may change on the wire. An exceptional transfer within a block requires individually verified, quarantined upstream refusals. Every prior reserve remains in force. The report separates qualification and ordinary charges and shows DeepSeek pairs by verified provider. Mixed or unverified pairs are counted separately. The original paired contrast includes the common completed prefix. Block order and task difficulty can vary with provider, so the strata cannot estimate a causal provider effect.

## DeepSeek from block two

Block one ended at physical request 2615. Baidu returned 11 rate-limit refusals in 584 ordinary attempts. Under the observed block-wide refusal rate, the projected sum of charges and reserves at completion was $37.28 on Baidu and $24.30 on CoreWeave. These are planning estimates. The calculation keeps past exposure and allows for future refusals. [Forecast implementation](../scripts/variant_a_route_budget.py)

CoreWeave served the same dated DeepSeek V4.1 Flash release in FP8. Its quoted prices at the switch were $0.13 per million input tokens, $0.002 per million cached input tokens and $0.59 per million output tokens. Qualification used requests 2616 through 2627 and passed all six turns at a total cost of $0.000650358. The first ordinary receipts confirmed CoreWeave on Chat Completions at 2628 and Responses at 2655. The original Baidu records and outstanding reserves remain in the ledger. The registered switch applies to all three conditions from block two.

## Concurrent dispatch within block two

Revision 018 followed a graceful stop at request 3559. Three ordinary episodes used up to three simultaneous requests through 3581. From 3582 the ordinary dispatcher allows up to 30 concurrent requests. It keeps a single ordered trajectory per episode and prioritizes ready continuations. A free slot can serve another episode while a slow request is outstanding. Queue time, actor latency and the frequency of provider throttling may depend on this change.

Each new parallel reservation includes the maximum full-context price on its route. The SQLite transaction checks the total of confirmed spending, unresolved exposure and other live reservations before committing. Only exact request IDs owned by the current process qualify as live. The original per-payload charge bound still applies at settlement. Responses can settle out of order. Maintenance and isolated account checks wait for other sends to drain. A restarted dispatcher cannot silently adopt an orphaned reservation. The original sequential mode remains the default.

For a local read-only check run `.venv/bin/python -m scripts.variant_a_monitor --once`. The long-running monitor supports `--log` for a private event log. It checks receipts, outstanding spending, progress, device health and archive hashes. It never sends paid traffic. Verify the archive contents separately after each block. The dashboard in `runs/variant-a-v1/progress.md` counts terminal model stops as observed outcomes.

## Delivered length stops with incomplete accounting

At physical attempt 3753 the selected OpenAI endpoint returned a reasoning-only response with an explicit output length stop. It reported zero aggregate usage and nonzero reasoning tokens. The generation lookup returned 404 twice. Revision 019 retains the original response and a full financial reserve under `quarantined_incomplete`. A verified delivery can be replayed locally and scored under the existing length rule. Its unverified usage must be flagged in token summaries. A matching reply never authorizes a second paid decision at the same ordinal.

## Local records and resumption

The start event binds a block admission to its ordered cases and design digest. A restart during an admitted block reuses that decision, and every new physical request must still pass the ordinary spending limit with its outstanding reserves. The next block receives a new forecast.

The transport audit records a provider error separately from the actor's task score. An ordinary local Workbench episode can resume from a confirmed undelivered 504 when the controller identifies the original request, reconciles the generation and content lookups, retains the maximum charge and verifies the saved state. A single physical replacement must match the original request bytes, route and settings. The report lists affected episodes and includes the effect of scoring the first undelivered attempt as a service failure, plus bounds on the unknown answer quality. [Report measures](variant-a-report-measures.md)

The first block also contained a Responses API error after a rate-limit refusal. The early journal retained a body digest and a generation identifier. Its diagnostic fields cannot establish the original error subtype, output or cost. A dedicated recovery path verifies the entire previously paid prefix, each recorded simulation result and the signed TCIN predictions before an identical replacement can be sent. The original entry keeps its separate reserve and its unavailable outcome. Future eligible Responses error envelopes are stored privately alongside their audit, subject to the credential filter.

The controller writes each turn and case to `runs/variant-a-v1/arms/<actor>/<harness>/<condition>/receipts`. Every API decision has a separate row in `billing.sqlite3`, keyed by phase, actor, harness, condition, case, turn and ordinal. The GPU queue records input hashes, checkpoint identity, completion and service time. All these directories are excluded from Git. Readable logs and the private SQLite may contain transcripts. The published results contain aggregates and aggregate-only qualification evidence.

Receipts are replaced atomically. At each block boundary the controller verifies a local archive with the SQLite backup interface, file checksums and CRC validation. The backup recovery test opens a fresh copy and reproduces the per-cell spend. The `status` and reporting commands run without generating any paid traffic.

Each ordinary episode also has a deterministic ID in `outcomes.sqlite3`. Its episode and turn tables provide status, family, grade, usage and a reference to the complete local trajectory. On restart the controller rebuilds the index from the saved receipts. It checks row consistency before publishing each block's paired report. The authoritative financial record is `billing.sqlite3`, which also covers interrupted or rate-limited sends.

```sh
.venv/bin/python -m testing.bench.variant_a_design
.venv/bin/python -m testing.bench.variant_a_study status
.venv/bin/python -m testing.bench.variant_a_report --study runs/variant-a-v1
```
