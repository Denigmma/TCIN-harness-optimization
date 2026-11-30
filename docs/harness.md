# Paired agent evaluation

TCIN receives the public trajectory after a tool returns. Its adapter inserts a short suggestion in that tool response. The next ordinary actor completion sees the observation and can ignore the suggestion. An empty feedback string leaves the response unchanged. The actor and tool schemas stay the same across paired branches.

## Run an offline pair

From an installed editable checkout, these commands exercise real framework control flow and a deterministic fixture actor. Each run needs a fresh output directory.

```sh
python testing/bench/run_pairs.py --harness native --output outputs/service-smoke
python testing/bench/run_pairs.py --harness langgraph --catalogue transfer --output outputs/transfer-smoke
python testing/bench/run_pairs.py --harness openai-agents --suite documents --output outputs/document-smoke
```

The native harness uses a bounded tool loop. LangGraph builds a StateGraph with actor and tool-execution nodes. The OpenAI Agents SDK uses Runner, Agent and FunctionTool together with a Model adapter. Each framework receives the same actor messages through the common transport and dispatches the same finite tool functions. This design measures the intervention in three orchestration systems while controlling the actor interface. It does not benchmark vendor-specific prompt construction, hosted tools, memory or agent planning defaults. See the [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) and [Agents SDK runner guide](https://openai.github.io/openai-agents-python/running_agents/).

## Tasks and outcomes

The service suite requires a quote, booking, replacement in the correct order, or a justified absence of an eligible offer. Every task contains availability, feature and total-price conditions. The cheapest list entry may be unavailable or fail policy. The grader checks the final answer and exact sequence of state mutations. An unauthorized booking fails a quote even when its final text is correct. Standard test inventories use two held-out domains. The standard and permuted configurations differ only in schema order. The transfer configuration renames six functions and adds two genuinely callable distractors. The underlying service semantics remain the same.

The **documents** suite uses separate APIs and a held-out scenario generator. Three packet families pair a CSV ledger with a policy memo containing superseded and current terms. A task asks for the gross charge or the remaining allowance. The actor needs the correct eligibility filter and exchange rate from the memo, the matching rows in the ledger and the final calculation. The grader independently recomputes the exact amount, requires both source IDs and checks that the supplied documents stayed intact. The suite has no training split. Its five tools list documents, search passages, aggregate a CSV column, calculate with decimals and search the bundled handbook. The default participant world offers both service and document tools. Uploaded texts persist across turns in the participant's own branch. Web searching and arbitrary commands are outside this tool inventory.

Service and document data are synthetic. Domain labels in the service suite share the same simulator. The independent document family tests new semantics but covers a narrow evidence-grounded workflow. Report results by suite, task, actor and model size before pooling.

## Experiments and statistics

Each paired case receives identical starting state, actor ID, request, seed and budget. The branch order is counterbalanced using a hash of the case ID. Each branch gets up to 12 actor requests and 24 executed tools. The actor uses a maximum of 1,536 output tokens per request. Budget exhaustions count as task failures with their costs retained. Transport or framework failures produce an error record and a nonzero exit code. The summary states the number of completed and incomplete pairs. Compare failure rates between arms before interpreting complete-pair deltas. A provider may ignore the seed, change routing or return different generations after equivalent requests.

The command always compares its selected intervention with silence. The available experimental contrasts are:

| Intervention | Information the actor sees |
| --- | --- |
| checkpoint | Calibrated checkpoint feedback including its learned abstention gate |
| catalogue-retrieval | Original checkpoint on familiar schemas. A completely new catalogue uses frozen dense retrieval and the preselected internal threshold. [External evaluation](toolace-transfer.md) |
| ungated | All chosen aspect, strategy and tool fields at every step |
| critic-only / strategy-only | A single component of the learned feedback with the original gate |
| scalar-proxy | Mean of TCIN's four aspect scores, with its gate. This is an internal scalar ablation |
| schema-retrieval | Tool with the highest lexical TF-IDF cosine against the observable context |
| shuffled-tool | Reproducible pseudo-random tool from the available set |
| fixed | Constant verification reminder |
| llm-critic | One additional OpenRouter completion per observed tool, with its tokens, elapsed time and cost included |
| fixture | Offline transport test using a fixed reminder |

Persisted metrics include task success, paired success difference, rescues among baseline failures, harm among baseline successes, tokens, cost, cost per success, tool count, advisor time, number of paid calls and p50/p95 episode latency. Costs use the provider's reported amount when present. Otherwise the runner estimates cost from the checked-in input/output price snapshot. Partial provider failures may incur a charge the SDK did not return. The cluster bootstrap resamples whole domains, keeping matched branches together. With two service clusters or three document clusters, intervals are descriptive. Repeated seeds are fresh task instances; they do not create independent domains. The fixture actor deliberately solves the known task formats and ignores advice. Its score measures wiring and grader agreement.

A completed offline audit covers 270 pairs, 540 episodes, 3 harnesses and 3 seeds per task. Every control and advised episode passed the corresponding grader; the paired success difference is zero. The check uses no trained advisor or paid model. Local timing includes framework setup and imports. The twelve configurations ran sequentially. [Per-run measurements](../testing/bench/results/fixture-summary.json)

Recreate the complete matrix with the frozen document cohort and save raw per-arm traces locally.

```sh
python testing/bench/export_packets.py --seeds 3
python testing/bench/audit_harnesses.py --packet-root data/document-packets --output outputs/audit-replay --summary outputs/audit-replay/summary.json
```

## Live actor selection

The actor snapshot was taken on 2026-11-29. It includes endpoints advertising function-calling support. Known 9B, 20B and 27B models supply the size-controlled tier. For proprietary or unspecified sizes, the group follows advertised service class and observed price. The registry also stores context length, accepted modalities and API controls. Prices in the table are USD per million input and output tokens. Cost depends on both columns and the task's input/output ratio. See the [public model catalog](https://openrouter.ai/api/v1/models) and [OpenRouter API documentation](https://openrouter.ai/docs/api/reference/overview).

| Model | Group | Advertised B | Input USD | Output USD |
| --- | --- | ---: | ---: | ---: |
| [qwen/qwen3.8-27b](https://openrouter.ai/qwen/qwen3.8-27b) | medium | 27 | 0.06 | 1.96 |
| [openai/gpt-oss-20b](https://openrouter.ai/openai/gpt-oss-20b) | medium | 20 | 0.075 | 0.3 |
| [qwen/qwen3.5-9b](https://openrouter.ai/qwen/qwen3.5-9b) | compact | 9 | 0.078 | 0.114 |
| [deepseek/deepseek-v4-pro-0813](https://openrouter.ai/deepseek/deepseek-v4-pro-0813) | reference | unspecified | 0.0999 | 5.0 |
| [anthropic/claude-haiku-5.5](https://openrouter.ai/anthropic/claude-haiku-5.5) | efficient | unspecified | 0.1 | 0.5 |
| [openai/gpt-6-luna](https://openrouter.ai/openai/gpt-6-luna) | efficient | unspecified | 0.1 | 0.5 |
| [deepseek/deepseek-v4.1-flash-1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) | efficient | unspecified | 0.15 | 0.6 |
| [openai/gpt-6.1-terra](https://openrouter.ai/openai/gpt-6.1-terra) | reference | unspecified | 1.0 | 5.0 |
| [qwen/qwen4-max](https://openrouter.ai/qwen/qwen4-max) | reference | unspecified | 1.425 | 4.275 |
| [anthropic/claude-sonnet-5.5](https://openrouter.ai/anthropic/claude-sonnet-5.5) | reference | unspecified | 2.0 | 10.0 |

The live study is deliberately separate from the offline checks. After the checkpoint and test budget have been approved, load the environment into the process and enable the integration. These commands show the entry points for future runs.

```sh
python -m dotenv -f .env run -- env TCIN_ENABLE_LIVE=1 python testing/bench/run_pairs.py \
  --harness langgraph --actor qwen/qwen3.5-9b --checkpoint outputs/selected-checkpoint \
  --suite documents --seeds 3 --output outputs/live-documents

python -m dotenv -f .env run -- env TCIN_ENABLE_LIVE=1 python testing/bench/run_pairs.py \
  --harness native --actor qwen/qwen3.5-9b --intervention llm-critic \
  --critic-actor openai/gpt-6-luna --output outputs/live-critic
```

`pairs.jsonl` stores the independent arm histories, tool arguments and results, individual model-call usage, advisor outputs, final simulator states, outcome components and error category. `summary.json` records the experimental settings and aggregate measures. Source traces for the prior training-time counterfactual rollouts live under `data/service-world`. They use a separate fallible scripted policy and fresh matched no-feedback controls.

## Participant integration

```python
from tcin_harness import catalog, run_turn

result = run_turn(
    message="Find the current rule in the supplied note.",
    actor_id="offline-scripted",
    harness_id="native",
    attachments=[{"name": "memo.txt", "text": "Current rule: apply the service fee."}],
)
next_turn = run_turn(
    message="Which document contains that rule?",
    history=result["history"],
    state=result["state"],
    actor_id="offline-scripted",
    harness_id="native",
)
```

The public API is synchronous. Invoke it in a worker thread from an async web handler. Store each arm's own history and returned state. Pass a checkpoint's record-to-feedback callable as `advisor` for the advised arm. The default advisor view combines the original goal, current request, recent assistant calls with arguments, tool observations and a bounded memo of older user utterances. Actor chat history is preserved separately. Image attachments use a validated `data_url` with image-capable actors. The text-only advisor receives an image marker. Text and structured data can be passed as extracted document text.

## Dialogue memory

`tcin_harness.context.observable_context(history, event)` receives only actor-visible messages and the current tool name, arguments and observation. The default `goal-window-memo` view combines the latest 12 public messages with the first and latest user requests and a short extract from older messages. The memo uses the latest three distinct constraint-bearing excerpts, one further older ordinary user remark and counts for up to five frequently issued tools. It matches explicit English and Russian constraint cues and digits and retains the words around each match. Earlier file contents, image bytes, private reasoning and grader metadata do not enter the memo. It calls no generative model.

The entire rendered view is limited to 8,192 characters. Per-message snippets retain both ends up to 1,400 characters. The memo can occupy up to 800, the original and current requests up to 1,100 each and the current tool result up to 2,200. When the combined history exceeds the remaining space, the window keeps its most recent suffix. Encoder token limits apply subsequently. A short text match can miss an implicit or later-revised preference; the prototype does not infer semantic equivalence or resolve conflicts.

For the baseline use `--context-mode window` with either benchmark runner, or `context_mode="window"` in the Python API. This uses the same total budget and current result, without separate goal or memo blocks. Mode and costs are recorded per run. Both modes preserve the ordinary actor transcript exactly when the advisor abstains.

The regression cohort contains three distant English/Russian constraints behind fourteen later messages, with a long original preamble and a 9,000-character tool observation. At a 1,200-character test cap the literal constraint is present in 3/3 memo views and 0/3 window views. Both views retain the latest numeric observation in 3/3. This checks retention under controlled truncation. The effect on actor success remains a separate paired experiment.

## Matrix preflight and wire audit

The checked-in matrix selects ten actors, three harnesses and four suite configurations. Its one-seed default contains 120 cells and 900 matched pairs. Planning runs entirely offline. It reads the registry and calls neither an actor nor a checkpoint loader.

```sh
python testing/bench/run_matrix.py --dry-run --plan-file outputs/plans/full-matrix.json
python testing/bench/run_matrix.py --dry-run --actors qwen/qwen3.5-9b openai/gpt-oss-20b \
  --harnesses native langgraph --suites service-standard documents \
  --checkpoints outputs/selected-checkpoint --seeds 3 --plan-file outputs/plans/compact-study.json
```

The complete matrix has a ceiling of 21,600 actor calls. Its catalogue-price estimate assumes six actor calls per episode, 1,500 input tokens and 150 output tokens per call. At the recorded rates this gives about USD 12.82. Actual spend can be much higher. The plan file records each cell, its estimate and its request ceilings. Use the same arguments with `--execute`, an explicitly enabled environment and a fresh `--output` after approving a specific plan. The runner checks all checkpoint paths before the first paid job. It saves the exact plan, runs cells sequentially and stops if a cell fails. An LLM-critic run also budgets up to 24 critic requests per advised episode.

Wire-level regression tests record the raw HTTP request bodies serialized by the real OpenAI client against an in-process responder. With fixed provider call IDs, the control and abstaining advisor produce byte-identical requests at both actor turns in all three harnesses. The second request contains three correctly associated tool responses, including an unavailable tool. Unknown names are returned as environment errors in their original positions. A batch that would exceed the remaining tool budget receives a response for every pending ID and ends before any action in that batch executes. Provider-assigned IDs and stochastic outputs may differ across live calls.

Completion-token limits or provider refusals count as task outcomes, retain the returned usage and cannot execute incomplete tool calls. A later transport error records the partial history and previously observed spend. The summary separates these infrastructure failures by arm and gives total observed cost across partially completed pairs. When a provider fails before returning its usage, that individual charge can only be reconciled against the provider account.

The participant service samples one persistent A/B mapping per conversation and exposes the replies together. The participant API returns answers, visible configuration and voting state. The assignment, per-arm traces and timings stay in the study database. Both branches use the same instruction to discuss evidence and keep instrumentation private. A participant may still infer the condition from differences in behavior. In a multi-turn conversation the branches develop their own histories and state. Only the initial state, participant messages, attachments and settings remain matched by construction.

## Recovering a partially completed benchmark

Each cell records the actor, data, code, checkpoint digests and a receipt for each attempted arm. The runner writes an in-progress marker before contacting the actor and replaces it with the outcome when the arm finishes. Use the original command with the same output path and add `--resume` after a process or network interruption. On the matrix command retain `--execute`. The same mechanism works with the offline actor.

An acknowledged branch is reused verbatim. An arm that was in flight when the process stopped has an unknown outcome and possibly unknown billing. The runner records that pair as missing, counts any known costs and advances without repeating the request. The matrix stops if a new cell reports infrastructure failures. A resume can continue with later cells, and its final summary retains failed counts. A second process cannot use the same experiment directory concurrently. These journaled runs support the local macOS and Kaggle Linux environments. The JSONL and summary can be reconstructed from the per-case receipts. Earlier run folders without a cell manifest remain readable for analysis.
