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

The public API is synchronous. Invoke it in a worker thread from an async web handler. Store each arm's own history and returned state. Pass a checkpoint's record-to-feedback callable as `advisor` for the advised arm. The visible TCIN context includes the original goal, current request, recent assistant calls with arguments, tool observations and the current returned result. The 12-message window contains up to 1,400 characters per historical message and up to 2,400 from each explicit goal/current task. Actor chat history is preserved separately. Image attachments use a validated `data_url` with image-capable actors. The text-only advisor receives an image marker. Text and structured data can be passed as extracted document text.
