# OpenRouter routes for the Variant A extension

Public metadata was read on 5 December 2026 at 14:16 UTC and checked again at 14:18 UTC. The [snapshot](../configs/variant_a_extension_routes.json) records the exact endpoint tag, canonical model, provider, tier, precision, raw prices, context limits, tool settings, uptime and source digests. These are proposed pins. No generation was purchased to prepare this table.

Each model links to its public endpoint list. Prices are USD per million tokens. An empty cache price means no separate read rate was advertised. Budget those tokens at full price. Uptime is the provider statistic reported by OpenRouter for the preceding day, rounded to two decimal places.

| Model | Endpoint | Input | Output | Cached input | Uptime % |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3 14B](https://openrouter.ai/api/v1/models/qwen/qwen3-14b/endpoints) | deepinfra/fp8 | 0.12 | 0.24 | | 93.54 |
| [Qwen3 32B](https://openrouter.ai/api/v1/models/qwen/qwen3-32b/endpoints) | deepinfra/fp8 | 0.08 | 0.28 | | 100 |
| [DeepSeek V4.1 Flash](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints) | coreweave/fp8 | 0.13 | 0.59 | 0.002 | 100 |
| [GPT-6 Luna](https://openrouter.ai/api/v1/models/openai/gpt-6-luna/endpoints) | openai | 0.10 | 0.50 | 0.01 | 100 |
| [Claude Haiku 5.5](https://openrouter.ai/api/v1/models/anthropic/claude-haiku-5.5/endpoints) | anthropic | 0.10 | 0.50 | 0.01 | 100 |
| [GLM 5.3 Flash](https://openrouter.ai/api/v1/models/z-ai/glm-5.3-flash/endpoints) | near-ai/fp8 | 0.08 | 0.50 | 0.012 | 100 |
| [Gemma 4 26B A4B IT](https://openrouter.ai/api/v1/models/google/gemma-4-26b-a4b-it/endpoints) | deepinfra/fp8 | 0.07 | 0.34 | | 100 |
| [Ministral 14B 2512](https://openrouter.ai/api/v1/models/mistralai/ministral-14b-2512/endpoints) | mistral/zdr | 0.20 | 0.20 | 0.02 | 100 |
| [Llama 4 Scout](https://openrouter.ai/api/v1/models/meta-llama/llama-4-scout/endpoints) | deepinfra/fp8/flex | 0.08 | 0.24 | | 100 |

Keep the five original end-of-collection routes. Track the earlier Baidu block separately for DeepSeek sensitivity checks. Qwen3 14B has only one standard route advertising the required tools. A temporary outage should pause its queue and preserve unsettled charges. Record any later route changes prospectively. The original observations retain their provider and timestamp.

For GLM, Near AI offers FP8 at a low input price for this input-heavy workload. Several cheaper offers advertise four-bit serving. For Gemma, DeepInfra supplies standard FP8 with no temporary discount in this snapshot. Ministral has one listed endpoint. Its numerical precision is undisclosed, as are Luna's and Haiku's. The precision column in the snapshot concerns the external actor. Local TCIN weights remain independent.

Scout requires special handling. Two reads of its three endpoints showed that only the Flex and Priority tags listed both `tools` and `tool_choice` in `supported_parameters`. The standard endpoint had an auto-choice flag but lacked these parameters. Pin the Flex tag and send top-level `service_tier="flex"` on both API shapes. Keep the exact tag, disable fallbacks, require supported parameters and enforce the price ceiling. Verify the returned tier where available. Priority would cost 0.15/0.45. Flex can queue longer and its latency must be marked separately. See [service tiers](https://openrouter.ai/docs/guides/features/service-tiers) and [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection).

The normal prices above assume short contexts. Luna changes prices at 272,000 prompt tokens and Haiku at 100,000. Reservations cover the largest published rates including cache writes, up to 0.25/0.75 and 1.00/2.50 respectively. The study sends local function schemas only, without paid server tools. All nine routes advertise automatic function choice and at least 1,536 output tokens. Avoid forcing reasoning options, especially for Scout and Ministral.

Run `.venv/bin/python scripts/check_variant_a_extension_routes.py` before admission. This reads the [public catalogue](https://openrouter.ai/api/v1/models) and all nine endpoint lists, checks the selected quotes and prints a timestamped JSON report. A changed price or missing tool capability requires review. The command never reads an API key or submits a generation.

The catalogue cannot confirm workspace permissions, effective service tier, retention of function call IDs or round-trip history. After spending is approved, qualify each new wire path with an actual local tool call, a matching returned result, a final answer and reconciled usage. In particular, test [stateless Responses](https://openrouter.ai/docs/api/api-reference/responses/create-responses) through Codex on the four new actors and the restricted Claude Code adapter on every actor. Send the full history, omit previous response IDs and set storage to false as required by the [Responses overview](https://openrouter.ai/docs/api_reference/responses/overview). Preserve the usual output cap and capture malformed or incomplete responses separately. Keep any synthetic probes outside scientific outcomes. A failed transport check should suspend that combination until diagnosed.
