# OpenRouter study budget for Workbench v2

All prices are US dollars for one million uncached input or output tokens. The model metadata and tool-capable standard endpoint rates were read from OpenRouter at 2026-12-01T14:25:44+00:00. A private TCIN forward uses the inference host and adds no OpenRouter request. Local or Kaggle compute, human testing, discounts, tax and credit purchase fees are outside the totals.

| Actor | Service tier | Nominal total B | Parameter detail | Input | Output |
|---|---|---:|---|---:|---:|
| [qwen/qwen3.5-9b](https://openrouter.ai/qwen/qwen3.5-9b) | compact | 9 | nominal | 0.085 | 0.125 |
| [openai/gpt-oss-20b](https://openrouter.ai/openai/gpt-oss-20b) | medium | 21 | 3.6B active | 0.17 | 0.36 |
| [qwen/qwen3.8-27b](https://openrouter.ai/qwen/qwen3.8-27b) | medium | 27 | dense | 0.06 | 1.96 |
| [anthropic/claude-haiku-5.5](https://openrouter.ai/anthropic/claude-haiku-5.5) | efficient | — | Undisclosed | 0.1 | 0.5 |
| [deepseek/deepseek-v4.1-flash-1017](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) | efficient | 552 | 8B input / 16B output active | 0.02 | 0.2 |
| [openai/gpt-6-luna](https://openrouter.ai/openai/gpt-6-luna) | efficient | — | Undisclosed | 0.1 | 0.5 |
| [anthropic/claude-sonnet-5.5](https://openrouter.ai/anthropic/claude-sonnet-5.5) | reference | — | Undisclosed | 2 | 10 |
| [deepseek/deepseek-v4-pro-0813](https://openrouter.ai/deepseek/deepseek-v4-pro-0813) | reference | 1600 | 49B active (base architecture; 0813 adds DSpark) | 0.111 | 4.3 |
| [openai/gpt-6.1-terra](https://openrouter.ai/openai/gpt-6.1-terra) | reference | — | Undisclosed | 1 | 5 |
| [qwen/qwen4-max](https://openrouter.ai/qwen/qwen4-max) | reference | — | Undisclosed | 1.425 | 4.275 |

The closed-model tiers describe the product and pricing. MoE counts distinguish all parameters from the subset activated per token. The number for DeepSeek Pro describes the base architecture of snapshot 0813, which also attaches a speculative decoding module. [OpenRouter model API](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties) · [Frozen rates and endpoints](../testing/bench/manifests/openrouter-20261201.json) · [DeepSeek technical report](https://arxiv.org/abs/2606.19348) · [DeepSeek 0813 card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) · [GPT-OSS model card](https://huggingface.co/openai/gpt-oss-20b)

## Matched designs

| Design | Actor / harness cells | Silent / advised episodes | User turns | Central actor requests | Short / central / long USD | Central USD with fresh silence per checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| recommended | 10 | 680 / 1,000 | 3,360 | 16,800 | $5.74 / $20.05 / $85.11 | $20.96 |
| full-four | 32 | 2,560 / 10,240 | 25,600 | 128,000 | $89.09 / $311.70 / $1,313.73 | $492.07 |
| all-nine | 32 | 2,560 / 23,040 | 51,200 | 256,000 | $179.00 / $626.16 / $2,638.69 | $1,107.15 |

One episode is a two-message conversation in one condition. Its silent result is reused only for the same actor, framework, case, starting state and seed. Each trained condition has its own conversation and mutable tool state. The independent provider sampling of any two branches can still differ. The all-nine design counts the four main models, four ablations and the matched full 270M rerun. The registered full-four design has one silent condition and four distinct encoder sizes. Claude Code uses the two Anthropic actors. OpenRouter guarantees this integration only on its Anthropic first-party route. Haiku and Sonnet are pinned to this same provider in every framework. The remaining three harnesses each accept all ten actors. [Router compatibility](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration)

## Traffic assumptions

| Traffic scenario | Actor calls per user message | Input / output tokens per call | Extra input on advised calls | Extra input per Claude Code call |
|---|---:|---:|---:|---:|
| short | 3 | 1500 / 90 | 100 | 700 |
| central | 5 | 3000 / 220 | 200 | 1400 |
| long | 9 | 6500 / 600 | 450 | 4000 |

Input includes the accumulated branch history, instructions and serialized tool schemas each time the actor is called. Incremental input in advised branches approximates accumulated TCIN messages. The Claude Code allowance covers its runtime wrapper. The base calculation multiplies actual scheduled episodes by two user turns, calls per turn and per-token prices. Rates are the values returned by the models endpoint. The lower and upper traffic scenarios are planning examples. Extra turns, hidden reasoning billed as output, prompt caching, cache writes, routing and failed requests change the invoice.

In the offline two-turn native fixture the actor used 4.59 decisions per user message and 7.175 tools per case across 80 cases. This anchors the central assumption of five actor calls. Live actors may take different paths. The unaffected control serialized 3,568,584 input bytes across 734 decisions. Token counts and prices for real actors will be measured in the balanced first block. [Fixture receipts](../testing/bench/results/workbench-v2/offline-summaries.json)

A second estimate replays the number of actor decisions for each of the 80 completed scripted control paths. Native input uses each case's measured serialized bytes and the o200k token-to-byte ratio from ten trained acceptance pairs. On that panel Harrier issued 48 messages at 70 tool opportunities. The advised increment is derived from the observed 104,674 versus 116,334 o200k tokens over 90 decisions. For Claude Code, the measured silent wire overhead on those same ten cases is converted with the same proxy ratio. The calculation keeps 220 assumed output tokens per call; actual model outputs, paths, SDK overhead and provider tokenization remain unknown. [Trained acceptance](workbench-acceptance.md) · [Claude Code wire measurements](claude-agent-sdk.md)

| Design | Actor calls at scripted path lengths | Illustrative USD at those path lengths |
|---|---:|---:|
| recommended | 15,408 | $10.19 |
| full-four | 117,440 | $160.35 |
| all-nine | 234,880 | $322.35 |

| Design | Central input / output tokens | Permitted actor decisions | Central traffic at endpoint min / median / max | First balanced block, central estimate |
|---|---:|---:|---:|---:|
| recommended | 55,200,000 / 3,696,000 | 40,320 | $19.55 / $21.30 / $28.62 | 240 episodes; 2,400 calls; $5.45 |
| full-four | 415,680,000 / 28,160,000 | 307,200 | $301.98 / $359.28 / $430.86 | 1600 episodes; 16,000 calls; $38.96 |
| all-nine | 836,480,000 / 56,320,000 | 614,400 | $606.64 / $721.95 / $865.93 | 3200 episodes; 32,000 calls; $78.27 |

Endpoint sensitivity holds token usage constant and reprices the same requests across available standard tool-capable routes for each actor. The two Claude actors use the fixed first-party route in each framework. Endpoint medians carry equal weight and do not estimate traffic shares. The decision ceiling supposes both user turns reach the harness limit of 12 decisions. Infrastructure retries and unacknowledged calls require separate accounting.

At the control fixture tool count per episode and each trained checkpoint’s previously measured T4 median per observation, advisor forwards alone would occupy recommended 0.50 h, full-four 11.79 h, all-nine 12.95 h. This calculation excludes downloads, repeated model loads, provider waits and the participant site. Longer API schemas and cold caches change latency. Plan CUDA availability separately for the 4B and 8B checkpoints. [Per-checkpoint latency](training-results.md)

## Recommended comparisons

1. On all cases, compare silence with Harrier 0.6B in the native loop across Qwen 9B, Qwen 27B, DeepSeek Flash, GPT Terra and Claude Haiku. This panel probes actor dependence.
2. Use Claude Haiku on all cases in all four frameworks with the same two conditions. The native Haiku results serve both comparisons. This holds the actor constant across frameworks.
3. With native Qwen 9B, compare the four sizes and the 270M variant without strategy embeddings. The 270M reference here is the matched retrain. This tests the main architectural surprise from the offline study at a low actor price.
4. Use Claude Sonnet with native and Claude Agent SDK on two preselected cases per family. Report this narrow strong-actor panel separately.

Case order is frozen by a hash of the public case ID, and every block includes each family. Selection is independent of test outcomes. The block number rotates the order of conditions within each actor/framework. The paid study can start with one balanced block to measure actual provider tokens, latency, missing usage and costs before continuing the same study directory. Use the first block to check routing, receipts and spend. Keep its tasks in the final analysis when continuing the frozen design; changing the grader, model or case mix after viewing outcomes requires a new study identity and an untouched evaluation panel. The single primary contrast is the paired change in two-turn complete-task success for native Qwen 9B with Harrier 0.6B versus silence on all 80 cases. This tests the supervisor’s hypothesis about modest-sized actors. All other contrasts are secondary, with their own denominators. Report wins, harms, ties, missing pairs, cost per success, per-family outcomes and task-cluster intervals. Reusing the control induces dependence between contrasts. One repeated seed or a repeated framework does not generate additional task families.

| Actor in the recommended study | Central actor requests | Estimated USD |
|---|---:|---:|
| anthropic/claude-haiku-5.5 | 6,400 | $2.91 |
| anthropic/claude-sonnet-5.5 | 800 | $7.84 |
| deepseek/deepseek-v4.1-flash-1017 | 1,600 | $0.17 |
| openai/gpt-6.1-terra | 1,600 | $6.72 |
| qwen/qwen3.5-9b | 4,800 | $1.42 |
| qwen/qwen3.8-27b | 1,600 | $0.99 |

Two cases per family are assigned to the Sonnet comparison, so the first two blocks include all of its charges. Extrapolate the first-block invoice separately for each actor and condition.

## Ability to detect small changes

Illustrative two-sided exact McNemar power at 5% significance, assuming independent tasks and a 20% chance that the two arms disagree. Values integrate over the number of discordant trials. Similar cases within each family, provider routing and multiple model contrasts affect real sensitivity. The illustration uses one actor, harness and paired contrast.

| Paired cases | +5 pp | +10 pp | +15 pp |
|---:|---:|---:|---:|
| 80 | 11.5% | 43.7% | 85.5% |
| 20 | 1.0% | 3.2% | 8.5% |

For a confirmatory experiment targeting +5 pp, a paired normal approximation at the same discordance and 80% power requires about 626 independent cases for one contrast. At +3 pp the approximation gives 1742. Within-family correlation would increase these requirements. A follow-up should first freeze a new, independently authored panel, use additional domains and measure discordance in a blinded pilot. Generating new IDs or changing amounts within the existing ten families does not supply independent workflows. These additional cases and their costs are outside the current Workbench v2 estimates.

## Reproduce the plan

```sh
python -m testing.bench.plan_v2 --dry-run --profile recommended
python -m testing.bench.plan_v2 --dry-run --profile full-four
python -m testing.bench.plan_v2 --dry-run --profile all-nine
python scripts/pretest_budget.py
```

For a subsequently approved study use the selected profile with `--execute --stop-after-block 1 --output runs/study-v2`. Continuing with the same profile, directory and `--resume` reuses recorded cases. [Machine-readable budgets](../testing/bench/results/pretest-budget-v2.json) · [Planned contrasts](../configs/study-v2.json) · [Kaggle host preparation and journal recovery](workbench-kaggle-host.md)
