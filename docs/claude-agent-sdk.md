# Claude Code in Workbench

The harness runs the bundled Claude Code CLI 2.1.332 through Anthropic's [Python Agent SDK](https://code.claude.com/docs/en/agent-sdk/python), pinned to [0.2.189](https://pypi.org/project/claude-agent-sdk/0.2.189/). The CLI creates the conversation, requests decisions, dispatches MCP callbacks and terminates each user turn. The experiment measures this restricted configuration on simulated tasks. Results apply to the configured tools and instructions. They do not measure an unrestricted coding workstation.

## Expanded Variant A

The expanded registry selects `claude-agent-sdk` with `requires_budgeted_chat` enabled. All registered actors use the same protocol here, including Haiku. Each new actor and harness pair needs live qualification after budget approval. Offline checks establish local compatibility only.

1. Each user turn starts an isolated CLI in a temporary working directory with a temporary home. A short environment allowlist excludes the OpenRouter key and the user's configuration. The SDK has no built-in tools, project settings, skills, plugins or subagents. Only the current Workbench [MCP tools](https://code.claude.com/docs/en/agent-sdk/custom-tools) are available. Telemetry, automatic updates, session persistence and tool search are disabled.
2. The CLI sends Messages requests to an ephemeral authenticated listener bound to `127.0.0.1`. It accepts the model route and the Workbench tool callback. Requests are serialized within a turn. The listener closes when the turn ends. There is no forwarding port, remote listener or tunnel.
3. The [adapter](../src/tcin_harness/claude_chat.py) checks the CLI prompt, complete tool catalogue, prior assistant actions, tool results and delivered recommendations. It converts the validated conversation to Chat Completions. Claude Code's internal Sonnet profile selects the local message format. Its model identity reminder, machine environment, date, billing header, cache markers and synthetic token counter are omitted. The external system message identifies the SDK and includes the common Workbench instruction. The real actor ID comes from the experiment registry. The SDK's profile cost estimate is discarded.
4. The existing [Chat actor](../testing/bench/variant_a_runner.py) submits each decision through the shared financial ledger. Each request uses the selected actor's pinned provider, maximum prices, normal sampling defaults and a ceiling of 1,536 output tokens. No separate Anthropic credential or additional model call is needed. The trace records a hash and size of the pre-routing body. The ledger records the hash of the final provider request and the actual bill. Resume uses the same ordered, hashed requests.
5. Model calls use the CLI's public `mcp__tcin__` names and schema order. The adapter checks the full returned batch before offering it to the SDK. Each validated callback executes in actor order in the same simulator as the other harnesses. Provider IDs survive the round trip, including IDs outside the CLI's naming convention. The simulator and TCIN observe the canonical tool name. Empty advice leaves the tool result unchanged. A recommendation enters the JSON result and is checked at the next decision.
6. A turn can use at most 12 decisions and 24 tool operations. Invalid tools or output limits remain actor outcomes with recorded usage. A changed CLI transcript fails closed before a further paid request. The extension waits for serialized local Metal inference and persists the prediction before returning it. Replaying a settled prefix reuses its ledger entries.

Claude Code receives prior public turns as role-labelled JSON events in the next user prompt. During a turn the adapter preserves provider-specific reasoning fields for the same actor's next request. Those fields stay out of the CLI prompt, user-visible history and advisor input. The replay format, SDK attribution, tool order, MCP naming and strict schema handling are measurable properties of this harness. Report them when interpreting a difference from Native, LangGraph or Codex CLI.

## Offline checks

The [integration tests](../tests/test_claude_variant_a.py) exercise the real CLI against a mock provider. The two-turn qualification and a fresh replay of it use four synthetic ledger sends in total. Other tests reject changes to the prompt, schema, assistant action or tool result, verify admission and usage on malformed or truncated output, and check propagation of a delayed advisor.

The [matched replay](../testing/bench/claude_chat_replay.py) uses archived Native Haiku actions from case 01 in each of the ten Workbench families. The CLI executed all 40 user turns. Answers, 94 tool observations, 21 hints and final simulator states matched the source. The following counts use the local Qwen3-Embedding-8B tokenizer on serialized public Chat request JSON, excluding provider reasoning fields. They are an input-size proxy for budgeting. Fixed action replay cannot predict how often a live actor will call tools or what it will score.

| Archived condition | Decisions | Native proxy tokens | Claude Code proxy tokens |
| --- | ---: | ---: | ---: |
| Silence | 53 | 66,575 | 77,024 |
| Harrier 0.6B | 53 | 72,293 | 83,166 |
| Total | 106 | 138,868 | 160,190 |

The total increase was 15.35%, about 201 proxy tokens per decision. No paid requests were sent.

```bash
.venv/bin/python -m pytest -q tests/test_harness_claude.py tests/test_claude_variant_a.py
.venv/bin/python -m testing.bench.claude_chat_replay
```

The replay requires the local private receipts, the local tokenizer and the optional model dependencies. Both commands require the pinned `claude` extra and permission to use temporary IPv4 loopback sockets.

## Earlier standalone pilot

The [pilot registry](../configs/actors.json) retains its narrower eligibility rules. It supports the scripted fixture and the two Anthropic actors, Haiku 5.5 and Sonnet 5.5, through the [Messages adapter](../src/tcin_harness/claude_wire.py). The standalone path uses OpenRouter's Messages endpoint and pins the Anthropic route. It has separate usage accounting. The expanded study requires a budgeted Chat actor and rejects an attempt to enter standalone live mode. See [OpenRouter's Claude Code integration](https://openrouter.ai/docs/guides/coding-agents/claude-code-integration) for the provider-native setup.

An earlier [offline pilot](../testing/bench/results/workbench-v2/claude-wire.json) ran two scripted arms with 90 Messages decisions and 70 callbacks each. Those byte counts describe the standalone Messages transport. Use the matched Chat replay above for the expanded study.
