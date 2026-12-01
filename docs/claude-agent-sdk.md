# Claude Code as a fourth harness

The `claude-agent-sdk` runner uses Anthropic's Python distribution `claude-agent-sdk==0.2.189` and its bundled Claude Code CLI 2.1.332. Claude Code makes the model requests, dispatches the MCP tools, receives their results and decides when the turn ends. The application measures the actual messages at a loopback gateway between Claude Code and its provider. [SDK reference](https://code.claude.com/docs/en/agent-sdk/python) · [Pinned SDK distribution](https://pypi.org/project/claude-agent-sdk/0.2.189/)

## Model eligibility

| Harness | Actor path | Included live actors |
|---|---|---|
| Native, LangGraph, OpenAI Agents SDK | OpenAI-compatible Chat Completions through OpenRouter | All tool-capable actors in the study registry |
| Claude Code | Anthropic Messages through OpenRouter | Anthropic Claude Haiku 5.5 and Claude Sonnet 5.5 |

All four also support the keyless scripted actor. On the Claude path the fixture speaks the Messages protocol to the real CLI. The use of a local Sonnet model identifier in that fixture selects the CLI's request format. No model weights or remote inference back the scripted responses. OpenRouter documents Claude Code compatibility with Claude models and cautions that other providers may behave differently. The matrix and pilot enforce the supported combinations. The participant interface exposes Claude Code when its SDK is installed. [OpenRouter Claude Code integration](https://openrouter.ai/docs/guides/coding-agents/claude-code-integration) · [Registry](../configs/actors.json)

## Tool loop and messages

Each arm gets a fresh child process, empty working directory and temporary home. The child environment contains the loopback token and a short allowlist of process settings. The OpenRouter credential stays in the parent. The CLI starts with an empty builtin tool list, isolated settings, no plugins, an in-process MCP server and permission to invoke only the current catalogue. Supported tools carry the MCP prefix `mcp__tcin__` on the wire. The parent matches each dispatched name and argument object to a previously observed call before allowing it to affect the simulated world. Participant text is passed as a verbatim prompt, including text containing slash commands or file-mention syntax. [Anthropic custom tools](https://code.claude.com/docs/en/agent-sdk/custom-tools)

The shared `Session.tool` executes the service, document or Workbench operation and invokes TCIN after its observation. A nonempty recommendation is inserted into the JSON result. Subsequent model requests are checked against the exact tool observations and hints that were delivered. The control passes the ordinary tool result. The gateway rejects an unknown model, additional advertised tools, unexpected dispatch or a missing prior tool result. A model requesting an unavailable tool or invalid schema arguments incurs its observed usage and receives an actor-failure outcome before execution. The common per-user-turn limits are 12 actor decisions and 24 tool actions. A batch that would exceed the tool limit is rejected as a unit.

Previous participant turns are replayed in Claude's new user input as role-labelled conversation events, preserving tool arguments, results and prior hints. Previous images are replayed as image blocks. The other three harnesses retain the canonical Chat Completions message sequence. Within the current turn the Claude CLI owns the conversation and includes its own system blocks, MCP names and tool-result envelopes. To avoid a different random directory appearing in otherwise identical arms, the outbound gateway normalizes the ephemeral working-directory path in the CLI's environment reminder. It drops SDK device/session telemetry metadata. A keyless regression compares every outbound body hash in two matched executions where the advisor always returns an empty string. [Wire tests](../tests/test_harness_claude.py)

## Routing, usage and measurement

The live gateway can post only to OpenRouter's fixed `/api/v1/messages` endpoint. It completes one nonstreaming upstream response and translates the result to the Claude CLI's stream, preserving tool call IDs and the Messages content blocks. Both live protocol paths pin the two Anthropic actors to `provider.only = ["anthropic"]` with `allow_fallbacks = false`. Both omit explicit thinking, temperature and effort overrides for these models and cap each answer at 1,536 tokens. Sonnet 5.5 rejects disabled thinking and the snapshot of both actors omits temperature support. The SDK's internal request-construction settings can differ from these outbound parameters. [Provider routing](https://openrouter.ai/docs/guides/routing/provider-selection) · [OpenRouter OpenAPI specification](https://openrouter.ai/openapi.json) · [Anthropic thinking compatibility](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting)

Each Claude wire receipt records the path counts, requested model, wire and provider-body sizes, protocol overhead, visible tool results, delivered hints and upstream usage. The cost field prioritizes OpenRouter's reported charge. Its fallback estimate uses catalogue prices and the available cache read/write breakdown. The separate SDK cost estimate is kept for diagnosis. An HTTP-mock test exercises both real SDKs with the Anthropic route selected and asserts the exact requested endpoint, provider restriction, usage and cost. Paid OpenRouter access remains a separately authorized experiment.

## Offline evidence

The measured panel takes the first case from each of the ten Workbench families, with two user turns per case. Claude Code completed all 20 turns in each arm. Each arm generated 90 Messages requests and 70 MCP callbacks. The silent arm delivered zero hints, and the fixed-message arm delivered 70. There were no additional provider POSTs. The gateway recorded 660,741 serialized outbound bytes in silence and 685,665 with the short fixed message. Median request sizes were 7,517.5 and 7,760.5 bytes. The SDK system blocks occupied 857 bytes per request and the serialized tool catalogues ranged from 492 to 1,741 bytes across families. These are byte measurements. There were zero billable requests, and the fixture returned zero token usage. The CLI selected the fixture service in both arms. The separate Workbench transport smoke measured the same silent total of 660,741 bytes. Its longer fixture advice produced 689,553 bytes, compared with 685,665 for the shorter fixed message used here. [Per-decision measurements](../testing/bench/results/workbench-v2/claude-wire.json) · [Script](../testing/bench/claude_wire_smoke.py)

Install the optional dependency and run the offline protocol tests from the project root.

```bash
.venv/bin/python -m pip install -e '.[claude,test]'
.venv/bin/python -m pytest -q tests/test_harness_claude.py
.venv/bin/python -m testing.bench.claude_wire_smoke --output outputs/claude-wire.json
```
