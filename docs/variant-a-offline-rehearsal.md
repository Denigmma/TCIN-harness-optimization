# First-block offline rehearsal

On 2 December 2026 the Workbench grader accepted all 180 user turns in 90 two-turn episodes. The rehearsal used the ten cases in the first registered block, one from each task family. The five registered actor IDs rotated across the ten cases. Each selected actor and case ran under Native, LangGraph 1.2.24 and the official Codex CLI 0.171.0, with all three feedback conditions. The full registered block contains 450 episodes.

| Harness | Episodes | Decisions | Tool calls | Median request bytes | P95 bytes | Max bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 30 | 270 | 210 | 5,263 | 7,834 | 9,141 |
| LangGraph | 30 | 270 | 210 | 5,263 | 7,834 | 9,141 |
| Codex CLI | 30 | 270 | 210 | 23,891 | 26,572 | 27,897 |

Sizes cover the full UTF-8 request after the registered transport applied its model, routing, tool schema and output-limit settings. All 810 requests fit the 100,000-byte envelope. The longest turn required six model decisions and five tool calls, against limits of twelve and twenty-four. The Codex actor consumed the normalized Responses items from the real app-server, including previous user messages and function outputs. The two user turns shared a thread in all 30 Codex episodes. All three harnesses preserved the full preceding public history, and the grader checked the answers and executed simulator state.

The policy substitutes exercised three paths. Control had no advisor, the small-tier substitute returned an empty string after every tool result, and the large-tier substitute returned a fixed evidence-check hint. The recorded request bytes matched between control and abstention at every decision in all 30 matched pairs. The hint appeared in a subsequent actor request in all 30 active episodes. The runner recorded 420 advisor opportunities and 210 delivered hints. Each case reached the same final state across its nine arms. Reopening all 90 completed receipts issued zero additional decisions.

A local scripted actor generated all decisions from each wire format's public conversation and schemas. The rehearsal made zero external model requests. Actor IDs exercised the registered request settings. The observations measure protocol and grader behavior. Actual token consumption, inference latency, completion quality, billing and the effect of trained TCIN advice require separate measurements.

Run `.venv/bin/python -m testing.bench.rehearse_variant_a` from the repository root with its pinned Codex CLI on PATH. The command creates a new private directory under `runs/variant-a-rehearsal` with the sampled plan, compressed wire records, arm receipts and summary. The accepted run is `20261202T184926.123917Z`; SHA-256 of its summary is `ec1821f595c8fc879a1eadb7dec49a078534ca78c527578382b3eb0a093564ca`. The first sandboxed launch stopped before the first Codex decision because the OS denied a loopback listener. The accepted run started in a new directory with loopback access. [Rehearsal runner](../testing/bench/rehearse_variant_a.py) · [Frozen design](../testing/bench/manifests/variant-a-v1.json)
