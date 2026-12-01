"""Rebuild study costs and paired-design operating characteristics without model calls."""

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist, median

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tcin_harness.actors import catalog
from testing.bench.plan_v2 import CONFIG, PROFILES, build, resources


def binomial(n, k, p):
    """Probability of exactly k events among n independent Bernoulli trials."""
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def paired_power(n, discordance, effect, alpha=0.05):
    """Unconditional power of the two-sided exact sign test on discordant pairs."""
    if not 0 < discordance <= 1 or abs(effect) > discordance:
        raise ValueError("Invalid discordance or success difference")
    conditional_win = (1 + effect / discordance) / 2
    power = 0.0
    for d in range(1, n + 1):
        critical = -1
        tail = 0.0
        for k in range(d // 2 + 1):
            tail += binomial(d, k, 0.5)
            if 2 * tail > alpha:
                break
            critical = k
        if critical >= 0:
            reject = sum(
                binomial(d, k, conditional_win) + binomial(d, d - k, conditional_win)
                for k in range(critical + 1)
            )
            power += binomial(n, d, discordance) * reject
    return power


def route_range(plan, routes, setting):
    """Reprice identical central traffic across advertised standard tool routes."""
    totals = {"minimum": 0.0, "median": 0.0, "maximum": 0.0}
    for job in plan["jobs"]:
        actor = job["actor"]
        prices = []
        for r in routes[actor]["tool_routes"]:
            if r["status"] != 0 or (
                actor.startswith("anthropic/") and r["provider"].lower() != "anthropic"
            ):
                continue
            cost = r["pricing"]
            rates = {
                "input_usd_per_million": float(cost["prompt"]) * 1e6,
                "output_usd_per_million": float(cost["completion"]) * 1e6,
            }
            prices.append(
                resources(job, rates, setting, plan["summary"]["turns_per_case"])["usd"]
            )
        if not prices:
            raise ValueError(f"No eligible route for {actor} on {job['harness']}")
        for key, f in (("minimum", min), ("median", median), ("maximum", max)):
            totals[key] += f(prices)
    return {k: round(v, 4) for k, v in totals.items()}


def replay_costs(plan, entries, receipts, sample, wrapper, output_tokens):
    """Price the scripted path lengths and measured encoder input deltas as a sensitivity check."""
    control = sample["silence"]
    treatment = sample["checkpoint"]
    tokens_per_byte = (
        control["sum_o200k_tokens"] / control["serialized_actor_input_bytes"]
    )
    extra = (treatment["sum_o200k_tokens"] - control["sum_o200k_tokens"]) / control[
        "model_calls"
    ]
    cli_extra = (
        (
            wrapper["silence"]["total_provider_body_bytes"]
            - control["serialized_actor_input_bytes"]
        )
        * tokens_per_byte
        / control["model_calls"]
    )
    calls = 0
    spend = 0.0
    for job in plan["jobs"]:
        actor = entries[job["actor"]]
        for case in job["case_ids"]:
            row = receipts[case]
            count = sum(row["actor_calls"])
            inputs = sum(row["input_bytes"]) * tokens_per_byte
            if job["condition"] != "silence":
                inputs += count * extra
            if job["harness"] == "claude-agent-sdk":
                inputs += count * cli_extra
            calls += count
            spend += (
                inputs * actor["input_usd_per_million"]
                + count * output_tokens * actor["output_usd_per_million"]
            ) / 1e6
    return {
        "requests": calls,
        "usd": round(spend, 4),
        "output_tokens_per_call": output_tokens,
        "o200k_per_native_byte": tokens_per_byte,
        "estimated_advice_tokens_per_call": extra,
        "estimated_claude_wrapper_tokens_per_call": cli_extra,
    }


def dollar(value):
    """Format expected OpenRouter spend to the nearest US cent."""
    return f"${value:,.2f}"


def main():
    """Publish compact machine-readable results and the operator's budget table."""
    cfg = json.loads(CONFIG.read_text())
    snapshot = json.loads((ROOT / cfg["registry_snapshot"]).read_text())
    plans = {k: build(k) for k in PROFILES}
    payload = {
        key: {
            **p["summary"],
            "central_endpoint_sensitivity_usd": route_range(
                p, snapshot["models"], cfg["assumptions"]["central"]
            ),
        }
        for key, p in plans.items()
    }
    fixture = json.loads(
        (ROOT / "testing/bench/results/workbench-v2/offline-summaries.json").read_text()
    )["arms"]["native"]["silence"]
    tool_calls_per_case = (
        fixture["observed_metrics"]["tool_calls"] / fixture["recorded_cases"]
    )
    observations = {
        "scripted_actor_calls_per_turn": (
            fixture["observed_metrics"]["model_calls"]
            / fixture["observed_turn_receipts"]
        ),
        "scripted_tool_calls_per_case": tool_calls_per_case,
        "scripted_cases": fixture["recorded_cases"],
    }
    audit_dir = ROOT / "testing/bench/results/workbench-v2"
    sample = json.loads((audit_dir / "trained-acceptance.json").read_text())
    wrapper = json.loads((audit_dir / "claude-wire.json").read_text())
    if (
        set(sample["case_ids"]) != set(wrapper["cases"])
        or len(sample["decisions"]) != 180
    ):
        raise ValueError("Wire samples have different case or decision panels")
    receipts = [
        json.loads(line)
        for line in (audit_dir / "offline-receipts.jsonl").read_text().splitlines()
    ]
    native = {
        r["id"]: r
        for r in receipts
        if r["condition"] == "silence" and r["harness"] == "native"
    }
    if len(native) != fixture["recorded_cases"]:
        raise ValueError("Missing native silence receipts")
    entries = {row["id"]: row for row in catalog()["actors"]}
    for key, plan in plans.items():
        payload[key]["fixture_path_sensitivity"] = replay_costs(
            plan,
            entries,
            native,
            sample["aggregate"],
            wrapper["arms"],
            cfg["assumptions"]["central"]["output_tokens_per_call"],
        )
    measurements = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_text()
    )
    medians = {
        r["encoder"] + ("/" + r["variant"] if r["variant"] != "full" else ""): r[
            "test"
        ]["latency_p50_ms"]
        for r in measurements
    }
    for key, plan in plans.items():
        total_ms = sum(
            len(job["case_ids"]) * tool_calls_per_case * medians[job["condition"]]
            for job in plan["jobs"]
            if job["condition"] != "silence"
        )
        payload[key]["illustrative_t4_advisor_hours"] = round(total_ms / 3_600_000, 3)
    for key, p in plans.items():
        small = {
            k: v for k, v in p.items() if k not in ("jobs", "checkpoints", "summary")
        }
        payload[key]["inputs"] = small
    n = plans["full-four"]["summary"]["cases_in_benchmark"]
    power = {
        str(size): {
            str(effect): round(paired_power(size, 0.2, effect), 4)
            for effect in (0.05, 0.1, 0.15)
        }
        for size in (n, n // 4)
    }
    normal = NormalDist()
    approximate_pairs = {
        str(effect): math.ceil(
            (
                (
                    normal.inv_cdf(0.975) * math.sqrt(0.2)
                    + normal.inv_cdf(0.8) * math.sqrt(0.2 - effect**2)
                )
                / effect
            )
            ** 2
        )
        for effect in (0.03, 0.05, 0.1)
    }
    out = ROOT / "testing/bench/results/pretest-budget-v2.json"
    out.write_text(
        json.dumps(
            {
                "profiles": payload,
                "assumptions": cfg["assumptions"],
                "independent_paired_power_q20": power,
                "traffic_fixture": observations,
                "primary_contrast": cfg["primary_contrast"],
                "normal_approx_pairs_80_percent_power_q20": approximate_pairs,
            },
            indent=2,
        )
        + "\n"
    )
    lines = [
        "# OpenRouter study budget for Workbench v2",
        "",
        "All prices are US dollars for one million uncached input or output tokens. The model metadata and tool-capable standard endpoint rates were read from OpenRouter at "
        + snapshot["retrieved_utc"]
        + ". A private TCIN forward uses the inference host and adds no OpenRouter request. Local or Kaggle compute, human testing, discounts, tax and credit purchase fees are outside the totals.",
        "",
        "| Actor | Service tier | Nominal total B | Parameter detail | Input | Output |",
        "|---|---|---:|---|---:|---:|",
    ]
    actors = [r for r in catalog()["actors"] if r["id"] != "offline-scripted"]
    order = ["compact", "medium", "efficient", "reference"]
    actors.sort(key=lambda r: (order.index(r["tier"]), r["id"]))
    for r in actors:
        lines.append(
            f"| [{r['id']}]({r['url']}) | {r['tier']} | {r['parameters_b'] or '—'} | {r.get('parameter_note', 'Undisclosed')} | {r['input_usd_per_million']:g} | {r['output_usd_per_million']:g} |"
        )
    lines += [
        "",
        "The closed-model tiers describe the product and pricing. MoE counts distinguish all parameters from the subset activated per token. The number for DeepSeek Pro describes the base architecture of snapshot 0813, which also attaches a speculative decoding module. [OpenRouter model API](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties) · [Frozen rates and endpoints](../testing/bench/manifests/openrouter-20261201.json) · [DeepSeek technical report](https://arxiv.org/abs/2606.19348) · [DeepSeek 0813 card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813) · [GPT-OSS model card](https://huggingface.co/openai/gpt-oss-20b)",
        "",
        "## Matched designs",
        "",
        "| Design | Actor / harness cells | Silent / advised episodes | User turns | Central actor requests | Short / central / long USD | Central USD with fresh silence per checkpoint |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in payload.items():
        c = s["scenarios"]
        costs = " / ".join(dollar(c[v]["usd"]) for v in ("short", "central", "long"))
        lines.append(
            f"| {k} | {s['actor_harness_pairs']} | {s['silence_episodes']:,} / {s['advised_episodes']:,} | {s['user_turns']:,} | {c['central']['requests']:,} | {costs} | {dollar(s['separate_control_per_checkpoint']['central']['usd'])} |"
        )
    lines += [
        "",
        "One episode is a two-message conversation in one condition. Its silent result is reused only for the same actor, framework, case, starting state and seed. Each trained condition has its own conversation and mutable tool state. The independent provider sampling of any two branches can still differ. The all-nine design counts the four main models, four ablations and the matched full 270M rerun. The registered full-four design has one silent condition and four distinct encoder sizes. Claude Code uses the two Anthropic actors. OpenRouter guarantees this integration only on its Anthropic first-party route. Haiku and Sonnet are pinned to this same provider in every framework. The remaining three harnesses each accept all ten actors. [Router compatibility](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration)",
        "",
        "## Traffic assumptions",
        "",
        "| Traffic scenario | Actor calls per user message | Input / output tokens per call | Extra input on advised calls | Extra input per Claude Code call |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, s in cfg["assumptions"].items():
        lines.append(
            f"| {k} | {s['calls_per_turn']} | {s['input_tokens_per_call']} / {s['output_tokens_per_call']} | {s['feedback_input_increment']} | {s['claude_extra_input_per_call']} |"
        )
    lines += [
        "",
        "Input includes the accumulated branch history, instructions and serialized tool schemas each time the actor is called. Incremental input in advised branches approximates accumulated TCIN messages. The Claude Code allowance covers its runtime wrapper. The base calculation multiplies actual scheduled episodes by two user turns, calls per turn and per-token prices. Rates are the values returned by the models endpoint. The lower and upper traffic scenarios are planning examples. Extra turns, hidden reasoning billed as output, prompt caching, cache writes, routing and failed requests change the invoice.",
        "",
        f"In the offline two-turn native fixture the actor used {observations['scripted_actor_calls_per_turn']:.2f} decisions per user message and {tool_calls_per_case:.3f} tools per case across 80 cases. This anchors the central assumption of five actor calls. Live actors may take different paths. The unaffected control serialized 3,568,584 input bytes across 734 decisions. Token counts and prices for real actors will be measured in the balanced first block. [Fixture receipts](../testing/bench/results/workbench-v2/offline-summaries.json)",
        "",
        "A second estimate replays the number of actor decisions for each of the 80 completed scripted control paths. Native input uses each case's measured serialized bytes and the o200k token-to-byte ratio from ten trained acceptance pairs. On that panel Harrier issued 48 messages at 70 tool opportunities. The advised increment is derived from the observed 104,674 versus 116,334 o200k tokens over 90 decisions. For Claude Code, the measured silent wire overhead on those same ten cases is converted with the same proxy ratio. The calculation keeps 220 assumed output tokens per call; actual model outputs, paths, SDK overhead and provider tokenization remain unknown. [Trained acceptance](workbench-acceptance.md) · [Claude Code wire measurements](claude-agent-sdk.md)",
        "",
        "| Design | Actor calls at scripted path lengths | Illustrative USD at those path lengths |",
        "|---|---:|---:|",
        *[
            f"| {key} | {s['fixture_path_sensitivity']['requests']:,} | {dollar(s['fixture_path_sensitivity']['usd'])} |"
            for key, s in payload.items()
        ],
        "",
        "| Design | Central input / output tokens | Permitted actor decisions | Central traffic at endpoint min / median / max | First balanced block, central estimate |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, s in payload.items():
        c = s["scenarios"]["central"]
        r = s["central_endpoint_sensitivity_usd"]
        b = s["first_block"]
        lines.append(
            f"| {k} | {c['input_tokens']:,} / {c['output_tokens']:,} | {s['max_actor_decisions']:,} | {' / '.join(dollar(r[v]) for v in ('minimum', 'median', 'maximum'))} | {b['episodes']} episodes; {b['requests']:,} calls; {dollar(b['usd'])} |"
        )
    lines += [
        "",
        "Endpoint sensitivity holds token usage constant and reprices the same requests across available standard tool-capable routes for each actor. The two Claude actors use the fixed first-party route in each framework. Endpoint medians carry equal weight and do not estimate traffic shares. The decision ceiling supposes both user turns reach the harness limit of 12 decisions. Infrastructure retries and unacknowledged calls require separate accounting.",
        "",
        "At the control fixture tool count per episode and each trained checkpoint’s previously measured T4 median per observation, advisor forwards alone would occupy "
        + ", ".join(
            f"{key} {s['illustrative_t4_advisor_hours']:.2f} h"
            for key, s in payload.items()
        )
        + ". This calculation excludes downloads, repeated model loads, provider waits and the participant site. Longer API schemas and cold caches change latency. Plan CUDA availability separately for the 4B and 8B checkpoints. [Per-checkpoint latency](training-results.md)",
        "",
        "## Recommended comparisons",
        "",
        "1. On all cases, compare silence with Harrier 0.6B in the native loop across Qwen 9B, Qwen 27B, DeepSeek Flash, GPT Terra and Claude Haiku. This panel probes actor dependence.",
        "2. Use Claude Haiku on all cases in all four frameworks with the same two conditions. The native Haiku results serve both comparisons. This holds the actor constant across frameworks.",
        "3. With native Qwen 9B, compare the four sizes and the 270M variant without strategy embeddings. The 270M reference here is the matched retrain. This tests the main architectural surprise from the offline study at a low actor price.",
        "4. Use Claude Sonnet with native and Claude Agent SDK on two preselected cases per family. Report this narrow strong-actor panel separately.",
        "",
        "Case order is frozen by a hash of the public case ID, and every block includes each family. Selection is independent of test outcomes. The block number rotates the order of conditions within each actor/framework. The paid study can start with one balanced block to measure actual provider tokens, latency, missing usage and costs before continuing the same study directory. Use the first block to check routing, receipts and spend. Keep its tasks in the final analysis when continuing the frozen design; changing the grader, model or case mix after viewing outcomes requires a new study identity and an untouched evaluation panel. The single primary contrast is the paired change in two-turn complete-task success for native Qwen 9B with Harrier 0.6B versus silence on all 80 cases. This tests the supervisor’s hypothesis about modest-sized actors. All other contrasts are secondary, with their own denominators. Report wins, harms, ties, missing pairs, cost per success, per-family outcomes and task-cluster intervals. Reusing the control induces dependence between contrasts. One repeated seed or a repeated framework does not generate additional task families.",
        "",
        "| Actor in the recommended study | Central actor requests | Estimated USD |",
        "|---|---:|---:|",
        *[
            f"| {actor} | {r['requests']:,} | {dollar(r['usd'])} |"
            for actor, r in payload["recommended"]["by_actor"].items()
        ],
        "",
        "Two cases per family are assigned to the Sonnet comparison, so the first two blocks include all of its charges. Extrapolate the first-block invoice separately for each actor and condition.",
        "",
        "## Ability to detect small changes",
        "",
        "Illustrative two-sided exact McNemar power at 5% significance, assuming independent tasks and a 20% chance that the two arms disagree. Values integrate over the number of discordant trials. Similar cases within each family, provider routing and multiple model contrasts affect real sensitivity. The illustration uses one actor, harness and paired contrast.",
        "",
        "| Paired cases | +5 pp | +10 pp | +15 pp |",
        "|---:|---:|---:|---:|",
    ]
    for size, vals in power.items():
        lines.append(
            f"| {size} | " + " | ".join(f"{p:.1%}" for p in vals.values()) + " |"
        )
    lines += [
        "",
        f"For a confirmatory experiment targeting +5 pp, a paired normal approximation at the same discordance and 80% power requires about {approximate_pairs['0.05']} independent cases for one contrast. At +3 pp the approximation gives {approximate_pairs['0.03']}. Within-family correlation would increase these requirements. A follow-up should first freeze a new, independently authored panel, use additional domains and measure discordance in a blinded pilot. Generating new IDs or changing amounts within the existing ten families does not supply independent workflows. These additional cases and their costs are outside the current Workbench v2 estimates.",
        "",
        "## Reproduce the plan",
        "",
        "```sh",
        "python -m testing.bench.plan_v2 --dry-run --profile recommended",
        "python -m testing.bench.plan_v2 --dry-run --profile full-four",
        "python -m testing.bench.plan_v2 --dry-run --profile all-nine",
        "python scripts/pretest_budget.py",
        "```",
        "",
        "For a subsequently approved study use the selected profile with `--execute --stop-after-block 1 --output runs/study-v2`. Continuing with the same profile, directory and `--resume` reuses recorded cases. [Machine-readable budgets](../testing/bench/results/pretest-budget-v2.json) · [Planned contrasts](../configs/study-v2.json) · [Kaggle host preparation and journal recovery](workbench-kaggle-host.md)",
    ]
    (ROOT / "docs/openrouter-budget-v2.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
