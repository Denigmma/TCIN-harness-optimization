"""Measure CLI prompt overhead on fixed archived decisions, with no upstream client."""

import argparse
import copy
import json
import os
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory

from tcin_harness import run_turn, workbench
from tcin_harness.claude_wire import PREFIX, compact

from .run_v2 import DATA, corpus
from .variant_a_runner import ChatActor, arm_dir

ACTOR = "anthropic/claude-haiku-5.5"
HARNESS = "claude-agent-sdk"


def visible_size(body, tokenizer):
    """Count serialized public Chat fields with one constant local proxy tokenizer."""
    body = {
        **body,
        "messages": [
            {k: v for k, v in message.items() if not k.startswith("reasoning")}
            for message in body["messages"]
        ],
    }
    return len(tokenizer.encode(compact(body).decode(), add_special_tokens=False).ids)


class Recorded:
    """Return the next archived public action and its original provider fields."""

    max_output_tokens = 1536

    def __init__(self, turn, tokenizer, stats):
        self.tokenizer = tokenizer
        self.stats = stats
        history = turn["history"]
        start = max(i for i, m in enumerate(history) if m["role"] == "user")
        self.choices = deque(
            (history[:i], copy.deepcopy(m))
            for i, m in enumerate(history)
            if i > start and m["role"] == "assistant"
        )
        self.tools = workbench.schemas(turn["state"])

    def post_chat(self, body):
        before, message = self.choices.popleft()
        native = ChatActor(self, ACTOR).body(before, self.tools)
        self.stats["calls"] += 1
        self.stats["native_visible_tokens"] += visible_size(native, self.tokenizer)
        self.stats["claude_visible_tokens"] += visible_size(body, self.tokenizer)
        for call in message.get("tool_calls", []):
            call["function"]["name"] = PREFIX + call["function"]["name"]
        return {
            "choices": [
                {
                    "message": message,
                    "finish_reason": "tool_calls"
                    if message.get("tool_calls")
                    else "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0},
        }


def measure(study, tokenizer):
    """Use the first scenario of each family in two matched Native arms."""
    manifest, cases, _ = corpus(DATA)
    report = {}
    for condition in ("silence", "harrier-0.6b"):
        stats = Counter()
        for family in manifest["families"]:
            ident = family + "-01"
            case = cases[ident]
            path = (
                arm_dir(study, ACTOR, "native", condition)
                / "receipts"
                / (ident + ".json")
            )
            original = json.loads(path.read_text())
            history, state = [], case["world"]
            for prompt, turn in zip(case["messages"], original["turns"], strict=True):
                provider = Recorded(turn, tokenizer, stats)
                expected = [e for e in turn["trace"] if e["event"] == "tool"]
                hints = deque(e.get("advisor") for e in expected)
                result = run_turn(
                    message=prompt,
                    state=state,
                    history=history,
                    actor_id=ACTOR,
                    harness_id=HARNESS,
                    actor_override=ChatActor(provider, ACTOR),
                    advisor=(lambda _, queue=hints: queue.popleft())
                    if condition != "silence"
                    else None,
                )
                observed = [e for e in result["trace"] if e["event"] == "tool"]
                if (
                    result["status"] != "completed"
                    or provider.choices
                    or result["answer"] != turn["answer"]
                    or observed != expected
                    or result["state"] != turn["state"]
                ):
                    raise ValueError(f"Changed replay at {ident}/{condition}")
                state, history = result["state"], result["history"]
                stats["turns"] += 1
                stats["tools"] += len(observed)
                stats["hints"] += result["metrics"]["feedback_messages"]
        report[condition] = dict(stats)
    return report


def main():
    """Prepare an isolated registry, ignoring any live credentials in the shell."""
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/variant-a-v1"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(
            "local_inference/artifacts/models/qwen3-8b/backbone/tokenizer.json"
        ),
    )
    args = parser.parse_args()
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ.pop("TCIN_ENABLE_LIVE", None)
    with TemporaryDirectory() as root:
        registry = Path(root) / "actors.json"
        registry.write_text(
            json.dumps(
                {
                    "actors": [{"id": ACTOR, "input_modalities": ["text"]}],
                    "harnesses": [{"id": HARNESS, "requires_budgeted_chat": True}],
                }
            )
        )
        os.environ["TCIN_ACTORS_CONFIG"] = str(registry)
        print(
            json.dumps(
                measure(args.study, Tokenizer.from_file(str(args.tokenizer))), indent=2
            )
        )


if __name__ == "__main__":
    main()
