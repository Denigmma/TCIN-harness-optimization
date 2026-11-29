# Service World

Original, MIT-licensed simulation and replay dataset for TCIN pipeline validation. The frozen actor is an intentionally fallible, scripted stochastic policy, not a language model. Results cannot establish an effect on OpenRouter actors. No external service or participant data was used.

The simulator contains 12 synthetic catalogue domains with the same tool signatures. Eight domains supply training states, two validation, and two test. These are held-out domain names and inventories, not held-out API families. Each request asks for a quote, booking, replacement or abstention, subject to fees, availability and a feature constraint. Unwanted writes fail the grader. Six post-tool checkpoints cover insufficient observations, recovery after an unavailable offer and states with enough evidence. One original request can contribute multiple checkpoints. Evaluation uncertainty must be grouped at least by request.

The generator clones each state, selects one soft suggestion or the empty control, then executes the resulting actions, without restricting the tool catalogue. At each draw the proxy can ignore the suggestion. Shared seeds across arms couple policy randomness. The proxy-v2 compliance draw is independent of its next-action draw. Each branch records its executed tool calls, answer, writes and programmatic outcome. Offline pair weights are observed differences in success rate across three repeats; ties add no preference pairs. Each of the five intervention effects is also recorded against the matched empty control; positive, zero and negative differences are retained. Strategy labels select a winning proxy arm with a milestone-based tie break; tied tools for the chosen strategy can all be positive. The aspect vector is weak supervision from simulator milestones and errors. Several aspects are correlated by construction. GATHER and REPLAN variants of the same tool can be indistinguishable to this proxy. This dataset cannot establish that strategy conditioning improves an LLM.

Run from the repository root:

```sh
PYTHONPATH=src python testing/bench/collect_branches.py --seeds 1 --repetitions 3
```

This release contains 288 states and 5,184 completed branches including fresh no-feedback controls. Across the 1,440 estimated intervention effects there are 39 positive, 1,139 zero and 262 negative contrasts. Each estimate is based on three seeds and should be interpreted as noisy proxy supervision. Original results are in `original/branch-runs.jsonl` and training records in `annotated/records.jsonl`. The Python generator under `testing/bench/` and simulator under `src/tcin_harness/` preserve exact construction. There are no generative prompts for this procedural source.
