# What changed when we added TCIN

All 144 combinations completed the same 80 two-turn Workbench scenarios. The full audit regraded 21,485 recorded turns and checked 11,520 terminal receipts, including 2,440 early actor stops. A strict pass requires success on both turns. A stop counts as a failure. We retained the first registered observation in every original cell. The 653 selected repeats stay outside the primary table.

## Paired results

A gain means that only the advised episode passed. A loss means that only the silent control passed. The same control can enter three contrasts.

| Condition | Passes out of 2,880 | Pass rate | Gains | Losses | Difference in percentage points | Family bootstrap 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Silent control | 552 | 19.17% | | | | |
| Harrier 0.6B | 559 | 19.41% | 105 | 98 | +0.24 | -0.69 to +1.22 |
| Qwen3 4B | 551 | 19.13% | 103 | 104 | -0.03 | -0.83 to +0.80 |
| Qwen3 8B | 587 | 20.38% | 123 | 88 | +1.22 | -0.28 to +3.09 |

Qwen3 8B had the largest observed gain. Its 35 additional passes came entirely from two actors in aggregate. Qwen3 14B went from 22 to 42 passes out of 320. Qwen3 32B went from 45 to 60. Across the other seven actors the totals were 485 out of 2,240 in both conditions. There were gains and losses within this group, including 5 fewer passes for GLM. Across the four newly added actors the 8B and control totals were both 187 out of 1,280.

All four harnesses had positive point estimates for 8B. Native gained 19 passes, LangGraph 7, Claude Code 6 and Codex CLI 3, each over 720 pairs. Each family interval includes zero. These are comparisons of the restricted harness configurations in this experiment.

The strongest claim supported by these data is a possible interaction between actor and advisor. The net effect does not increase consistently with advisor size. One useful next analysis is to inspect the 123 gains and 88 losses blind to condition, focusing on what changed after advice. Independent stochastic generations can disagree even without an intervention. The counts alone cannot attribute each divergence to TCIN.

## Interpretation and checks

The original registered contrast was Harrier with Qwen3 14B in Native. It yielded 8/80 versus 5/80, a difference of +3.75 points with a family interval from -2.50 to +12.50. We selected the expansion after inspecting the first collection. Expanded contrasts and actor subgroups are exploratory. There are only ten scenario families. Intervals resample those families, and the many subgroup comparisons have no multiplicity adjustment. The same scenarios recur across conditions. Some paired controls were collected earlier.

The strict grader checks the final state, permitted changes, evidence and response contract. Some calendar tasks require an undocumented empty identifier. The accepted action vocabulary can also reject plausible answers. Preserve the frozen scores. An exploratory vocabulary relaxation changes the 8B comparison to 728 versus 691, a net gain of 37. The state component alone changes from 1,788 to 1,790. The write component changes from 1,814 to 1,812. Broad claims about better tool execution would go beyond this evidence.

We switched the remaining GLM requests to qualified SiliconFlow FP8 after repeated Near AI rate refusals. Eight episodes include delivered decisions from both providers. Removing the whole affected GLM scenario leaves 2,876 pairs and the same 35 net gains for 8B. The earlier DeepSeek provider change and hardware changes remain recorded. See the [collection history](variant-a-extension.md).

## Cost and latency

The extension used 48,311 physical requests including 137 qualification calls. The key counter and ledger agree on USD 11.955475705. The accounting reserve on 44 unresolved historical charges within the extension is USD 2.676992. Exposure is USD 14.632467705 against the separate USD 36 working limit and USD 40 hard limit. All episodes have terminal outcomes. The reserves reflect uncertain billing on failed attempts. The combined ledger including the earlier study, probes and repeats records USD 20.381481766064 in confirmed charges.

The 8B condition used 17,191 sends across primary cases versus 16,805 in control. Confirmed API cost per episode was about USD 0.001706 versus USD 0.001580. These figures exclude local compute and unresolved charges. During the extension, median prediction times on Metal were 0.102, 0.503 and 0.900 seconds in ascending advisor size. Median client waits on cache misses were 5.798, 5.970 and 6.706 seconds. Queueing dominated at this concurrency. These times should be reported separately.

The archive checks also compared predictions for 1,605 state IDs shared with earlier collection. Full prediction records differed for 983 IDs. Feedback text differed for 42 and the chosen strategy differed once. Intervention decisions and tool selections agreed throughout. We kept the original observations and device provenance.

The frozen Harrier tokenizer matches the distributed pre-tokenizer. An offline check of the optional Mistral regex change altered 7 of 7,139 distinct cached context token sequences after clipping and none of the 19 tool texts. We retained the original tokenizer. The larger context limitation deserves attention. Of those 7,139 strings, 6,620 exceeded the 384-token encoder input. This audit counts input changes only.

[Full paired tables](variant-a-expanded-results.md) · [Costs and latency](variant-a-expanded-operations.md) · [Original diagnostics](variant-a-diagnostics.md)

## Reproducing the audit locally

The private study directory contains the SQLite databases, CSV, receipts and prediction evidence. With that directory in place, these commands read saved results without purchasing model calls.

```sh
python -m scripts.variant_a_extension_report --output runs/variant-a-v1/extension/analysis --require-complete
python -m scripts.variant_a_extension_operations --output runs/variant-a-v1/extension/analysis
python -m scripts.variant_a_extension_archive --verify runs/variant-a-v1/extension/private-final.zip
```
