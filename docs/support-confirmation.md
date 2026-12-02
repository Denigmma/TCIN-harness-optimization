# Confirming the 8B catalogue-size rule

The released TCIN Qwen 8B checkpoint saw 192 supervised training states with six real tools and 1,512 with fourteen. Its learned ranking marginalizes the conditional tool probabilities over the four strategy probabilities. The tested rule uses this ranking up to fourteen real candidates and switches to cosine similarity from the original frozen Qwen encoder above fourteen. NO_TOOL stays outside this candidate count. The threshold is the observed training maximum. Most smaller cardinalities in ToolACE were also absent from training. The inputs to routing are the observable context and the candidate schemas. All three ranking methods evaluate the same input. [Implementation](../src/tcin_model/support_ranker.py) · [Frozen cases, candidate lists, timings and source checksums](../testing/bench/manifests/support-confirmation-v1.json)

The intervention decision is a separate measurement. The checkpoint retains its diagnostic vector, strategy, calibrated effect estimates and native decision to stay silent. A semantic top-ranked API replaces a different real tool only when the native model was going to issue advice. The trained effect of that replacement must be positive for the new message to be sent. A native NO_TOOL recommendation keeps its original meaning and text. Raw cosine provides an ordering of real APIs. It has no native abstention score.

## Confirmatory observations

The primary contrast is the paired change in natural call-only MRR on API-Bank Level 3. Its catalogue contains 21 business APIs. There are 48 positive prefixes in 30 dialogues and 20 terminal no-call observations in 20 other dialogues. The reference label is the next recorded business endpoint. On 39 positive prefixes, a subsequent call to the upstream ToolSearcher separates the observation from that business endpoint. Nine labels describe the immediately following business call. The future discovery operation is hidden from the model. Three of the 21 Level-3 tools share a name with the earlier 53-tool catalogue. All 21 names differ from supervised training. The level, candidate inventory, sampling design and definition of the target differ from the earlier 24-call API-Bank panel. [Corpus manifest](../data/confirmation-v1/manifest.json) · [Upstream API-Bank](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/main/api-bank)

The separate ToolACE preservation check has 48 positive and 24 no-call observations from 72 dialogues. Of the 72 catalogues, 36 have two APIs, 23 have three, seven have four, three have five and three have six. Recall@3 is necessarily one for call-labelled cases with three or fewer candidates. Gold and source identity are used for sampling and grading. The ToolACE selection excludes earlier openers, dialogues, contexts and API names under the overlap rules in the manifest. The recorded next action is one demonstrated choice. Other APIs might also satisfy the user's request. [Selection and overlap checks](../data/confirmation-v1/README.md) · [Upstream ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE)

Recall@1 and Recall@3 are row-wise fractions of relevant tools recovered, averaged over labelled call observations. Each natural call in this panel has one gold API, so these fractions equal Hit@1 and Hit@3. MRR uses the reciprocal rank of the first recorded gold tool. No-call observations enter the operational analysis on their own denominator. Paired 95% percentile intervals use 5,000 dialogue-cluster resamples within source, with the original row weighting. A secondary sensitivity calculation resamples API-Bank's ten task templates. Variants from the same template can be correlated.

The natural panel has 21 candidates throughout API-Bank and two to six throughout ToolACE. Source and catalogue width therefore coincide in this panel. The paired rankings within each source test the operational rule at those observed widths. They provide no independent estimate of a threshold that optimizes performance across domains.

## Controlled boundary test

Twelve call observations from distinct source-dialogues were selected by digest, six per source. Each history has two catalogues of fourteen and fifteen real API schemas. Both retain all gold tools. The additional API is inserted at a deterministic position while the existing order stays fixed. Where the source contains fewer than fifteen candidates, real distractors are drawn from the frozen earlier API-Bank catalogue. These comparisons describe a designed perturbation in which adding a candidate and switching the ranking rule occur together. The stress pairs also occur in the natural cohort. They do not add independent dialogues to the primary result.

Warm timing uses six preselected inputs in each of four strata. Each method warms its schema cache on the same input, then the native and deployable rule run twice in counterbalanced order with CUDA synchronization. The comparison between the rule and the native checkpoint includes the additional backbone pass only on the large route. The offline audit separately requests a raw-cosine comparator for every catalogue, including small ones. The fixed panel measures retrieval and emitted advice. The effect of such advice on subsequent LLM behaviour and task completion needs an actor rollout.

## Observed retrieval

The private Kaggle notebook completed on 2 December 2026 on a Tesla T4. The same released Qwen3 8B checkpoint and tokenizer served all comparisons. Loading took 115.70 seconds. Recording all three rankings for 164 observations took 677.49 seconds, followed by the separate warm latency measurements. The local collector recovered the ranks from raw scores, checked every decision against its selected tool and predicted effect, and verified the input, checkpoint and code digests. [Executed notebook](../notebooks/executed/tcin-8b-support-confirmation-v1.ipynb) · [Kaggle version 1](https://www.kaggle.com/code/denismuradyan/tcin-8b-support-confirmation/versions/1) · [Per-state scores and advice](../testing/bench/results/support-confirmation-v1/ranks.jsonl)

| Natural source | Method | Call observations | Recall@1 | Recall@3 | MRR |
|---|---|---:|---:|---:|---:|
| API-Bank Level 3 | Native learned marginal | 48 | 3/48 | 18/48 | 0.273 |
| API-Bank Level 3 | Original cosine | 48 | 21/48 | 42/48 | 0.666 |
| API-Bank Level 3 | Catalogue rule | 48 | 21/48 | 42/48 | 0.666 |
| ToolACE | Native learned marginal | 48 | 21/48 | 44/48 | 0.667 |
| ToolACE | Original cosine | 48 | 7/48 | 48/48 | 0.545 |
| ToolACE | Catalogue rule | 48 | 21/48 | 44/48 | 0.667 |

On the primary API-Bank comparison, the rule improved MRR by **0.394**, with a dialogue-cluster 95% interval of **[0.317, 0.493]** and a ten-template sensitivity interval of [0.276, 0.582]. The recorded business endpoint rose in rank on 35 prefixes, fell on three and retained its rank on ten. In the 39 prefixes followed by discovery, MRR rose from 0.246 to 0.641 and Recall@3 from 9/39 to 33/39. On the nine direct business calls, MRR rose from 0.389 to 0.778. Both methods ranked all nine within the top three.

On ToolACE the rule preserved all 48 call rankings and all 72 feedback strings, including silence. A raw-cosine-only deployment would have sacrificed 14 top-one hits here and recovered four additional top-three hits. Forty-two of the 48 call catalogues contain at most three APIs. The four differing top-three outcomes fall among the other six calls. Across the two sources pooled with equal call counts, MRR was 0.470 for native, 0.606 for cosine and 0.666 for the rule. Source-level results retain the distinction between the two tasks. [Complete estimates, paired intervals and width breakdown](../testing/bench/results/support-confirmation-v1/summary.json)

In a secondary check restricted to the six ToolACE calls with four or more APIs, native TCIN and the rule recovered the target first on 1/6 and within three on 2/6, with MRR 0.389. Original cosine scored 2/6 and 6/6, with MRR 0.639. These six inputs show why preservation relative to the original policy can include preserving errors. At the other extreme, simply selecting the only API different from the last call would match the reference on all 24 two-tool calls. [Repeat and switch controls](support-last-tool.md)

![Mean reciprocal rank on calls and dialogue-cluster intervals for paired changes](../testing/bench/results/support-confirmation-v1/ranking-contrasts.png)

## What the agent would receive

A sent real-tool suggestion counts as a match when its named API agrees with the recorded business action. The no-call denominator consists of terminal prefixes. Advice on a terminal prefix can be counted even though its effect on task completion is unobserved.

| Natural source and next action | States | Native advice sent | Rule advice sent | Native matching real API | Rule matching real API |
|---|---:|---:|---:|---:|---:|
| API-Bank, business API | 48 | 38 | 21 | 4 | 12 |
| API-Bank, terminal | 20 | 13 | 6 | 0 | 0 |
| ToolACE, recorded API | 48 | 19 | 19 | 8 | 8 |
| ToolACE, terminal | 24 | 10 | 10 | 0 | 0 |

On API-Bank calls, nine prefixes gained a correct emitted suggestion and one lost one. Three received a correct suggestion under both policies. Precision among sent real APIs rose from 4/38 (10.5%) to 12/21 (57.1%). The rule sent advice on 27/68 API-Bank observations (39.7%), down from 51/68 (75.0%). It retained all 17 native abstentions and suppressed 24 previously emitted suggestions. On ToolACE both policies sent advice on 29/72 observations (40.3%), retained all 43 native abstentions and issued an explicit NO_TOOL suggestion on two call-labelled inputs. Both no-call strata still received real tool suggestions. These logged decisions precede any response by an LLM actor.

## The 14-to-15 boundary and its time cost

| Same 12 histories | Native MRR | Cosine MRR | Rule MRR | Rule Recall@1 | Rule Recall@3 | Sent matching real APIs |
|---|---:|---:|---:|---:|---:|---:|
| 14 real APIs | 0.333 | 0.481 | 0.333 | 2/12 | 4/12 | 0/6 sent |
| 15 real APIs | 0.329 | 0.479 | 0.479 | 2/12 | 10/12 | 0/2 sent |

Holding the dialogue fixed and adding one real distractor changed the rule's MRR by +0.146 [0.094, 0.207]. There were seven improving pairs, two worsening pairs and three ties. Under a fixed method the changes were −0.004 for native and −0.002 for cosine. Cosine already ranked these designed cases better on average at fourteen. The increase at the boundary chiefly reflects the change of ranking method. Six additional targets entered the top three, while the two top-one hits and the number of matching suggestions actually emitted stayed constant. This diagnostic leaves the best switching threshold open.

| Six warm inputs per stratum | Native median, ms | Rule median, ms | Median paired change, ms |
|---|---:|---:|---:|
| Natural, 2–6 APIs | 1,370.8 | 1,367.4 | −1.9 |
| Natural, 21 APIs | 975.2 | 1,957.9 | +982.8 |
| Controlled, 14 APIs | 1,334.9 | 1,335.8 | −0.8 |
| Controlled, 15 APIs | 1,373.3 | 2,751.7 | +1,378.3 |

The extra frozen-encoder pass approximately doubled warm advisor latency on both large-catalogue strata. Below the threshold the paired median difference stayed within two milliseconds. Each median paired change was calculated from within-input differences. The measurements cover one T4, these context lengths and warmed schema caches. An end-to-end harness measurement would also include actor generation and tool execution. [Synchronized timing samples and checkpoint hashes](../testing/bench/results/support-confirmation-v1/run.json)

## Reproduction

To rebuild the archive for the registered private notebook, restore the frozen confirmation corpus and the original API-Bank catalogue at their recorded digests. The consumer CLI below verifies the kernel's output locally after download.

```bash
.venv/bin/python -m testing.bench.support_confirmation --freeze
.venv/bin/python scripts/prepare_support_confirmation.py
.venv/bin/kaggle kernels output denismuradyan/tcin-8b-support-confirmation/1 \
  -p outputs/support-confirmation/v1 --page-size 100 -q
.venv/bin/python scripts/collect_support_confirmation.py --version 1
```
