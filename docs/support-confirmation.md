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

To rebuild the archive for the registered private notebook, restore the frozen confirmation corpus and the original API-Bank catalogue at their recorded digests. The consumer CLI below verifies the kernel's output locally after download.

```bash
.venv/bin/python -m testing.bench.support_confirmation --freeze
.venv/bin/python scripts/prepare_support_confirmation.py
.venv/bin/kaggle kernels output denismuradyan/tcin-8b-support-confirmation/1 \
  -p outputs/support-confirmation/v1 --page-size 100 -q
.venv/bin/python scripts/collect_support_confirmation.py --version 1
```
