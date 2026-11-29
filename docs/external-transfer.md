# External transfer to API-Bank

The full 270M checkpoint missed the recorded next endpoint in its first five suggestions on all 24 call-positive states. BM25 reached 43.8% tie-aware Recall@5 on those same states. TCIN also selected a real endpoint on all 172 no-call states. This experiment provides direct negative evidence for zero-shot next-tool ranking on this API-Bank slice.

## Question and data

Can the frozen Harrier 270M TCIN rank previously unseen API names after an actual recorded observation? API-Bank's evaluation dialogues give us human-authored sequences of user messages, assistant messages, tool calls and returned values. We use the level-one dialogues surrounding multi-call tasks. The authors annotated simulated interactions. The original paper covers 314 dialogues and 753 calls across its entire evaluation suite. [Li et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.187/) · [Pinned upstream release](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf/api-bank) · [Local transformation and upstream license](../data/api-bank/README.md)

From 214 level-one files, 121 contain two or more calls. Grouping by normalized opening user message leaves 106 distinct opening groups. A deterministic sample assigns 80 groups to evaluation and reserves 26 for one frequency prior. Every post-observation prefix from a selected evaluation dialogue is scored, including the final observation. Across 196 states, 24 have a next call in the same user turn, spanning 23 dialogues and 13 endpoints. The remaining 172 states end in a user reply or the end of the dialogue without another call. Final observations naturally increase the frequency of this outcome. All 53 catalogue names are absent from the training corpus under exact and punctuation/case-normalized matching. Similar operations may occur under other names, and exposure to public API-Bank during backbone pretraining is unknown.

## What the scores mean

For every state, all methods receive the same catalogue of 53 real schemas. The supervised checkpoint receives just the observed prefix and the schemas. Examples share neither a future-dependent shortlist nor a gold strategy. TCIN marginalizes over the four predicted strategies. The policy-conditioned variant ranks tools under its own most probable strategy. The learned feedback gate is recorded separately and has no role in the retrospective ranking. A reference of `NO_TOOL` is a prediction that the transcript contains no further call before the next user message.

BM25 applies the project's existing lexical retriever to the available schemas. It assigns a zero score to `NO_TOOL` when any lexical match exists. The frequency prior orders candidates using 66 observations in 26 disjoint API-Bank dialogues. Only that baseline sees in-domain counts. The constant no-call baseline assigns equal scores to all actual endpoints below `NO_TOOL`. MRR and Recall@k average over permutations inside an exact score tie. Top-1 and binary call detection use an alphabetical tie break. All reported model outputs come from the original full 270M checkpoint and its validation-selected calibration. The source data remain entirely outside the two TCIN training corpora.

We also estimate uncertainty for the difference in MRR between marginal TCIN and each baseline on the call subset. A paired percentile bootstrap resamples whole call-bearing dialogues with replacement, scoring all their call states in each draw (5,000 draws, seed 42179). Intervals are descriptive and unadjusted for the three comparisons.

## Measured results

The Kaggle CPU run produced predictions for all 196 states. The collector independently recomputed every table entry from the saved rank intervals and top-five lists. Each method ranks 54 alternatives including the no-call option.

### All 196 states

| Method | MRR | Recall@1 | Recall@3 | Recall@5 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TCIN, marginalized | 0.032 | 0.0% | 0.0% | 0.0% | 0.0% |
| TCIN, predicted strategy | 0.032 | 0.0% | 0.0% | 0.0% | 0.0% |
| BM25 | 0.046 | 0.5% | 3.2% | 5.4% | 0.5% |
| Support frequency | 0.900 | 87.8% | 91.3% | 92.3% | 87.8% |
| Always NO_TOOL | 0.886 | 87.8% | 88.2% | 88.7% | 87.8% |

### 24 states with an observed next call

| Method | MRR | Recall@1 | Recall@3 | Recall@5 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TCIN, marginalized | 0.036 | 0.0% | 0.0% | 0.0% | 0.0% |
| TCIN, predicted strategy | 0.037 | 0.0% | 0.0% | 0.0% | 0.0% |
| BM25 | 0.222 | 4.2% | 26.4% | 43.8% | 4.2% |
| Support frequency | 0.182 | 0.0% | 29.2% | 37.5% | 0.0% |
| Always NO_TOOL | 0.067 | 0.0% | 3.8% | 7.5% | 0.0% |

### 172 states with an observed no-call

| Method | MRR | Recall@1 | Recall@3 | Recall@5 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TCIN, marginalized | 0.031 | 0.0% | 0.0% | 0.0% | 0.0% |
| TCIN, predicted strategy | 0.031 | 0.0% | 0.0% | 0.0% | 0.0% |
| BM25 | 0.022 | 0.0% | 0.0% | 0.0% | 0.0% |
| Support frequency | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% |
| Always NO_TOOL | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% |

### Call detection

| Method | Predicted no-call | No-call recall | No-call precision | Call recall |
| --- | ---: | ---: | ---: | ---: |
| TCIN, marginalized | 0/196 | 0.0% | undefined | 100.0% |
| TCIN, predicted strategy | 0/196 | 0.0% | undefined | 100.0% |
| BM25 | 0/196 | 0.0% | undefined | 100.0% |
| Support frequency | 196/196 | 100.0% | 87.8% | 0.0% |
| Always NO_TOOL | 196/196 | 100.0% | 87.8% | 0.0% |

For marginal TCIN, six names account for all 196 top-ranked decisions. `GetToday` leads on 121 states, `GetUserToken` on 31 and `BookHotel` on 28. None of these three is a positive reference anywhere in this panel. The target-frequency baseline and constant no-call baseline both get every top-1 point from the 172 no-call states. Their difference in MRR reflects the ranking below first place.

For the 23 call-bearing dialogues, paired MRR differences for marginal TCIN are shown below. Intervals reflect the variation across the sampled dialogues.

| Baseline | Δ MRR on observed calls | 95% interval |
| --- | ---: | ---: |
| BM25 | -0.185 | [-0.287, -0.112] |
| Support frequency | -0.146 | [-0.212, -0.083] |
| Always NO_TOOL | -0.031 | [-0.037, -0.024] |

[Predictions and summaries](../testing/bench/results/external-transfer/) · [Executed notebook](../notebooks/executed/tcin-api-bank-transfer-v1.ipynb) · [Private Kaggle notebook](https://www.kaggle.com/code/denismuradyan/tcin-api-bank-transfer)

## Limits

TCIN was trained to recommend corrective actions. This test measures agreement with the observed choice of a dialogue author. Those objectives can diverge. The reference identifies one recorded next API within the current user turn. Ranking it does not demonstrate that the predicted API would achieve the user's goal, that alternative calls would fail, or that feedback improves an acting LLM. The experiment contains no tool execution, agent rollout, online feedback, or official API-Bank execution scoring. Target support is sparse. Eight targets occur only once. Repeated scenarios may survive grouping when their opening messages are paraphrased. The composition of this level-one, multi-call subset limits generalization to the full benchmark.

## Reproduction

Restore the two training corpora and rebuild the external panel using the commands in the [data card](../data/api-bank/README.md). Package the private CPU job with `python scripts/prepare_external_transfer.py`. Its pinned trained adapter, heads and checkpoint manifest are verified before retrieving the base encoder. The encoded input payload contains the frozen prefixes and catalogues. It contains no runnable service modules or training weights. Run `python scripts/collect_external_transfer.py --version 1` to fetch the exact executed notebook and recheck every state ID, context digest, model digest and aggregated metric.
