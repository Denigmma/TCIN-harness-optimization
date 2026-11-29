# Independent test of the unknown-catalogue policy

The previous API-Bank experiment motivated a specific fallback for wholly unseen tool catalogues. We froze that rule, the internal no-call threshold, the input slice and ranking metrics before running this experiment. ToolACE had no role in choosing the checkpoint, threshold or fallback. This run uses the already-trained Harrier 270M checkpoint and reads original synthetic transcripts passively on Kaggle CPU. [ToolACE paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/663865ea167425c6c562cb0b6bcf76c7-Paper-Conference.pdf) · [Pinned upstream release](https://huggingface.co/datasets/lockon/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734)

The independent test did not reproduce the earlier API-Bank advantage for cosine ranking. On the 35 ToolACE dialogues with another recorded call, cosine achieved MRR 0.484 and learned TCIN marginal achieved 0.589. The shipped cosine rule sent the reference endpoint on 1/35 positive states. The result supports retaining this fallback as an experimental option.

## Holdout

ToolACE is an automatically generated training collection released by its authors. We reserved 99 candidate-rich synthetic user dialogues for this independent test. Of 11,300 upstream dialogues, 128 opening groups had a verified post-observation step after schema, topic and novelty filters. All 35 available distinct groups with a next call entered the positive stratum. Then 64 of 93 unused no-call groups entered the negative stratum. Each state receives its original 3–6 API schemas, including descriptions and input parameters. The panel contains 99 distinct catalogues and 398 distinct candidate names. All are unseen by normalized name in the TCIN training sets. There is no exact context digest shared with the earlier API-Bank panel. The normalized name Translate occurs in both external catalogues. [Complete filters, denominators and license](../data/toolace-transfer/README.md)

The model sees user, assistant and tool messages through the verified observation. The next recorded call in the same user turn supplies the retrospective reference. The collection contains simulated tool outputs. Schema names and lexical rules constrain coverage, and the two strata were sampled on purpose. The measured frequency of no-call examples is a property of this panel.

## Next-endpoint ranking

For the 35 dialogues with another recorded call, we rank only their original API candidates. The primary outcomes are mean reciprocal rank (MRR) and Recall@3. Each dialogue contributes once. Exact score ties use the original name in ascending order. The TCIN marginal uses predicted strategy probabilities. The policy-conditioned variant uses its most probable strategy. BM25 is the project's unchanged lexical retriever. Top-1 is descriptive.

| Method | MRR | Recall@3 | Top-1 |
| --- | ---: | ---: | ---: |
| Frozen cosine | 0.484 | 94.3% | 8.6% |
| TCIN marginal | 0.589 | 94.3% | 31.4% |
| TCIN predicted strategy | 0.600 | 94.3% | 31.4% |
| BM25 | 0.544 | 97.1% | 20.0% |

The following intervals use 5,000 paired percentile bootstrap draws over the 35 dialogues. Differences are frozen cosine minus the named comparator. Win/tie/loss describes per-dialogue MRR.

| Comparator | Δ MRR [95% interval] | Δ Recall@3 [95% interval] | Win/tie/loss |
| --- | ---: | ---: | ---: |
| TCIN marginal | -0.105 [-0.200, -0.022] | +0.000 [-0.114, +0.114] | 7/17/11 |
| TCIN predicted strategy | -0.116 [-0.216, -0.020] | +0.000 [-0.114, +0.114] | 7/16/12 |
| BM25 | -0.060 [-0.145, +0.021] | -0.029 [-0.086, +0.000] | 8/15/12 |

Twenty-six positive dialogues offer exactly three candidates, so every complete ranking retrieves the reference within three. In the remaining nine, the descriptive Recall@3 counts are Frozen cosine 7/9, TCIN marginal 7/9, TCIN predicted strategy 7/9, BM25 8/9. In all 35 positive dialogues the target differs from every endpoint in the immediately preceding tool response. Small catalogues and the limited sample reduce the precision of pairwise differences.

## Sending a recommendation

The production CatalogueAdvisor checks every schema fingerprint against its training registry. Each held-out catalogue reached the frozen-retrieval branch. The highest original-encoder cosine is its candidate. The advisor sends the candidate when this cosine is at least 0.6789755523204803 and stays silent otherwise. That threshold was fitted once on 92 internal validation states with four no-call references; just one of its 88 positive validation states passed the threshold. Four prespecified ToolACE states were also recomputed independently inside Kaggle, checking all raw cosines, top candidate and final action. The collector rechecked the threshold decision on all 99 records. The cosine row reports the actual production action. The other rows describe the top tool including the no-call alternative; for TCIN this comparator omits its separate effect-based feedback gate.

| Method | Coverage (sent/99) | Correct endpoint | Wrong endpoint | Missed call | Unnecessary call | Correct silence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen cosine | 48/99 (48.5%) | 1 | 18 | 16 | 29 | 35 |
| TCIN marginal | 97/99 (98.0%) | 9 | 24 | 2 | 64 | 0 |
| TCIN predicted strategy | 95/99 (96.0%) | 8 | 24 | 3 | 63 | 1 |
| BM25 | 99/99 (100.0%) | 7 | 28 | 0 | 64 | 0 |

A descriptive error check compares each top candidate with the preceding observed tool. Even though every one of the 35 positive references switches endpoint, cosine repeated the preceding tool 30/35 times, BM25 27/35 and marginal TCIN 13/35. This helps locate the failure on this slice. The check was added after the primary results, and its counts did not change the rule or evaluation set.

Before the gate, frozen cosine ranked the recorded endpoint first on 3/35 positive states. After the gate it actually sent the recorded endpoint on 1/35. The 64 no-call dialogues measure unwanted recommendations separately. These observational targets measure agreement with a scripted dialogue and provide no causal estimate of agent task success.

## Verification

The frozen panel SHA-256 is `a461dbae93ce4a57d54e82c3fb607648b3bc0c023f0b6d4a463dea2b731b427f`. Rebuild from the data card, package with `python scripts/prepare_toolace_transfer.py`, and verify version 1 with `python scripts/collect_toolace_transfer.py --version 1`. The verifier rechecks the model, configuration and holdout digests, candidate sets, raw scores, final actions, every paired metric and the original notebook cells. [Raw predictions and report](../testing/bench/results/toolace-transfer/) · [Executed notebook](../notebooks/executed/tcin-toolace-transfer-v1.ipynb) · [Kaggle job](https://www.kaggle.com/code/denismuradyan/tcin-toolace-transfer)
