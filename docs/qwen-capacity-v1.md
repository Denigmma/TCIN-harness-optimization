# How much does TCIN gain from an 8B encoder?

Version 1, 1 December 2026. We compared the released Qwen3-Embedding-4B and Qwen3-Embedding-8B TCIN checkpoints with their original adapters, heads and calibration. The training code, data revisions, selected epochs, per-state test labels and paired proxy continuations were checked against the saved runs. We also registered an external retrieval and context-placement comparison before submitting its Kaggle job. [Frozen evaluation panel](../testing/bench/manifests/qwen-capacity-v1.json) · [Training and proxy audit](../testing/bench/results/qwen-capacity-v1/training.json)

**Decision for the current study.** Keep 4B as the lower-latency large Qwen and 8B as the upper comparison point. The 8B checkpoint has a positive retrieval signal on ToolACE, especially on the nine nontrivial candidate lists, but it does not improve the internal or closed-loop outcomes. Both heads fail the 53-tool transfer case. Training a 12–14B fifth model on the present two-catalogue corpus has weak experimental justification. For a subsequent scale test, first establish a replicated retrieval benefit across independent, genuinely ambiguous catalogues and match the training schedule.

## The existing checkpoints

The combined test set contains 492 states from 119 distinct requests. Joint accuracy requires both the right strategy and an acceptable top tool. MRR ranks tools under the labelled strategy and includes NO_TOOL. The CIs below are descriptive 95% percentile intervals over 3,000 paired resamples of the original requests. Each retail goal contributes its constructed observations together, and each Service World request contributes its related snapshots together.

| Slice | States / requests | Joint 4B | Joint 8B | Difference, pp (8B minus 4B) | MRR 4B / 8B |
|---|---:|---:|---:|---:|---:|
| All | 492 / 119 | .868 | .848 | −2.03 [−3.64, −0.60] | .934 / .925 |
| Service World, 6 real tools | 48 / 8 | .938 | .854 | −8.33 [−16.67, −2.08] | .964 / .932 |
| Retail, 14 real tools | 444 / 111 | .860 | .847 | −1.35 [−2.93, 0.00] | .931 / .924 |
| Fit within 384 tokens | 470 / 118 | .872 | .862 | −1.06 [−2.34, +0.21] | .937 / .932 |
| Clipped to 384 tokens | 22 / 11 | .773 | .545 | −22.73 [−47.62, 0.00] | .875 / .769 |

The direct pooled change in MRR is −.009 (95% interval [−.018, −.001]). Each training source supplies one fixed catalogue. Catalogue cardinality is confounded with task source throughout training and internal testing. The large difference on the 22 clipped cases combines differences in source, history and difficulty. It cannot identify a causal effect of clipping from this slice alone. The bulk of the pooled test set has constructed retail labels. On the separate 32-state blinded review, joint agreement with Terra was 50% for both models and joint agreement with Luna was also 50% for both. [Independent rater results](retail-audit-models.md)

## Training curve and compute

| Model | Epoch | Train loss | Validation loss | Validation joint accuracy | Conditional MRR |
|---|---:|---:|---:|---:|---:|
| 4B | 1 | 1.782 | 1.257 | .804 | .901 |
| 4B | 2 | .741 | 1.236 | .826 | .903 |
| 4B | 3 | .635 | .799 | .891 | .962 |
| 8B | 1 | 1.792 | 1.634 | .728 | .841 |
| 8B | 2 | .886 | 1.429 | .793 | .903 |
| 8B | 3 | .730 | 1.133 | .815 | .914 |

Both checkpoints reached their lowest measured validation loss in the final available epoch. Between epochs 2 and 3, 8B improved its validation loss by .296 and its joint accuracy by 2.17 percentage points. Neither curve demonstrates learning saturation, and a fourth epoch or a different optimization setting could change the ordering. The validation set has 92 states. The selected epoch and the apparent rate of improvement therefore depend on a small validation sample and one training seed.

The 4B and 8B checkpoints optimize 3,789,082 and 5,067,034 parameters respectively across the LoRA adapter and task heads. The two Kaggle T4 runs had seed 42, AdamW, head and adapter learning rates .001 and .00005, an effective batch of eight, NF4 weights, 384 context tokens and 128 tokens per schema. The original 8B job accumulated individual examples. The later 4B job used a batched trainer and a microbatch of eight. Source hashes are included in the machine-readable audit. Hardware, precision and the nominal effective batch match. The encoder architecture, training implementation and numerical gradient accumulation differ, so this is a comparison of delivered systems. [4B training run](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-4b/versions/1) · [8B training run](https://www.kaggle.com/code/denismuradyan/tcin-qwen3-8b/versions/1)

The 4B run took 290.9 minutes over its three training and validation epochs, with a 5.34 GiB peak allocation. For 8B the corresponding values were 375.7 minutes and 6.81 GiB. Synchronized original test p50 / p95 times on individual states were 710 / 1,376 ms (4B) and 1,438 / 2,775 ms (8B). These measurements include the encoder and heads with the actual schema cache for the benchmark. [Original measurements](training-results.md)

## Where information is discarded

Both tokenizer files have the same SHA-256. We applied the actual instruction prefix and tokenization, then reproduced the selection of the first 128 and last 256 tokens for context inputs over 384. A long schema retains its first 42 and last 86 tokens. A larger backbone presented with the same retained IDs cannot recover a hidden distinction from those IDs.

| Split and source | States | Context tokens p50 / p95 / max | Contexts clipped | Distinct real schemas clipped |
|---|---:|---:|---:|---:|
| Train, Service World | 192 | 266 / 530 / 545 | 64 | 0 / 6 |
| Train, retail | 1,512 | 138 / 315 / 581 | 39 | 8 / 14 |
| Validation, Service World | 48 | 268 / 533 / 549 | 16 | 0 / 6 |
| Validation, retail | 44 | 226 / 385 / 412 | 3 | 8 / 14 |
| Test, Service World | 48 | 268 / 536 / 546 | 16 | 0 / 6 |
| Test, retail | 444 | 162 / 306 / 449 | 6 | 8 / 14 |

## Closed-loop behavior

Each mode used the same silent baseline of 173 successes out of 192, 48 restored Service World snapshots, four actor seeds per snapshot and eight independent requests. We paired the advised branches directly and verified the underlying silent histories. The 2,000-replicate proxy bootstrap resamples requests.

| Feedback mode | 4B success | 8B success | 8B wins / ties / losses vs 4B | 8B minus 4B, pp [95% CI] |
|---|---:|---:|---:|---:|
| Once | 176 / 192 | 175 / 192 | 1 / 189 / 2 | −0.52 [−1.56, 0.00] |
| Repeated | 182 / 192 | 180 / 192 | 3 / 184 / 5 | −1.04 [−2.60, 0.00] |

These estimates describe the released weights on a stochastic scripted actor. Real-actor feedback utility requires separately controlled live trials.

## External transfer and constraint placement

The prospective Kaggle test evaluates two complete observational panels. API-Bank provides 196 states from 80 dialogues with a fixed catalogue of 53 unseen APIs. Of these, 24 states have a recorded next call. ToolACE supplies 99 distinct dialogues and 99 catalogues of 3–6 unseen APIs, with 35 observed next-call states. The target is the next recorded endpoint in the same user turn. A call may have multiple plausible alternatives. No external API or actor is executed here. The labels were excluded from training and calibration, and these two panels had been analyzed in the earlier Harrier studies. They are new scored inputs for the Qwen checkpoints. [API-Bank protocol](external-transfer.md) · [ToolACE protocol](toolace-transfer.md)

We rank real tools by summing each strategy's conditional tool probability weighted by its learned strategy probability. Ties use tool name order. The primary metric is MRR on states with at least one recorded call. Native NO_TOOL is eligible for the separate operational call/no-call metric. The machine-readable results also report ranking under the model's single predicted strategy, Recall@3, top-1 and sensitivity to catalogue cardinality. Exact request/seed and prefix bytes are fixed for both tiers.

The controlled test uses six pairs of distinct read-only instructions in two service domains (12 paired cases, 24 labelled intents). Every pair shares its catalogue and observation history. The reference differs depending on whether the user requests the reservation list, service conditions, details of a specific offer, or the available offers. We move the same directive before, between or after repeated neutral log lines and also evaluate it without filler. The synthetic long examples have 584–586 tokens, short examples 62–64. In a separate frozen-weights diagnostic, the identical middle text is scored at a 1,024-token context limit. The models were trained at 384. Repeated notes and four intent types make this a mechanism test, with limited natural language variation.

Both paired inputs in the 384-token middle condition have the same token IDs after clipping for all 12 cases. Before inference, we hash the retained token IDs and tool schemas and reuse identical inputs once per checkpoint. This measures a deterministic input collision. For the other placements and the expanded window, all paired target distinctions survive tokenization. Correctly choosing both opposing targets requires the ranker to use that surviving distinction.

### External results

| Call-only panel | States / dialogues | MRR 4B / 8B | Difference, MRR [95% paired CI] | Top-1 4B / 8B | Recall@3 4B / 8B |
|---|---:|---:|---:|---:|---:|
| API-Bank, 53 tools | 24 / 23 | .0370 / .0372 | +.0003 [−.0063, +.0051] | 0 / 0 of 24 | 0 / 0 of 24 |
| ToolACE, 3–6 tools | 35 / 35 | .580 / .652 | +.073 [−.029, +.175] | 11 / 14 of 35 | 33 / 35 of 35 |
| ToolACE, more than three tools | 9 / 9 | .476 / .630 | +.154 [+.019, +.332] | 2 / 3 of 9 | 7 / 9 of 9 |

Table counts list 4B followed by 8B with the same denominator. In the 26 other positive ToolACE cases there are exactly three real candidates, so Recall@3 is guaranteed by construction. The nine-case subgroup is exploratory with a single digit number of independent dialogues. All 24 positive API-Bank contexts fit inside the 384-token input budget. In the separate no-call stratum, native marginalized NO_TOOL was selected correctly on 0/172 API-Bank states by each model and 2/64 ToolACE states by each. A next-tool distribution and the policy's decision to emit advice are different outputs.

### Controlled result

| Placement | Same retained IDs, pairs | Tool MRR 4B / 8B | Top-1 per tier | Pairs with both targets correct, per tier |
|---|---:|---:|---:|---:|
| Short context | 0/12 | .446 / .488 | 6/24 | 0/12 |
| Long, directive at head | 0/12 | .446 / .488 | 6/24 | 0/12 |
| Long, directive in middle | 12/12 | .446 / .488 | 6/24 | 0/12 |
| Long, directive at tail | 0/12 | .446 / .488 | 6/24 | 0/12 |
| Same middle text, 1,024 limit | 0/12 | .446 / .488 | 6/24 | 0/12 |

Both trained marginal rankings placed `inspect_offer` first on every controlled input, including short ones in which the opposing intent remained visible. Reopening the window restores the distinguishing tokens but leaves this top-ranked decision unchanged. Input clipping is a genuine visibility problem in one placement; it is insufficient to explain the trained policy's behavior on the complete panel.

The T4 job scored 415 labelled conditions and 403 distinct visible input/catalogue combinations per checkpoint. Loading weights took 66.4 s for 4B and 148.7 s for 8B, with peak allocated GPU memory of 3.74 and 4.69 GiB. Returned per-state hashes, targets, rank statistics and visible IDs were recomputed locally. [Kaggle version 1](https://www.kaggle.com/code/denismuradyan/tcin-qwen-capacity-v1/versions/1) · [Executed notebook](../notebooks/executed/tcin-qwen-capacity-v1-v1.ipynb) · [External metrics and decisions](../testing/bench/results/qwen-capacity-v1/)

![Paired MRR differences and constraint placement results](qwen-capacity-v1.png)

The independent 8B vector audit recovered the specified opposing intents from both the original and adapted representations in the visible cases. Original cosine achieved .685 MRR on API-Bank, while the learned head achieved .037. The learned head led on ToolACE. These results identify a catalogue-dependent ranking problem and a separate visibility limit; increasing backbone size alone has weak support for the present implementation. [Raw representation and schema probe](qwen-representation-v1.md)

## Larger candidates

| Released encoder | Evidence from the authors | Relevance to TCIN |
|---|---|---|
| Tencent KaLM-Embedding-Gemma3-12B-2511 | 11.76B, 3,840 dimensions, last-token pooling, 32K inputs. MMTEB mean task 72.32 and retrieval 75.66 in the authors' table. In that table Qwen 8B has 70.58 and 70.88, Qwen 4B has 69.45 and 69.60. | A plausible candidate for testing retrieval on a new catalogue. It uses a different Gemma3 text backbone, instruction format and Tencent community license. The multilingual aggregate does not measure learned tool reranking, joint actions or feedback utility. [Author model card](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511) · [Backbone configuration](https://huggingface.co/tencent/KaLM-Embedding-Gemma3-12B-2511/blob/main/config.json) |
| CodeFuse F2LLM-v2-14B | Qwen3 backbone, 5,120 dimensions, approximately 41K tokens, Apache-2.0. In Table 2, the 14B and 8B F2LLM models score 68.74 and 68.09 on multilingual MTEB, and 80.75 and 80.16 on code embedding. | The authors release an 8B sibling, data and training code. This supports a controlled same-family follow-up. The 14B technical report provides retrieval benchmark scores and leaves the TCIN effect head and real tool-use task untested. [Technical report](https://arxiv.org/abs/2603.19223) · [Author model card](https://huggingface.co/codefuse-ai/F2LLM-v2-14B) · [MTEB registry](https://docs.mteb.org/overview/available_models/text/) |

A four-bit representation alone needs roughly 5.5 GiB for 11.76B parameters or 6.5 GiB for 14B. These numbers are arithmetic lower bounds. Embeddings, scales, activations, unquantized parameters, adapter gradients and CUDA workspaces add memory. A single-T4 training estimate for either candidate needs a measured forward/backward pass, kernel compatibility checks, its native prompt/pooling implementation and a checkpoint restore. [Qwen3 embedding paper](https://arxiv.org/abs/2506.05176) · [F2LLM-v2 paper](https://arxiv.org/abs/2603.19223)
