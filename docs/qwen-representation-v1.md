# What survives in the Qwen 8B context representation?

Version 1, 1 December 2026. A separate GPU run checks which observed failures can already be traced to identical model inputs and which occur downstream of distinguishable context vectors. The previous Qwen experiment kept token digests and rankings. This experiment records the actual 4,096-dimensional embeddings for independent verification. [First experiment](qwen-capacity-v1.md)

**Result.** With either original or adapted Qwen 8B, the visible target distinction could be recovered in all 12 short pairs and all 12 middle-1,024 pairs by comparing the assignment of the two known target schemas. At middle-384 the two raw vectors matched exactly in all 12 pairs under both encoders. On the controlled six-tool catalogue the trained head selected `inspect_offer` throughout. Moving to a larger model would not fix the middle-384 input collision. For visible requests, this checkpoint already encodes information about the requested tool that its final operational ranking does not reliably use.

## Frozen probe

We use the original Qwen3-Embedding-8B release in the exact NF4 inference configuration of the trained TCIN checkpoint. Each state is encoded twice. **Original** disables the context LoRA. **Adapted** enables the trained context LoRA. Both receive the same TCIN instruction, tokenizer, visible token IDs and last-token L2 normalization. Both rank exactly the same released frozen tool-schema vectors. The third comparison is the original trained TCIN head marginalized over its predicted strategies on the matching states. The cosine methods bypass the learned projections, cross-attention, heads and gate. The original model is used with TCIN's prompt, token budget and quantization. Its published full-precision benchmark scores describe a different operating point.

We selected all 24 observed calls from API-Bank and all 35 from ToolACE, preserving every real candidate in their catalogues. Scores use only the post-observation prefix available before the labelled action. MRR and Recall@3 are calculated among real APIs. The paired MRR intervals resample complete dialogues, with 3,000 draws and seed 8317. There is no fitted threshold, classifier or external-label calibration in this probe.

For controlled inputs we use all 12 opposing-intent pairs in short, middle-384 and middle-1024 conditions. Two domains repeat the six pairs among four read-only intents. The limit of 1,024 admits the entire 584–586 token history. All 72 controlled inputs are encoded individually in each adapter mode, including the two members of each hidden-middle collision. Frozen schemas comprise 175 distinct serialized descriptions across the whole run.

For each pair we compute cosine distance between the two normalized context embeddings. We upcast the stored vectors to float64, normalize again and calculate half the squared Euclidean distance. For unit vectors this equals one minus cosine similarity and remains stable for nearly equal vectors. A distance above zero shows detectable variation. To test its direction we rank the real tools by context–schema cosine. A second diagnostic offers only the two user-requested endpoints and compares the correct joint assignment with the swapped assignment. Each wins if its two cosine scores have the larger sum. Exact ties receive half credit. This paired probe has access to the two candidate endpoints and measures alignment with the specified intent; only the full-catalogue ranking describes a deployable choice. No weights or thresholds change.

## Observed-call retrieval

| Frozen 8B path | API-Bank MRR | API-Bank hits @1 / @3, of 24 | ToolACE MRR | ToolACE hits @1 / @3, of 35 |
|---|---:|---:|---:|---:|
| Original context cosine | .685 | 13 / 19 | .541 | 6 / 33 |
| Context LoRA cosine | .325 | 4 / 8 | .415 | 0 / 34 |
| Trained marginal ranking | .037 | 0 / 0 | .652 | 14 / 35 |

On the 53-tool API-Bank catalogue, every one of the 24 calls had a better reciprocal rank with the original context cosine than with the marginal ranking, paired Δ MRR +.648 [+.493, +.796]. Holding the scoring rule and schema vectors fixed, disabling the context adapter added .360 [.159, .541] MRR. With the adapter held fixed, the cosine ranking still exceeded the full decision path by .288 [.171, .424]. All candidate APIs were previously unseen by training name. This locates two observable losses in this particular transfer setting.

On ToolACE the ordering changes. Original cosine minus trained marginal MRR was −.111 [−.234, +.021], and adapted cosine minus trained marginal was −.237 [−.331, −.142]. Here the trained ranking improves over cosine applied to its own context representation. Both independent databases contain recorded next calls and have different catalogue sizes and task distributions. A universal cosine fallback would discard learned behavior that helps on ToolACE.

## Opposing intent probes

| Visible context | Encoder | Pairs with nonzero distance | Median cosine distance | Correct / tied / wrong assignments | Independent two-choice accuracy | Full-catalogue top-1 |
|---|---|---:|---:|---:|---:|---:|
| Short | Original | 12 / 12 | .0754 | 12 / 0 / 0 | 19 / 24 | 9 / 24 |
| Short | Adapted | 12 / 12 | .1936 | 12 / 0 / 0 | 20 / 24 | 7 / 24 |
| Middle, 384 | Original | 0 / 12 | .0000 | 0 / 12 / 0 | 12 / 24 | 6 / 24 |
| Middle, 384 | Adapted | 0 / 12 | .0000 | 0 / 12 / 0 | 12 / 24 | 6 / 24 |
| Middle, 1,024 | Original | 12 / 12 | .0792 | 12 / 0 / 0 | 18 / 24 | 9 / 24 |
| Middle, 1,024 | Adapted | 12 / 12 | .1350 | 12 / 0 / 0 | 16 / 24 | 6 / 24 |

The paired assignment uses the relative contrast between two opposing requests and both allowed targets; the independent two-choice prediction scores each request on its own. In the 384-token middle condition the forced joint assignment always ties because its context vectors are identical. In the independent two-choice scoring the two requests have the same ordering, giving one correct out of each pair except for a possible score tie. The operational six-tool list is a harder test. The trained head scores 6/24 in every placement and fails to choose different top tools within any pair. A positive vector distance alone would merely show sensitivity to wording. The successful, directed assignment shows semantic alignment with the specified candidate schemas. It does not show perfect standalone intent recognition, which is why the independent two-choice and full-catalogue results are given separately.

The read-only service prompts reuse four intentions and neutral repeated observations, so the 12 pairs do not represent 12 independently sampled real-world task types. This study does not isolate a particular head weight, projection, or attention layer within the learned decision path. It supports improving training catalogue coverage and testing how the ranking heads use observed constraints before committing the project to a larger backbone.

## Reproduction

The Kaggle notebook stores context vectors from both passes and frozen schema vectors in `vectors.npz`, along with an ordered schema/index mapping. The independent collector checks all 131 state IDs, reference endpoints, schema bytes, checkpoint hashes and token hashes against the earlier head predictions. It recomputes cosine scores, ranks, distances and paired margins from the recorded vectors. Raw vectors stay with the downloaded run under `outputs/qwen-representation-v1/v1/output/`. The Git-sized results include scores, endpoint ranks and measurements for each labelled pair. [Evaluation code](../testing/bench/qwen_representation.py) · [Verification code](../scripts/collect_qwen_representation.py)

[Kaggle version 1](https://www.kaggle.com/code/denismuradyan/tcin-qwen-representation-v1/versions/1) · [Executed notebook](../notebooks/executed/tcin-qwen-representation-v1-v1.ipynb) · [Machine-readable geometry, ranks and intervals](../testing/bench/results/qwen-representation-v1/)
