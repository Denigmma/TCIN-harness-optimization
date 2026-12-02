# Why the trained Qwen 8B loses API-Bank retrieval

2 December 2026. **The context adapter drops 11 of the 19 API-Bank top-three hits. The trained scoring path drops the remaining eight.** Whichever request is supplied, all 24 observed calls receive the same three suggestions in the same order: `Wiki`, `Dictionary`, `DocumentQA`. None of the recorded next calls is in that list. On ToolACE the task head finds all 35 observed calls among its first three, but it also does so with the request vector set to zero. This changes what we can infer from the apparent ToolACE advantage.

## Reproducing the decision

The input consists of saved vectors from a single frozen Qwen3-Embedding-8B checkpoint, its calibrated FP32 task-head weights, the original test-state IDs and the catalogue used for each state. Both context encodings have 4,096 dimensions. One uses the original quantized backbone and the other enables its learned context LoRA. Both share the frozen tool embeddings. The 24 API-Bank calls come from 23 dialogues. ToolACE contributes 35 calls from 35 dialogues. Another 72 controlled inputs encode 12 opposing-intent pairs in three context placements. The script checks the hashes of the vectors, index, weights, earlier predictions, and the two training files against their archived manifests. Each original/adapted cosine ranking, marginal ranking, and winning-strategy ranking reproduces its archived top three and first gold rank on all 131 states. This diagnostic required a single CPU thread and the small saved heads. It performed no model fitting.

For operational real-API retrieval, the score of tool *u* is the sum of *p(strategy | state) × p(u | strategy, state)* over the four strategies. The tool softmax includes the learned `NO_TOOL` sentinel. We remove the sentinel only when ranking the real API candidates for these observed-call metrics. The intervention gate and the operational choice from the most likely strategy are examined separately below. [Earlier GPU representation audit and intervals](qwen-representation-v1.md) · [Task-head code and training objective](../src/tcin_model/network.py)

| Ranking path | API-Bank top-1 / top-3 of 24 | API-Bank MRR | ToolACE top-1 / top-3 of 35 | ToolACE MRR |
|---|---:|---:|---:|---:|
| Original context cosine | 13 / 19 | .685 | 6 / 33 | .541 |
| Context LoRA cosine | 4 / 8 | .325 | 0 / 34 | .415 |
| Cosine between the two learned 128-D projections | 0 / 0 | .038 | 8 / 32 | .530 |
| Cosine after the context also passes set attention and layer norm | 0 / 0 | .038 | 8 / 32 | .520 |
| Trained head, original context vector supplied | 0 / 0 | .038 | 15 / 35 | .657 |
| Trained head, adapted context as deployed | 0 / 0 | .037 | 14 / 35 | .652 |
| Trained head, another request drawn from the same source | 0 / 0 | .038 | 13 / 34 | .626 |
| Trained head, zero context vector | 0 / 0 | .038 | 15 / 35 | .667 |
| Trained head, subtract zero-context logits | 0 / 0 | .035 | 9 / 33 | .567 |

The first two rows isolate how the adapter changes cosine retrieval. Switching from an original top-three hit to a miss occurred on 11 calls. Eight remained hits and five remained misses. Feeding the original context into the trained head separately checks whether simply bypassing the adapter would repair the deployed ranking. This also produces zero hits. The two intermediate cosine probes read the independently trained role projections as a shared metric space. They were trained for a concatenation-based MLP. A poor value in that probe alone cannot establish that the 128-dimensional representation has lost the relevant information.

## How much of the order follows the request?

On API-Bank every call has the same 53 available tools. Original cosine produces 13 different top choices and 24 distinct complete rankings. The deployed head produces a single top choice, a single ordered top three and 21 distinct complete rankings. Its median gold position is 36.5 of 53, compared with 1 for original cosine and 5 for adapted cosine. Every row conditioned on a fixed strategy also has zero top-three hits. Even an oracle allowed to choose the highest-ranking of the four rows after seeing the gold API still retrieves zero. The predicted predominant strategy was GATHER in 19 cases and REPLAN in five.

To quantify the remaining movement, we row-center the 53 scores of each request. We average each column over the 24 requests, expand that fixed vector back to all rows, and divide its squared norm by the total squared norm of the row-centered matrix. The resulting descriptive share is .659 for original cosine, .809 for adapted cosine, .869 for projected cosine and .988 for the head's log marginal probability. Mean pairwise Spearman correlations of the 53 ranks are .739, .816, .873 and .993 respectively. Scores use different units across paths. These statistics describe ordering stability on this particular catalogue.

ToolACE uses three real candidates in 26 calls, four in four calls and five in five calls. Any real-tool ranker achieves R@3 on the first 26. On the other nine, the head hits 9/9 and original cosine hits 7/9. Across all 35, replacing each request vector with the next request in a SHA-256-ordered within-source cycle keeps the deployed top choice in 26 cases. Setting the input to zero across all examples gives 15 top-one hits, compared with 14 for the true input. The zero control retains the schema names and descriptions, set attention, learned biases and the example's own catalogue. Thus schema preferences and catalogue construction alone can explain a large proportion of accuracy on this subset. This aggregate comparison is compatible with individual requests still benefiting from context.

## Isolating catalogue competition

For each of the 24 API-Bank observed calls, retain its labelled real API and sample a seeded, nested subset of the other 52 APIs. Eight deterministic orders per state give 192 dependent draws at each size. Each selected set is restored to the original order. Compare recomputing the full head on that smaller set with restricting the original 53-tool ranking to that set. Original cosine is also restricted to the same candidates. This gold-preserving analysis measures competition conditional on retaining the relevant API. It does not evaluate how a production shortlist would recover the gold.

| API candidates | Original cosine top-1 / top-3, of 192 | Recomputed head top-1 / top-3, of 192 | Recomputed MRR | Restricted original head MRR | Recompute changes top choice, of 192 |
|---:|---:|---:|---:|---:|---:|
| 3 | 182 / 192 | 36 / 192 | .521 | .522 | 5 |
| 6 | 168 / 192 | 8 / 64 | .299 | .295 | 4 |
| 14 | 149 / 188 | 0 / 10 | .134 | .133 | 2 |
| 28 | 120 / 175 | 0 / 0 | .070 | .070 | 0 |
| 53 | 104 / 152 | 0 / 0 | .037 | .037 | 0 |

At size three, all 192 top-three hits follow from construction. At size 53 the eight draws are identical repetitions. The deterioration as candidates return is visible even if the original head scores are held fixed. Recomputing set attention, strategy and tool normalization changes at most five top choices per size. Candidate competition exposes the head's existing preference for the wrong tools. It cannot by itself explain the difference between datasets: with only three randomly selected API-Bank tools the head's top-one success is 36/192 (18.8%), versus 11/26 (42.3%) on the actual three-tool ToolACE tasks. Task content, schemas and distractor selection all differ.

## Where does visible intent go?

For each controlled request pair we compare assignment to its two known target APIs with assigning them the other way around. The encoder reads one request at a time. The assignment probe sees both alternatives and the known candidate pair. Separate scores use context–schema cosine or real-API marginal probability from the full six-tool head.

| Visible text | Original / adapted cosine correct, of 12 | Projected cosine | Joint cosine after set attention | Deployed head correct / tie / wrong |
|---|---:|---:|---:|---:|
| Short | 12 / 12 | 9 | 9 | 4 / 0 / 8 |
| Opposing instruction clipped, 384-token input | 0 / 0, all tied | 0, all tied | 0, all tied | 0 / 12 / 0 |
| Opposing instruction visible, 1,024-token input | 12 / 12 | 9 | 10 | 4 / 0 / 8 |

In the short condition the median cosine distances between opposing inputs are .194 in the adapted space, .077 after the context projection and .072 after attention. The corresponding values for the visible middle instruction are .135, .054 and .051. The projections preserve detectable and directionally useful contrast on many pairs. The final head rarely converts it into the correct ordering in this scenario. For clipped, token-identical requests, the distances vanish throughout the path. Separate training interventions would be needed to identify which individual weight or training term causes the bias. [Paired intent and visible-token experiment](qwen-representation-v1.md)

## Why the training signal permits this result

The 8B run saw 1,704 training states and only two fixed catalogues. Of these, 1,512 came from the same 14-tool retail catalogue. All 1,512 had a real target, and `get_order_details` was an acceptable target on 760. The remaining 192 states shared six Service World tools. Three real tools ever served as acceptable targets, and 16 states allowed `NO_TOOL`. All 725 measured preference pairs and all 960 intervention-effect labels came from these 192 states. The supervised tool objective rewards total probability on acceptable tools in the labelled strategy row. It supplies no explicit constraint to preserve original embedding similarity or separate unseen but semantically neighbouring schemas. A schema prior that succeeds on these fixed training lists is consistent with the training signals and the external behavior. Giving each source more rows while keeping its catalogue fixed would not by itself test this explanation.

On API-Bank the deployed winning strategy chose a real tool on every one of the 24 call and 172 no-call observations. The separate effect gate allowed feedback on 3/24 calls and 39/172 no-calls. On ToolACE it allowed feedback on 15/35 calls and 30/64 no-calls. The winning strategy chose `NO_TOOL` for two calls and two no-calls. Gate silence, selecting the sentinel, and failing to rank the actual tool are distinct outcomes. On these corpora a call label records the next action. It does not measure the causal benefit of suggesting that action.

## What the optional support policy actually sends on the discovery calls

The frozen support policy returns the learned marginal ranking on catalogues with at most 14 real tools and the original embedding ranking above 14. It considers substitution only where native TCIN already chose to send a real-tool suggestion. The proposed tool must have a positive estimated effect for the chosen strategy. To count delivered tools, we executed the released policy and formatter on the original 59 call states with archived adapted context vectors, frozen schema vectors, the original task heads and checkpoint temperatures. We substituted only the cached raw-cosine scores for an extra backbone pass. Source inputs, the native selected tool and native intervention flag agree with the archived GPU outputs on 59/59 states. The GPU archive did not record verbatim feedback. Both policies' strings in this replay come from the production formatter. This discovery cohort motivated the size rule. [Released support policy](../src/tcin_model/support_ranker.py) · [Independent confirmation protocol](support-confirmation.md)

| Call-labelled cohort and policy | Correct first real API in retrieval | Any message | Real API message | NO_TOOL message | Abstention | Correct API actually sent |
|---|---:|---:|---:|---:|---:|---:|
| API-Bank, native | 0/24 | 3/24 | 3/24 | 0/24 | 21/24 | 0/24 |
| API-Bank, support | 13/24 | 0/24 | 0/24 | 0/24 | 24/24 | 0/24 |
| ToolACE, native | 14/35 | 15/35 | 14/35 | 1/35 | 20/35 | 9/35 |
| ToolACE, support | 14/35 | 15/35 | 14/35 | 1/35 | 20/35 | 9/35 |

On API-Bank, the policy preserved all 21 native abstentions, including 12 states on which the semantic winner matched the recorded call. On the other three states it tried to replace an incorrect `Wiki` hint. All three substitutions failed the second effect check. One would have sent the correct `QueryBalance` (estimated effect −.0433). Both others proposed `AddMeeting` for `QueryMeeting` (−.1830 and −.1956). Three incorrect messages were suppressed, zero changed from one delivered tool to another and zero correct delivered messages were gained or lost. The support arm's precision among sent messages is undefined because it sent none.

On ToolACE all 35 feedback strings matched between policies, including 20/20 abstentions and the one delivered `NO_TOOL` hint. Of the 15 messages, nine named the recorded endpoint (60.0%). Among the 14 real-API messages, nine did so (64.3%). There were no substitution attempts, vetoes, rescues or losses. These counts grade the suggested endpoint against the recorded next action. They do not measure subsequent actor success. The representation archive contains no no-call vectors, so this operational comparison covers the 59 call-labelled states only. Per-state `operations` entries include both templates, selected tools, gate decisions and estimated effects. [Replay and state-level evidence](../testing/bench/results/ranker-diagnosis-v1/states.jsonl)

## Candidate correction and a preservation test

As an exploratory single-coefficient-free intervention we recomputed each strategy's raw tool logits for a neutral all-zero **input** vector, retaining the actual catalogue. We subtracted those logits from that strategy's logits on the real request before the calibrated tool softmax, including the sentinel, then marginalized with the original request's strategy probabilities. This removes an additive preference measured at that one input. It leaves the model's nonlinear response to schemas and off-origin inputs intact. The residual still ranks `Wiki`, `Dictionary` and `DocumentQA` first on every API-Bank call, while ToolACE loses two top-three and five top-one hits. We did not search coefficients, origins or thresholds on these panels. The measured result does not support deploying that correction.

For a new trained head, preserve a first-class original context–schema retrieval score and train a bounded, strategy-conditioned residual on diverse catalogues. Include same-family near-miss schemas, varying candidate counts, request pairs that require different tools within the same catalogue, and examples with multiple valid tools. Hold whole catalogue families out of training and model selection. Compare the learned ranker with raw cosine, current TCIN, zero-context and context-permutation controls at identical candidate counts. Record paired MRR, top-one, top-three, observations beyond three candidates, abstention and downstream benefit separately. Freeze the scoring and routing rules on development catalogues before checking fresh external families and the existing ToolACE regression panel. The present two external panels measure diagnosis and preservation; they cannot establish a tuned router's generalization.

Run `.venv/bin/python scripts/ranker-diagnosis-v1.py` from the repository after restoring the representation and 8B output bundles. The script requires the two original training files, the API-Bank and ToolACE external discovery annotations, and the compact frozen prediction results already listed in the project. Its JSONL output records per-state ranks, top tools, strategies, compared candidates and gate decisions. [Diagnostic script](../scripts/ranker-diagnosis-v1.py) · [Summary and denominators](../testing/bench/results/ranker-diagnosis-v1/summary.json) · [State-level results](../testing/bench/results/ranker-diagnosis-v1/states.jsonl)

The cumulative rank plot shows how often the next observed API is recovered as the allowed list grows. The two panels use the same discovery states and four scoring paths, including the zero-context control. [Figure](qwen-discovery-ranks.png) · [Rebuild the figure](../scripts/plot_discovery_ranks.py)
