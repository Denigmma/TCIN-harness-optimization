# Tool ranking outside the training catalogue sizes

## Decision frozen before confirmation

This optional policy targets the released full Qwen3-Embedding-8B TCIN checkpoint. It changes the ranking of real API candidates on catalogues larger than any in the training data. The training split has 192 states with six tools and 1,512 with fourteen. Tool names, source identifiers, category labels and test outcomes are absent from the routing function. Choosing to investigate catalogue size was motivated by the previously observed results on two different datasets. Those original 24 and 35 calls form the discovery panel.

| Visible real tools | Returned ranking of real APIs | Runtime feedback |
|---|---|---|
| 0–14 | Original TCIN probabilities, marginalized over strategies | Original strategy, chosen tool, gate and message verbatim |
| 15 or more | Cosine of the frozen, normalized Qwen query and schema vectors | For an existing positive real-tool intervention, consider the semantic winner and check its own learned effect for the chosen strategy. Preserve native silence and native NO_TOOL decisions. |

An empty real-tool list and a NO_TOOL message are different events. TCIN can send a strategy hint naming NO_TOOL. The new ranking never converts that hint into a real-tool suggestion. The native conditional probabilities and effects remain available for diagnosis. Cosine scores order tools and are never interpreted as intervention probabilities. The adapter is temporarily disabled under the same predictor lock used by the trained path. Small catalogues use one context forward. Large catalogues use a second context forward and the existing schema cache. [Runtime](../src/tcin_model/support_ranker.py)

## Evaluation contract

The discovery panels supplied both the motivation and the detailed error analysis. Confirmation uses different public dialogues, with grouped resampling by dialogue. Report source-specific MRR, hit@1, hit@3, positive-call denominators, and both regressions and rescues. For the larger-catalogue API-Bank panel the directional hypothesis is higher MRR and a positive lower bound of the paired 95% bootstrap interval for the difference from trained marginal ranking. For ToolACE we report the paired interval against a predeclared descriptive tolerance of 0.05 MRR, and how many cases or actual feedback strings changed. Identical predictions by construction on all in-range cases establish a runtime invariant. They cannot establish semantic generalization to large ToolACE catalogues. Single-study confidence intervals describe the sampled tasks.

No-call states are included separately. Report each method’s real-tool messages, no-tool messages and abstentions. A hit in a retrieval list does not imply that the agent received a useful suggestion. The head's intervention-effect estimates for unseen tools have no counterfactual validation on these corpora. The controlled 14-to-15 boundary evaluation keeps the goal and gold candidates fixed and adds an actual distractor. Its outcomes describe sensitivity to the routing boundary. Real-actor success requires a separate study.

The existing four-size paid study retains its original weights and policies. All natural Workbench v2 catalogues have at most seven tools; this policy returns exactly the native feedback there, so adding a duplicate paid arm would not identify the effect of this change.

## Run one independent arm

Use the verified full Qwen 8B checkpoint on a prepared Kaggle CUDA host. The fixture example requires no provider credentials.

```bash
python -m testing.bench.run_v2 --actor offline-scripted --harness native \
  --condition support-ranker --checkpoint "$TCIN_QWEN8_CHECKPOINT" \
  --case-id source-search-01 --output runs/support-ranker-v1
```

The condition has its own persistent arm identity. The v1 paired runner also accepts `--intervention support-ranker`. Checkpoint validation checks the base configuration, adapter configuration, adapter weights and trained heads before creating a predictor.

## A trainable successor

The current checkpoint can put the correct tool first while its effect head vetoes the message. The two decisions have different supervision requirements. A recorded next call supplies a target for retrieval. Learning that the *message helped* requires outcomes from the same saved state with that message and with silence. [Observed gate decisions on the original calls](ranker-diagnosis-v1.md)

For a new checkpoint, retain the original normalized context and schema embeddings as a direct path to the score. One testable model uses `score(h,c,u) = cosine(h_base,u_base)/T + a*tanh(residual(h,c,u))`. The finite bound prevents learned corrections from arbitrarily reversing large semantic gaps. The temperature and bound would be selected on development catalogue families. Include raw cosine (`a=0`), a residual with a frozen context encoder, and the same residual with context LoRA as separate controls. Train on observed calls with a listwise loss that sums probability over all labelled valid tools. Balance catalogue families, vary candidate counts within each family, include confusing sibling APIs, and include requests which demand different APIs from the *same* inventory. Keep complete external families, including both released evaluation panels, outside training and hyperparameter selection.

Fit or recalibrate the intervention decision using separate paired continuations with the same actor, initial state and budget. Compare silence, a correct semantic candidate, and a plausible competing candidate when each is available. Randomize branch assignment or replay matched seeds, and use final task success and extra tool calls to measure benefit and cost. The decision to send an API should optimize these observed outcomes. For diagnostics, report suggestions sent, correct suggestions delivered per call state, and suggestions on no-call states as separate counts. Evaluate retrieval on catalogues where more than three tools compete, use ToolACE as a preservation check, and run a matched actor comparison on wide catalogues before claiming that the trained successor improves task completion.

The frozen rule has now completed its independent test. It raised MRR from 0.273 to 0.666 on API-Bank Level 3, preserved all 72 ToolACE feedback strings and added a median 0.983 seconds on six warm natural inputs above the threshold. [Verified results, timing and limitations](support-confirmation.md)
