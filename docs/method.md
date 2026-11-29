# Tool-conditioned intervention learning

A user asks an agent to replace a reservation subject to a total-price limit. The last tool call successfully listed offers. The mandatory fee and availability remain unknown. The advisor can score the last call as relevant, mark the information as insufficient, select GATHER and recommend the policy or offer-details API. The tool response remains visible, and the actor decides what to do next. Even a sensible recommendation can reduce success if it repeats information or leads a capable actor away from a good plan.

```mermaid
flowchart TD
    H[Observable dialogue, actions and tool result] --> E[Context encoder and LoRA]
    T[Current tool names, descriptions and JSON schemas] --> S[Shared base encoder and schema cache]
    E --> A[Cross-attention over the current tool set]
    S --> A
    A --> Z[State z]
    Z --> Q[Four sigmoid diagnostics q]
    Z --> J[Concatenate z and q]
    Q --> J
    J --> C[Distribution over four strategies]
    J --> U[Tool ranking conditioned on the candidate strategy]
    S --> U
    C --> U
    J --> D[Expected change in task success for each advice candidate]
    U --> G[Choose strategy and tool]
    C --> G
    D --> F[Send template when predicted effect is positive]
    G --> F
    F --> N[Next ordinary actor call]
```

## One inference step

The same pinned text model encodes two roles. The context path activates a low-rank adapter. The tool path uses the frozen base and caches normalized representations of the full serialized schemas. A four-head cross-attention layer with a 128-dimensional hidden representation attends over those schemas and a learned NO_TOOL vector. Reordering the input schemas permutes the per-tool outputs and preserves the pooled context; a regression test checks this property.

Four independent sigmoid outputs describe goal relevance, progress, information sufficiency and logical consistency. They may all be large or small. The downstream state is a concatenation of the context and those diagnostics. A strategy softmax gives CONTINUE, GATHER, RETRY and REPLAN. A shared ranking MLP scores each available tool and NO_TOOL given that state and a candidate strategy embedding. The resulting catalogue length can change at each step.

A second MLP predicts an expected effect in [-1,1] for each strategy/tool pair. At inference we take the most probable strategy, then its highest-ranked tool. If the estimated effect of that suggestion is positive, a deterministic adapter sends a compact message containing the diagnosis and suggestion. The default decision does not search for a different pair if the selected one has a nonpositive effect. Empty feedback preserves the actor's original observation exactly. Recommending NO_TOOL still sends a message. Single-model uncertainty uses entropy; the optional ensemble also exposes disagreement between calibrated predictors. [Heads and losses](../src/tcin_model/network.py) · [Decision rule](../src/tcin_model/decision.py)

## Training signal

For a saved state (h), let (Y(f)) be the final graded outcome after the actor receives a templated suggestion (f=(c,u)). The target is the conditional mean difference between sending that suggestion and sending no message. Paired rollouts share the initial state, actor, action budget and random draws. The actor can ignore a hint. The logged control outcome, side effects and final answer are part of the original branch data.

The loss adds independent diagnostic binary cross-entropy with soft targets, strategy negative log likelihood, and negative log probability summed over all acceptable tools for the labeled strategy. States with measured alternatives additionally contribute a weighted pairwise logistic loss over joint log probabilities and a mean-squared error between predicted and measured effects. Missing experimental pairs contribute no counterfactual loss. Temperature scaling on validation adjusts the strategy and tool distributions. A held-out test set is evaluated after checkpoint selection.

The published release combines 2,000 constructed retail states with 288 simulator states. The proxy obeys suggestions stochastically, while the retail labels encode rules and a limited semantic review. Effects learned from this actor depend on its compliance and error pattern. The once/repeat closed-loop evaluation uses fresh seeds and clusters uncertainty by the eight held-out requests. The document suite introduces independent tasks and tools for assessing transfer. [Dataset card](../data/README.md) · [Offline evaluation](internal-evaluation.md)

## What the comparisons establish

| Question | Controlled experiment | Evidence needed |
|---|---|---|
| Does routing the diagnosis into decisions help? | Give or remove downstream access to q while keeping diagnostic supervision, parameter widths and strategy conditioning fixed | Changes in joint accuracy, tool ranking, task outcomes and latency |
| Does a strategy-dependent tool ranking help? | Retain the same schema representations and set the strategy embeddings to zero | Retrieval under the labeled strategy and accuracy of the actual chosen pair |
| Does learning from alternative advice help? | Compare the full system, the training variant without paired/effect losses, its runtime ungated counterpart and silence | Benefit and harm relative to silence, intervention frequency and coverage |
| Does an open catalogue generalize? | Permute tools, rename their exposed identifiers and add distractors; use the independent document tool family | Rankings and actual task success by setting, with the same actor and full catalogue |
| Is the improvement worth the cost? | Matched baseline/TCIN agent episodes per harness, actor and task; blinded human judgments per participant | Paired success difference, changes in paid calls, tokens, latency and cost per success |

COTA studies compact advisors and action alternatives before execution. VoS studies the value and timing of steering from agent prefixes. SURE-Act is relevant to selecting corrective behavior, and TRACER to trajectory-dependent tool retrieval. Compact advisors, counterfactual continuations, steering and tool retrieval all have precedents. The proposed contribution is the joint, inspectable post-observation policy over message content and silence on a changing catalogue, evaluated as a soft intervention on a frozen actor. The implemented comparator families are reported by their actual methods. Direct replications of original papers require their published policies, tasks and candidate budgets. [COTA](https://arxiv.org/abs/2608.21027) · [VoS](https://arxiv.org/abs/2610.09115) · [SURE-Act](https://arxiv.org/abs/2610.24194) · [TRACER](https://arxiv.org/abs/2610.21267)

Improved diagnostic accuracy alone cannot establish the intervention hypothesis. The paired actor study has a separate primary outcome for each suite. Side effects and invalid actions count toward task success. The participant study records ties and preserves repeated judgments within each participant. At the current data scale, estimates from eight proxy request clusters can have wide intervals even when several hundred branches have been executed. [Harness protocol](harness.md) · [Participant protocol](pilot.md)
