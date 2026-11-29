# TCIN intervention learning data

**License: MIT.** The original simulation, annotations and bundled retail snapshot are distributed under the MIT license. The archive contains both the project license and the upstream copyright notice. Kaggle displays this choice as “Other (specified in description)”.

This release contains two sources for training and testing a tool-conditioned advisor that observes agent states. The annotated examples specify a task history, current tool schemas, four diagnostic targets, strategy, acceptable tool choices, family, split and source provenance. Evidence for choosing whether to send a hint comes from a paired simulator. The retail source provides additional supervision for the diagnostic and ranking heads.

| Directory | Source and method | Contents |
|---|---|---|
| service-world | Original MIT-licensed service catalogue simulator and scripted stochastic actor | Raw alternative continuations and 288 labeled states in 12 domains |
| tau-retail | MIT-licensed retail subset of Sierra τ-bench, pinned to 59a200c; rule-generated contexts and internal gpt-6.1-terra semantic review | Upstream snapshot, 2,000 constructed states, review panel, annotations, prompt and preprocessing code |
| document-packets | Original evaluation-only source for testing transfer to document analysis | 18 paired ledger and memo tasks across three families with separately stored answer keys |

Version 3 additionally contains a blind second-opinion panel. The two independent internal models gpt-6.1-terra and gpt-6-luna each rated 32 held-out retail states from different goals, excluding the original review panel and its goals. Their judgments are stored separately from the training file. They agreed on strategy in 25 of 32 cases (Cohen's kappa 0.594). This panel measures rubric ambiguity and dependence on the reference labels. It contains no human labels.

Each directory has original and annotated folders. Read the source-specific README before interpreting scores. Files do not include volunteer conversations, live API traces, credentials, provider weights, or official interactive benchmark results. The public research literature and model cards cited in the project retain their original licenses. The bundled retail material retains Sierra's MIT attribution.

[Project and code](https://github.com/Denigmma/TCIN-harness-optimization) · [Upstream retail code](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) · [τ-bench paper](https://arxiv.org/abs/2406.12045)
