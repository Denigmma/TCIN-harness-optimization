# TCIN intervention learning data

**License: MIT for the TCIN project and its original data.** The bundled retail snapshot retains Sierra's MIT license. The API-Bank and ToolACE source data and their derived excerpts retain their authors' Apache License 2.0. The corresponding notices accompany the files. Kaggle displays the dataset's license field as “Other (specified in description)”.

This release contains two sources for training and testing a tool-conditioned advisor that observes agent states. The annotated examples specify a task history, current tool schemas, four diagnostic targets, strategy, acceptable tool choices, family, split and source provenance. Evidence for choosing whether to send a hint comes from a paired simulator. The retail source provides additional supervision for the diagnostic and ranking heads.

| Directory | Source and method | Contents |
|---|---|---|
| service-world | Original MIT-licensed service catalogue simulator and scripted stochastic actor | Raw alternative continuations and 288 labeled states in 12 domains |
| tau-retail | MIT-licensed retail subset of Sierra τ-bench, pinned to 59a200c; rule-generated contexts and internal gpt-6.1-terra semantic review | Upstream snapshot, 2,000 constructed states, review panel, annotations, prompt and preprocessing code |
| document-packets | Original evaluation-only source for testing transfer to document analysis | 18 paired ledger and memo tasks across three families with separately stored answer keys |
| api-bank | Evaluation-only transfer from Alibaba's API-Bank level-1 dialogues and tool specifications | 214 source transcripts, 80 disjoint evaluation dialogue groups, 196 post-observation cases with 24 next calls and 172 no-call labels, 53 catalogue entries |
| toolace-transfer | Independent evaluation slice from the authors' released synthetic ToolACE dialogue data | 99 disjoint opening groups, including 35 follow-up API calls and 64 no-call observations with completely unfamiliar catalogues |

Version 3 added a blind second-opinion panel. The two independent internal models gpt-6.1-terra and gpt-6-luna each rated 32 held-out retail states from different goals, excluding the original review panel and its goals. Their judgments are stored separately from the training file. They agreed on strategy in 25 of 32 cases (Cohen's kappa 0.594). This panel measures rubric ambiguity and dependence on the reference labels. The reviewers are language models.

Version 4 adds API-Bank as a separate test of transfer to previously unseen tool names. A deterministic reader exposes dialogue events up to a tool response and identifies whether another API call follows before the user's next turn. Its label describes the action observed in the source transcript. A separate pool provides a frequency baseline. The two TCIN training files and all previous evaluation payloads keep their published checksums. [API-Bank paper](https://aclanthology.org/2023.emnlp-main.187/) · [Pinned original release](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf/api-bank)

Version 5 adds a ToolACE follow-up study with a different source of schemas and post-observation tasks. The catalogue routing rule and internal validation threshold were fixed before its predictions were obtained. The panel contains synthetic everyday-service, information and shopping tasks. It is stratified by whether a further call occurs, with one context per opening group. The observed proportions therefore reflect study sampling. The original 11,300 released dialogues, fixed revision, input and panel hashes and the deterministic preprocessing script are included. [Pinned original dataset](https://huggingface.co/datasets/lockon/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) · [ToolACE paper](https://arxiv.org/abs/2409.00920)

Each directory has original and annotated folders. Read the source-specific README before interpreting scores. Files do not include volunteer conversations, live API traces, credentials, provider weights, or official interactive benchmark results. The public research literature and model cards cited in the project retain their original licenses. The bundled retail material retains Sierra's MIT attribution.

[Project and code](https://github.com/Denigmma/TCIN-harness-optimization) · [Upstream retail code](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) · [τ-bench paper](https://arxiv.org/abs/2406.12045)
