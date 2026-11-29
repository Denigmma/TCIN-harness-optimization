# API-Bank external transfer panel

Li et al. (EMNLP 2023) released 314 annotated evaluation dialogues with 753 API calls across their full benchmark. This directory uses the human-annotated evaluation transcripts in the authors' level-one release. The conversations describe simulated tasks. Their separate, synthesized training corpus is outside this study. [Paper](https://aclanthology.org/2023.emnlp-main.187/) · [Pinned original](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf/api-bank) · [Authors’ separate Hugging Face distribution](https://huggingface.co/datasets/liminghao1630/API-Bank/tree/12e8158b7628c168f07e8f31fbbe3445e99f44cf/test-data)

The original project carries Apache License 2.0. This slice and its derived dialogues and schema descriptions retain that attribution and license. Files under `original/` preserve the authors’ bytes. `annotated/` contains modifications by the TCIN project for retrospective research. The authors' API implementations, credentials in the simulated transcripts and example service requests are never executed. [Original license](https://github.com/AlibabaResearch/DAMO-ConvAI/blob/f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf/api-bank/LICENSE) · [Local copy](SOURCE-LICENSE)

## Rebuild

From the repository root, run the following after restoring the two training corpora. The training corpora are read for the endpoint-name overlap audit only.

```bash
python data/api-bank/fetch.py
python data/api-bank/prepare.py
```

`fetch.py` verifies each pinned Git blob and writes SHA-256 digests to `original/file-sha256.json`. The original level-one directory contains 214 transcript files. It also downloads upstream static schema source files, the README, license, the full API CSV and the evaluator. Only the level-one dialogues and statically parsed API class declarations supply data to the derived benchmark. `prepare.py` extracts descriptions and input fields with Python's AST literal parser. Directories containing the original and derived data are excluded from Git. [Upstream transcript directory](https://github.com/AlibabaResearch/DAMO-ConvAI/tree/f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf/api-bank/lv1-lv2-samples/level-1-given-desc)

## Sampling and references

We kept the 121 dialogues with at least two recorded calls. Grouping by lowercased, whitespace-normalized first user utterance produced 106 groups. Inside each group we kept the transcript with the lowest SHA-256 of its canonical events. A fixed salted SHA-256 ordering of opening groups assigned 80 to transfer and 26 to the support corpus used only by the frequency baseline. Selection precedes all scoring. Some groups can still share scenario templates. Candidate tools are all 53 concrete API classes in the level-one directory, identical across examples.

Each evaluation state ends at an actual recorded tool result. Its reference is the first subsequent API call before the next user message, allowing intervening assistant prose. If the user speaks again or the dialogue ends, the reference is `NO_TOOL`. The model receives the raw conversation prefix with role markers, normalized tool arguments and observations, and the global schemas. Credential strings already revealed in that prefix are masked. The extraction never appends future assistant text, later tool results, future user instructions or gold-conditioned catalogue filters. The model's normal context limit and prefix/suffix clipping apply at inference.

| File in annotated/ | Contents |
| --- | --- |
| catalogue.json | Shared original schema descriptions and input fields |
| transfer.jsonl | 196 states, per-prefix digests, catalogue digest, reference and opaque identifiers |
| frequency-support.json | Next-event counts from 66 post-observation states in the 26 support dialogues |
| dialogues.json | Opaque dialogue ID, raw file path, original SHA-256 and partition for auditing |
| manifest.json | Selection totals, train-name overlap and derived artifact SHA-256 digests |

Of the 196 evaluation states, 24 have a subsequent call and 172 have `NO_TOOL`. Thirteen distinct endpoints occur as positive labels. All 53 candidate names differ from the two training datasets after case folding and removing punctuation. Semantic similarity with familiar operations remains possible. This evaluation only scores the observed next endpoint, with one reference per prefix. It cannot identify every valid alternative tool or establish the effect of feedback on task completion.
