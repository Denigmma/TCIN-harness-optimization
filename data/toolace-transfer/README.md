# ToolACE retrospective transfer holdout

ToolACE is an automatically synthesized collection of function-calling dialogues. Its tools and returned values are generated examples. We use it to check a routing rule chosen after inspecting a separate corpus, API-Bank. The upstream release contains 11,300 records. This project reserves the ToolACE slice entirely for evaluation. [Liu et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/663865ea167425c6c562cb0b6bcf76c7-Paper-Conference.pdf) · [Pinned lockon release](https://huggingface.co/datasets/lockon/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734) · [Authors’ identical Team-ACE revision](https://huggingface.co/datasets/Team-ACE/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734)

The repository card declares Apache License 2.0. Original files retain their upstream bytes. The TCIN project converted selected turns, retained the original tool descriptions, and added identifiers, reference labels and checksums. These derived examples retain the upstream terms. The original data, README and Git attributes are in the Git-ignored `original/` folder. `source.json` pins their revision and digests. [Release card](https://huggingface.co/datasets/lockon/ToolACE/blob/6bda777c88d21e5a204703c1ee45597a8fa4f734/README.md) · [Apache-2.0 license](SOURCE-LICENSE)

## Rebuild

After restoring the two internal training corpora, run these commands from the checkout root. Their tool names are used to verify catalogue novelty. No ToolACE files enter the training loader.

```bash
python data/toolace-transfer/fetch.py
python data/toolace-transfer/prepare.py
```

`annotated/transfer.jsonl` contains each prefix, its authentic candidate catalogue and observed next-call labels. `annotated/manifest.json` freezes the upstream and transfer hashes, selected IDs, stage counts and catalogue distribution. The data contain no generated follow-up labels. The original assistant's recorded call supplies the label.

## Selection

1. Parse the literal JSON catalogue following the supported English schema marker in the original system field. Require 3 to 24 schema entries with unique normalized names, description strings and parameter dictionaries. Exclude dialogues whose catalogue contains any normalized name found in TCIN training.
2. Require a transparent everyday or service-domain keyword in the opening user request. The fixed expressions in `prepare.py` also exclude sensitive topics and credential-related terms anywhere in the original record. This filter uses the full source for eligibility. No text after the recorded observation enters the model features.
3. Require an actual tool message directly following an assistant call. The tool message must parse as JSON with matching named results. Use only conversational events up to and including that tool message. Read the next recognized bracketed assistant call before a new user turn as the reference. If the next user speaks or the dialogue ends first, the reference is an empty list (`NO_TOOL`). Exclude unparseable candidate calls, skip unsupported dialogue roles and retain each full original schema set.
4. Group by case-folded, whitespace-normalized opening utterance. Choose one transcript per opening by its canonical SHA-256. Order eligible state IDs by salted hash and select at most one state per dialogue. Take up to 64 call-positive dialogues first, then up to 64 unused dialogues without another recorded call. Labels determine strata; neither method scores nor model predictions participate in selection.

Of 11,300 records, 5,870 passed schema validation, 5,836 had all-new normalized names and 1,660 passed the topic filter. Only 128 opening groups had a verified tool observation. From these, 37 positive states in 35 opening groups and 178 negative states in 127 groups were available. All 35 positive groups entered the panel. After excluding those 35 groups, 93 negative groups remained eligible; the first 64 entered. The final panel contains 99 different dialogues with 99 distinct underlying catalogue digests, 398 distinct candidate names, 34 distinct positive names and three to six available APIs per dialogue. Positive references are singleton calls in this slice. All selected dialogues have different normalized openings. Paraphrases and repeated scenario types can remain.
