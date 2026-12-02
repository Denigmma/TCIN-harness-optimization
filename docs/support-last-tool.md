# How often does the next call change endpoint?

These two controls were proposed after the primary confirmation protocol was frozen. They use the original prefixes and fixed candidate lists from both the discovery and confirmation panels. Neither reads a model score. Their purpose is to show when the structure of the tool sequence can predict the recorded next action. [Frozen confirmation protocol](support-confirmation.md)

**Repeat** predicts the business API whose return ends the observed prefix. A preceding batch with several distinct endpoints leaves this rule undefined. **Unique switch** predicts the only available real API outside that returned batch, if exactly one exists. A zero denominator therefore means the rule did not define a prediction. Neither rule ranks the remaining catalogue nor predicts whether an intervention will help.

| Natural panel | Call states | Repeat correct / defined | Unique switch correct / defined |
|---|---:|---:|---:|
| API-Bank discovery, level 1 | 24 | 0 / 24 | No eligible calls |
| ToolACE discovery | 35 | 0 / 34 | No eligible calls |
| API-Bank confirmation, level 3 | 48 | 9 / 48 | No eligible calls |
| ToolACE confirmation | 48 | 0 / 48 | 24 / 24 |

On API-Bank level 3, all nine literal immediate business transitions repeat the last endpoint. Six repeat `LikeCount` and three repeat `TravelStatus`, across two task templates. All 39 transitions with an intervening `ToolSearcher` call switch endpoint. The direct/after-discovery split therefore also separates repetition from switching on every positive case. The visible event forms part of the legitimate input. This composition limits how much a difference between the two strata can tell us about finding the next tool. [Selection and source semantics](../data/confirmation-v1/README.md)

All 48 ToolACE confirmation references switch. On the 24 positive two-tool cases, simply naming the other available API is always right. The other 24 have multiple remaining candidates. All 35 discovery positives also switch away from the entire last batch. One of those batches contains three distinct tools, giving 34 eligible single-tool repeat predictions. An always-switch tendency, width, or request-independent preference can appear successful on these subsets. Choosing when to make another call is a separate problem. For example, the switch rule also uniquely selects a real API on 12 of the 24 no-call ToolACE confirmation rows, where no next call is recorded.

The controls use visible transcript events only. API-Bank records end with an explicitly named business-tool return. For ToolACE we parse the preceding assistant batch using the original extraction parser and check that its names match the final tool-result objects. A separate input-window check looks for full spellings of every endpoint in the final call/response material inside the released 8B tokenizer's 128-token prefix or 256-token suffix. Every eligible call-labelled confirmation prediction remains eligible under that check. In ToolACE discovery one additional eligible repeat loses its identifiable name, giving 0/33 instead of 0/34. The token IDs of all 295 discovery states matched the archived visible-ID digests. Source and tokenizer checksums accompany the rows.

Run `.venv/bin/python scripts/support_last_tool.py` from the repository with the local external annotations, 8B checkpoint manifest and tokenizer snapshot restored. The calculation reads tokenization data only and requires no model inference. [Script](../scripts/support_last_tool.py) · [Per-state choices, support counts and denominators](../testing/bench/results/support-confirmation-v1/last-tool-control.json)
