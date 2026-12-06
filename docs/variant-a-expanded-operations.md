Variant A operational measurements
==================================

The closed panel contains 11,520 primary episodes. The comparisons below include every physical attempt linked to those episodes. Qualification and selected repeats appear only in the spending breakdown.

The extension, including its probes, has 48,311 physical records, USD 11.955475705 confirmed and USD 2.676992 held.

Spending across collection stages
---------------------------------

| Stage | Physical records | Confirmed USD | Held USD |
|---|---:|---:|---:|
| excluded selected repeats | 3,263 | 1.412935792 | 0 |
| extension primary | 48,174 | 11.941685221 | 2.59233792 |
| extension probes | 137 | 0.013790484 | 0.08465408 |
| original primary | 19,594 | 7.001791227504 | 4.123661984 |
| original probes | 73 | 0.01127904156 | 0.00528384 |

Work per primary episode
------------------------

Each row pools its own episodes. Condition and harness tables reuse the same observations. Token columns show totals across attempts.

| Group | Episodes | Passes | Actor stops | Sends | Input / output tokens | Both counts known | Confirmed / upper USD per episode | Tools per episode | Hints per episode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| panel | 11,520 | 2,249 | 2,440 | 67,768 | 175,794,250 / 17,001,921 | 67,634 | 0.001644 / 0.002227 | 5.202 | 1.908 |
| harrier-0.6b | 2,880 | 559 | 620 | 16,774 | 44,000,868 / 4,218,184 | 16,732 | 0.001636 / 0.002687 | 5.127 | 2.563 |
| qwen3-4b | 2,880 | 551 | 632 | 16,998 | 43,842,381 / 4,294,475 | 16,977 | 0.001655 / 0.001932 | 5.274 | 1.491 |
| qwen3-8b | 2,880 | 587 | 592 | 17,191 | 45,846,307 / 4,319,875 | 17,152 | 0.001706 / 0.002369 | 5.249 | 3.576 |
| silence | 2,880 | 552 | 596 | 16,805 | 42,104,694 / 4,169,387 | 16,773 | 0.001580 / 0.001922 | 5.158 | 0.000 |
| claude-agent-sdk | 2,880 | 527 | 784 | 16,213 | 28,904,150 / 4,545,385 | 16,207 | 0.001450 / 0.001600 | 5.059 | 1.849 |
| codex-cli | 2,880 | 512 | 605 | 16,654 | 91,971,252 / 4,149,259 | 16,618 | 0.002553 / 0.003228 | 5.062 | 1.941 |
| langgraph | 2,880 | 604 | 524 | 17,484 | 27,535,685 / 4,161,230 | 17,442 | 0.001288 / 0.001638 | 5.345 | 1.926 |
| native | 2,880 | 606 | 527 | 17,417 | 27,383,163 / 4,146,047 | 17,367 | 0.001286 / 0.002443 | 5.341 | 1.914 |
| claude-agent-sdk / harrier-0.6b | 720 | 131 | 207 | 3,932 | 6,961,627 / 1,106,715 | 3,931 | 0.001416 / 0.001562 | 4.875 | 2.422 |
| claude-agent-sdk / qwen3-4b | 720 | 126 | 194 | 4,147 | 7,499,635 / 1,159,514 | 4,146 | 0.001480 / 0.001626 | 5.217 | 1.467 |
| claude-agent-sdk / qwen3-8b | 720 | 138 | 184 | 4,137 | 7,720,520 / 1,170,462 | 4,135 | 0.001531 / 0.001685 | 5.158 | 3.508 |
| claude-agent-sdk / silence | 720 | 132 | 199 | 3,997 | 6,722,368 / 1,108,694 | 3,995 | 0.001374 / 0.001528 | 4.987 | 0.000 |
| codex-cli / harrier-0.6b | 720 | 125 | 151 | 4,163 | 23,100,640 / 1,030,313 | 4,156 | 0.002547 / 0.003247 | 5.071 | 2.619 |
| codex-cli / qwen3-4b | 720 | 122 | 162 | 4,112 | 22,598,023 / 1,037,216 | 4,107 | 0.002550 / 0.002834 | 5.050 | 1.561 |
| codex-cli / qwen3-8b | 720 | 134 | 149 | 4,234 | 23,763,224 / 1,063,990 | 4,218 | 0.002639 / 0.003943 | 5.103 | 3.583 |
| codex-cli / silence | 720 | 131 | 143 | 4,145 | 22,509,365 / 1,017,740 | 4,137 | 0.002478 / 0.002888 | 5.024 | 0.000 |
| langgraph / harrier-0.6b | 720 | 152 | 127 | 4,388 | 7,094,705 / 1,049,404 | 4,370 | 0.001304 / 0.002062 | 5.314 | 2.642 |
| langgraph / qwen3-4b | 720 | 153 | 137 | 4,333 | 6,750,131 / 1,055,536 | 4,325 | 0.001288 / 0.001523 | 5.383 | 1.475 |
| langgraph / qwen3-8b | 720 | 153 | 135 | 4,421 | 7,194,859 / 1,043,576 | 4,413 | 0.001327 / 0.001438 | 5.332 | 3.587 |
| langgraph / silence | 720 | 146 | 125 | 4,342 | 6,495,990 / 1,012,714 | 4,334 | 0.001235 / 0.001530 | 5.351 | 0.000 |
| native / harrier-0.6b | 720 | 151 | 135 | 4,291 | 6,843,896 / 1,031,752 | 4,275 | 0.001278 / 0.003878 | 5.249 | 2.568 |
| native / qwen3-4b | 720 | 150 | 139 | 4,406 | 6,994,592 / 1,042,209 | 4,399 | 0.001304 / 0.001744 | 5.444 | 1.462 |
| native / qwen3-8b | 720 | 162 | 124 | 4,399 | 7,167,704 / 1,041,847 | 4,386 | 0.001326 / 0.002408 | 5.403 | 3.625 |
| native / silence | 720 | 143 | 129 | 4,321 | 6,376,971 / 1,030,239 | 4,307 | 0.001234 / 0.001743 | 5.268 | 0.000 |

Actor timings and recovery
--------------------------

Times are median / p95 seconds followed by the number of observations. Replay counts refer to saved API responses. Recovery counts include episodes with an interruption, replay or resend.

| Group | First send | Resend | Retained turn sum | Restricted completed subset | Episodes with recovery | API replays |
|---|---:|---:|---:|---:|---:|---:|
| panel | 1.873 / 25.928 (67524) | 14.910 / 49.416 (109) | 40.517 / 180.279 (11520) | 37.595 / 154.600 (8350) | 885 | 4,753 |
| harrier-0.6b | 1.889 / 28.227 (16703) | 10.311 / 59.638 (29) | 43.020 / 181.716 (2880) | 38.899 / 162.631 (1999) | 307 | 1,850 |
| qwen3-4b | 1.880 / 20.564 (16956) | 17.070 / 27.921 (21) | 47.783 / 142.399 (2880) | 46.258 / 116.204 (2175) | 93 | 178 |
| qwen3-8b | 1.904 / 27.981 (17121) | 14.068 / 35.421 (30) | 46.144 / 190.155 (2880) | 43.160 / 174.861 (1996) | 354 | 2,389 |
| silence | 1.820 / 27.270 (16744) | 19.693 / 63.222 (29) | 13.812 / 212.730 (2880) | 12.585 / 196.036 (2180) | 131 | 336 |
| claude-agent-sdk | 1.936 / 21.979 (16201) | 6.059 / 35.421 (6) | 39.100 / 138.349 (2880) | 38.587 / 121.972 (2051) | 68 | 101 |
| codex-cli | 2.061 / 27.848 (16588) | 12.373 / 30.030 (29) | 37.165 / 202.852 (2880) | 34.403 / 183.935 (2043) | 273 | 1,643 |
| langgraph | 1.768 / 27.448 (17408) | 16.635 / 59.638 (34) | 42.582 / 196.009 (2880) | 38.445 / 161.035 (2127) | 274 | 1,502 |
| native | 1.754 / 27.469 (17327) | 16.951 / 56.737 (40) | 42.567 / 197.137 (2880) | 38.228 / 174.831 (2129) | 270 | 1,507 |

TCIN by model, collection period and device
------------------------------------------

Origin timing uses distinct states. Client wait uses lookup events. Times are median / p95 seconds (count).

| Group | Lookups | Hints | Cache hits | Origin prediction | Miss wait | Hit wait | Miss queue |
|---|---:|---:|---:|---:|---:|---:|---:|
| harrier-0.6b / extension / Apple Metal | 8,796 | 4,208 | 1,755 | 0.102 / 0.146 (7139) | 5.798 / 10.660 (7041) | 6.209 / 10.406 (1755) | 5.695 / 10.559 (7041) |
| harrier-0.6b / original / Apple Metal | 5,298 | 2,803 | 1,064 | 0.100 / 0.141 (4551) | 0.949 / 3.874 (4234) | 0.006 / 0.016 (1064) | 0.820 / 3.750 (4234) |
| harrier-0.6b / original / Tesla T4 | 672 | 370 | 626 | 0.250 / 0.301 (565) | 1.416 / 3.336 (46) | 0.001 / 0.009 (626) | 0.703 / 1.344 (46) |
| qwen3-4b / extension / Apple Metal | 15,188 | 4,295 | 3,400 | 0.503 / 0.553 (11920) | 5.970 / 10.711 (11788) | 5.488 / 10.071 (3400) | 5.466 / 10.200 (11788) |
| qwen3-8b / extension / Apple Metal | 9,079 | 6,016 | 1,751 | 0.900 / 0.965 (7427) | 6.706 / 11.399 (7328) | 6.167 / 9.946 (1751) | 5.805 / 10.501 (7328) |
| qwen3-8b / original / Apple Metal | 5,345 | 3,780 | 1,253 | 0.860 / 0.943 (4651) | 1.666 / 4.080 (4092) | 0.006 / 0.017 (1253) | 0.780 / 3.205 (4092) |
| qwen3-8b / original / Tesla T4 | 693 | 503 | 641 | 2.496 / 3.062 (588) | 4.117 / 6.697 (52) | 0.001 / 0.014 (641) | 0.762 / 2.002 (52) |

Tool use and feedback
---------------------

| Group | Advisor lookups | Hints | Episodes with hints | Hint share of lookups |
|---|---:|---:|---:|---:|
| harrier-0.6b | 14,766 | 7,381 | 2,411 | 0.500 |
| qwen3-4b | 15,188 | 4,295 | 2,110 | 0.283 |
| qwen3-8b | 15,117 | 10,299 | 2,706 | 0.681 |
| silence | 0 | 0 | 0 | n/a |
| claude-agent-sdk | 10,980 | 5,326 | 1,748 | 0.485 |
| codex-cli | 10,961 | 5,590 | 1,808 | 0.510 |
| langgraph | 11,541 | 5,547 | 1,848 | 0.481 |
| native | 11,589 | 5,512 | 1,823 | 0.476 |

The first four breakdowns group tool uses by condition. The remaining four group the same events by harness.

| Recorded tool | Uses | harrier-0.6b | qwen3-4b | qwen3-8b | silence | claude-agent-sdk | codex-cli | langgraph | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| desk_read_file | 11,381 | 2,715 | 2,927 | 2,957 | 2,782 | 3,049 | 2,672 | 2,833 | 2,827 |
| desk_find_files | 8,844 | 2,285 | 2,216 | 2,204 | 2,139 | 2,113 | 2,220 | 2,273 | 2,238 |
| desk_event | 6,506 | 1,530 | 1,717 | 1,556 | 1,703 | 1,324 | 1,540 | 1,814 | 1,828 |
| desk_calendar | 4,258 | 1,067 | 1,067 | 1,054 | 1,070 | 1,020 | 1,118 | 1,060 | 1,060 |
| desk_offers | 3,159 | 778 | 804 | 792 | 785 | 806 | 752 | 805 | 796 |
| desk_save_draft | 3,115 | 749 | 805 | 804 | 757 | 627 | 690 | 887 | 911 |
| desk_open_page | 2,947 | 751 | 733 | 724 | 739 | 720 | 702 | 756 | 769 |
| desk_run_tests | 2,355 | 580 | 591 | 603 | 581 | 548 | 573 | 623 | 611 |
| desk_read_code | 2,341 | 562 | 585 | 625 | 569 | 562 | 650 | 561 | 568 |
| desk_contacts | 2,273 | 565 | 574 | 567 | 567 | 576 | 588 | 556 | 553 |
| desk_ledger | 1,846 | 458 | 453 | 466 | 469 | 470 | 452 | 449 | 475 |
| desk_reservations | 1,710 | 422 | 437 | 425 | 426 | 473 | 431 | 398 | 408 |
| desk_reserve | 1,588 | 401 | 387 | 401 | 399 | 375 | 409 | 404 | 400 |
| desk_edit_code | 1,574 | 385 | 379 | 423 | 387 | 363 | 351 | 442 | 418 |
| desk_search_web | 1,551 | 389 | 386 | 389 | 387 | 406 | 360 | 390 | 395 |
| desk_drafts | 1,397 | 359 | 366 | 346 | 326 | 395 | 291 | 354 | 357 |
| desk_stock | 1,335 | 325 | 333 | 347 | 330 | 315 | 336 | 347 | 337 |
| desk_project_files | 997 | 249 | 246 | 252 | 250 | 255 | 264 | 238 | 240 |
| desk_cancel | 716 | 178 | 173 | 181 | 184 | 174 | 179 | 184 | 179 |
| other | 32 | 18 | 9 | 1 | 4 | 0 | 0 | 20 | 12 |

Interpretation
--------------

- Each harness and condition covers the same nine actors and 80 scenarios. Both user turns must pass. Actor stops remain in the denominator and can shorten a run.
- All physical reservations for a primary episode count toward its API spending, including unsuccessful sends and resends. Held amounts are unresolved exposure. The upper bound adds them to confirmed charges. Local compute and electricity are outside the API bill.
- Token totals use recorded counts, falling back to saved response usage when available. Missing counts stay unknown. Cached input and reasoning tokens are reported separately and can overlap provider totals.
- Request time runs from reservation to the first recorded receipt for settled calls. It includes transport and bookkeeping. Resends have their own distribution. Replaying a saved response creates no new network timing.
- Episode time sums retained turn timers. Earlier interrupted work and parked intervals can be absent. The restricted timing subset contains completed episodes without recovery, replay or resend. It is selected and can differ across conditions.
- Tool frequencies and hints describe retained traces. A hint is a nonempty feedback message attached to a tool observation. Its presence does not establish that the actor followed it.
- Predictor time counts each referenced state once per model and collection period, using the origin timer even when the retained lookup hit the cache. Hit and miss waits describe the client and may overlap queue and inference time. Historical deferred work can appear as cache hits.
- Origin timers describe the predictor as instrumented on each device. A state seen in both collection periods contributes once in each period. Total measured predictor time is a sum over these origins. It excludes model loading and states absent from the retained trajectories.
- Schedules, providers, queueing and devices changed during collection. Timings describe this deployment. They cannot isolate a causal latency penalty or be added across overlapping workers.
