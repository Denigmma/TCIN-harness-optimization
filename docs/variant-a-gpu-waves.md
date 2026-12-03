# Deferring GPU work within a registered block

The current transport uses only private Kaggle job files. Each version receives a finite set of synthetic Workbench states and four checks for the two trained predictors. The controller obtains the versioned output using Kaggle, verifies the input and result identities, and resumes eligible cases. A state produced during execution can enter the next packet. Earlier streaming sessions have their own retained evidence. Their queue times describe the earlier execution schedule. The controller keeps the OpenRouter credential, billing and episode database locally. [File worker and recovery](../scripts/remote_advisor.md)

The ordinary dispatcher accepts `--gpu-waves` with the original study directory. It requires the authenticated local wave supervisor, the registered checkpoint digests, the original private billing database, and a passing current preflight. Before changing an active deployment, finish or safely drain the old dispatcher and retain its receipts and database. The usual runtime revision records the changed scheduling sources. A second dispatcher cannot acquire the study lock.

A treatment episode submits the exact observable state to the existing queue after a tool call. When the result is pending, the dispatcher writes the case, turn, ordered preceding advisor states, next state ID and confirmed billing prefix to a private checkpoint. The episode enters `awaiting_gpu`. Its worker can take another registered job in the same balanced block. Silence episodes keep the ordinary actor loop. When the remaining jobs are all waiting, the dispatcher publishes their distinct pending IDs as the block frontier. The supervisor can flush a short final batch. A billing hold or worker authentication failure stops new scheduling.

On continuation, the original user-turn boundary and simulated world are restored. Every already paid model request must match its original ordinal, endpoint and prepared SHA-256. Cached responses drive the actor back through its original tool sequence. The exact pending prediction must identify a verified session and the registered checkpoint before the next new charge is eligible. A durable boundary also covers interruption after accepting a GPU state, including a cut between the boundary write and publication of the main receipt. A later unknown reservation prevents reuse of an older boundary.

For Codex, a fresh official app-server reconstructs earlier completed turns from their paid responses and recorded hints. The system-generated workbench UTC date is captured once per episode. If a previous process used another UTC date, the restoration checks the full paid payload hash after substituting only the date in Codex's own environment message. Data, schemas, participant messages and model outputs retain their original bytes. An existing arm without a recorded clock can establish a date from the capture time or an adjacent UTC date only if the historical payload matches. A difference elsewhere stops the attempt.

The receipt keeps `wave_admission`, `wave_active_seconds`, `wave_resumed_active_seconds` and `wave_parked_seconds`. Active time includes local replay and provider waiting. Resumed active time is the subset spent on segments that restarted from a verified GPU result. Parked time spans checkpoint creation to scheduler resumption and includes GPU and scheduling waits. A migrated episode's wave timings start at its first wave admission. The billing journal retains the provider-level durations and exact charges. Per-tool `wave_provenance` records the originating worker and its actual GPU time even when the episode later sees a cache hit.

The automated tests use two-step user dialogues, multi-call decisions, a real persistent payment ledger, the official Codex CLI, Native and LangGraph. They compare uninterrupted and deferred provider request bytes, histories, worlds, grades and total billed cost using a local provider fixture. No HTTP model request is needed to run them.

```sh
.venv/bin/python -m pytest -q tests/test_variant_a_waves.py
```

## First deferred production batch

On 3 December 2026 the actor dispatcher paused with 102 distinct, genuine advisor requests ready to score. We authorized one early free T4 session with a threshold of 100. The standing supervisor threshold stayed at 160. Kaggle accepted version 3 and reported it running after 41.3 seconds. Two successive pairs of synthetic forward passes verified both registered checkpoints and the predictor before ordinary work started. The signed prewarm receipt was available 195.0 seconds after the first observed running status. The first ordinary lease followed it by 0.006 seconds, and the first batch of results became durable 57.6 seconds later.

All 102 records present at admission matched the initial identifier-set digest. Three new arrivals also finished. The final Kaggle receipt and the local store agree on 109 predictions, comprising 105 ordinary states and four probes. The worker loop occupied 314.1 seconds. Of that, 122.2 seconds were spent evaluating ordinary states. The reported free allowance decreased by 349.3 seconds to 49,253.2 seconds, with no remaining GPU reservation. The supervisor returned to buffering.

| Session | Advisor | Ordinary states | Hints emitted | Predictor median / p95, s | Queue median, s |
|---|---|---:|---:|---:|---:|
| 2, continuous | Harrier 0.6B | 54 | 31 | 0.263 / 0.301 | 0.74 |
| 2, continuous | Qwen3 8B | 56 | 35 | 2.954 / 3.062 | 0.76 |
| 3, deferred | Harrier 0.6B | 54 | 36 | 0.246 / 0.291 | 7,076 |
| 3, deferred | Qwen3 8B | 51 | 46 | 2.106 / 2.234 | 7,346 |

Predictor time covers one CUDA-synchronized native forward per distinct ordinary model-state pair. Queue time begins when a genuine state is first submitted locally and includes the deliberate wait for a wave. The two versions scored different observed states, so these distributions describe deployment timing. The public aggregate includes sample counts, nearest-rank p95, checkpoint bindings, full receipt digests and the quota observations. [Wave measurement](../testing/bench/results/variant-a-v1/wave-session-3.json)

To refresh the study-wide table from the private archives, run `.venv/bin/python scripts/report_variant_a_gpu_sessions.py`. The exporter verifies both checkpoints, matches each durable result to its own session and reconciles the final Kaggle receipt. It shows missing and unfinished versions separately. Account quota observations can include work elsewhere on the account, so the exporter reports those intervals individually. [All recorded sessions](../testing/bench/results/variant-a-v1/gpu-sessions.json)

## Pause an ordinary dispatcher at a receipt boundary

A dispatcher with cooperative drain support publishes its PID, unique run ID and frozen design digest in `runs/variant-a-v1/dispatcher/active.json`. Read the three values, then target that exact process from the same checkout.

```sh
cat runs/variant-a-v1/dispatcher/active.json
.venv/bin/python -m testing.bench.variant_a_study drain \
    --pid <PID> --run-id <RUN_ID> --design-sha256 <DESIGN_SHA256>
```

Replace the three placeholders with the displayed values. For a separate local study, pass the same `--study` directory to the request. The command needs local file access only. Its response confirms that new admissions are closed. Already submitted episodes can finish their current work and incur their original registered charges. An idle dispatcher waiting on the route-price gate checks the request at most once per minute. A running tool, a provider backoff or an advisor wait can delay the final receipt. The GPU supervisor retains its own process and queue.

Wait for `operator_drain` in the study event journal and for the dispatcher to exit. The event names the backup, gives its verified SHA-256, records the outcome-index check and lists any infrastructure holds from active workers. These holds produce a nonzero exit. The backup contains the committed billing and outcome databases, advisor state and the independently indexed receipts. The incomplete block stays open. Use the same study directory, ordinary start command and registered options to resume. A new process owns a new run ID. A request using an old identity fails its local lease check.

The command applies to an ordinary `--gpu-waves` run started with this revision or later. A dispatcher already running an earlier revision must first reach its normal stopping point.
