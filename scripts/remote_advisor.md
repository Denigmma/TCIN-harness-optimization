# Private remote TCIN inference

The local Workbench dispatcher supplies each post-tool observable context to one of the two released full advisors. OpenRouter and Codex calls stay with the dispatcher. The Kaggle notebook restores Harrier 0.6B and Qwen3 8B, checks every checkpoint file against the release record and returns the native prediction, including the calibrated gate and its rendered feedback.

## Launch and readiness

Use the project Python environment with the cloud extra. Warm mode also needs the official Cloudflare cloudflared binary on the controller. Pass its location with `--cloudflared`. The current macOS arm64 installation is under the ignored `.kaggle-staging/remote-advisor-tools/` directory. The private Kaggle account must have access to both trained kernel outputs and to a GPU. A successful submission confirms a notebook version. GPU allocation is a later event. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) · [cloudflared releases](https://github.com/cloudflare/cloudflared/releases)

Run these commands from the repository root. Start the production worker when the study dispatcher is ready to issue jobs. Its prewarm adds four synthetic, non-billable predictor requests.

The study's macOS arm64 controller uses cloudflared 2026.11.2. The downloaded release archive has SHA-256 `f6d58eeec91ad1ec5fd1f7e4a587303772929b2625be5d24068033851c36ff55`. Use the platform-specific asset and its published digest when reproducing on another host. [Release 2026.11.2](https://github.com/cloudflare/cloudflared/releases/tag/2026.11.2)

```sh
.venv/bin/python scripts/remote_advisor.py quota
.venv/bin/python scripts/remote_advisor.py serve --prewarm --idle-seconds 240 --max-seconds 7200
```

In another terminal, wait for the following command to succeed before dispatching paid episodes. For a prewarmed session it checks recent authenticated contact, at least 30 seconds of idle and lifetime headroom, and both sequential probe waves. Each wave is a shared synthetic state evaluated by the two authentic GPU predictors. The second input reaches the worker only after the first pair of answers arrives. The local process must stay running.

```sh
.venv/bin/python scripts/remote_advisor.py ready
.venv/bin/python scripts/remote_advisor.py status
```

When the dispatcher has stopped issuing requests, run `.venv/bin/python scripts/remote_advisor.py drain`. The worker finishes pending and leased inputs and exits. It also exits on idle, loss of contact or its lifetime limit. The controller downloads the versioned private receipt. Kaggle enforces a separate outer runtime limit, including time allowed for dependency setup.

For the full Variant A run the planned worker window is five hours with an eight-minute idle cutoff. `--max-sessions 3 --standby-seconds 300` lets the controller open a later finite version only if new unfinished work exists. During standby the local queue poll consumes no accelerator time. Each admission checks that Kaggle pay-to-scale is disabled and preserves the returned quota in the session directory. A confirmed terminal version, its controller journal, staged source and receipt remain under `sessions/`.

## Client

For a standalone synthetic transport check, use a fresh queue outside the production directory:

```sh
.venv/bin/python scripts/remote_advisor.py serve --queue-dir runs/remote-smoke-reproduction --smoke-waves
.venv/bin/python scripts/remote_advisor.py verify-smoke --queue-dir runs/remote-smoke-reproduction
```

The second input state becomes available only after both models answer the first one. The verifier requires two two-state waves in the pinned Kaggle log, the expected checkpoint digests, matching contexts, valid native decisions and four durable GPU results. It writes `verified-smoke.json` in the smoke queue.

An admitted production session can verify the same sequence before ordinary work. With `serve --prewarm --publish-probe-to runs/remote-advisor-smoke/verified-smoke.json`, the worker returns an encrypted per-wave acknowledgement with its session, pinned public key, source digest, complete checkpoint file hashes and exact input IDs. The controller revalidates the four native outputs from SQLite and saves a verified receipt both in the named location and under its session directory. The SHA-256 of those exact bytes appears as `prewarm_receipt_sha256` in the production queue's `current.json`. The current session stays in the `prewarming` phase until both waves are verified. Ordinary pending rows cannot be claimed during either probe wave.

```python
from tcin_harness.remote_advisor import RemoteAdvisor

advisor = RemoteAdvisor("qwen3-8b", "runs/variant-a-v1/advisor", timeout=1800)
diagnosis = advisor({"context": observed, "tools": current_schemas})
message = diagnosis["feedback"]
```

Independent episodes can wait on different threads or in different processes. Each episode must wait for its own prediction before making its next dependent actor call. `predict_batch(records)` registers a group at once and restores the original order. The worker claims a wave across pending episodes, scores each distinct state through the existing singleton predictor, and reuses the loaded weights and frozen schema embeddings. The SQLite primary key incorporates the model, protocol, observable prefix and ordered schemas. Replay requires the same advisor state. The upstream dispatcher must persist each billed actor response before requesting advice, so recovery can resume that prefix.

`remote_advisor.wait_seconds` measures wall time from this caller's queue lookup until return, including SQLite polling. `queue_seconds` measures time from initial insertion to the first worker claim. `gpu_seconds` is the synchronized duration of the loaded GPU predictor call; it includes tokenization, transfers and the native forward pass. Checkpoint loading and network transport fall outside that timer. A cache hit carries zero new GPU and queue time. Its original measurements remain in `origin_gpu_seconds` and `origin_queue_seconds`. Concurrent callers may join the same in-flight state; use distinct `remote_advisor.id` values when summing compute. The notebook's total runtime and Kaggle's reported quota consumption are separate quantities.

## Transport and recovery

Warm mode accepts one application operation at the local relay route and exports the study's synthetic Workbench states only. The compact record includes the context and original catalogue. The validator checks the registered first goal, complete schema digest and size bound. Research callers are responsible for supplying only synthetic Workbench histories. The local server binds to loopback. A temporary HTTPS relay carries end-to-end encrypted job and prediction envelopes. The Kaggle version contains the controller's ephemeral public key. The controller authenticates the worker public key against the same version's private Kaggle log. Only the two processes hold their ephemeral private keys. An unrelated client cannot claim work. The Cloudflare subprocess receives no Kaggle or actor credentials. The notebook has a finite prediction loop and uses synthetic study data. [Kaggle Acceptable Use Policy](https://www.kaggle.com/aup)

The SQLite database and session journals live under the queue directory. They retain completed predictions across process restarts. `AdvisorTimeout` keeps an unresolved state queued. The caller can reattach with the same input. A terminated local relay loses its ephemeral key. Run `remote_advisor.py recover` after the previous finite GPU worker reaches a terminal state, then start a new worker for unfinished states. The controller prevents a second submission while the previous version is unresolved. A submission interrupted before writing its version number needs the confirmed version supplied through `--recover-version N`. Concurrent recovery is protected by the queue's dispatcher lock.

On installations where warm transport is unavailable, the official Kaggle batch mode embeds a wave in one **private** notebook version. This incurs one GPU admission and model load per distinct wave. No relay or Kaggle secret inside a notebook is required. The same queue and digest apply. The following commands submit or recover one normal wave and flush one small final wave, respectively.

```sh
.venv/bin/python scripts/remote_advisor.py batch --min-batch 8 --batch-size 48
.venv/bin/python scripts/remote_advisor.py batch --flush
```

Run the batch command for each wave of independent pending episodes. When fewer than eight episodes can progress, use an explicit tail flush. If output collection is interrupted, the same command collects the pinned version and verifies the entire set of input IDs before committing any predictions. Failures are retained as operational outcomes; a missing response must never be treated as an abstention.

For unattended fallback, `serve-batches --min-batch 8 --batch-size 48` collects full waves automatically. The local `drain` command flushes the remaining smaller wave and closes the dispatcher. When the number of active episodes can fall below the minimum mid-study, add `--flush --coalesce-seconds 30` to permit an undersized wave after the coalescing interval. This fallback may need a new Kaggle admission for every dependent step. A warm worker can process all such steps in a single admitted session.

## Measured preflight

On 2 December 2026 private GPU version 2 served both stages on Tesla T4 hardware. The controller first observed `RUNNING` 2,809.8 seconds after confirmed submission. The worker recorded 205.0 seconds from the start of its exchange loop to completion of the fourth prediction, including the first load of both pinned checkpoints. The two Harrier predictor invocations took 1.925 and 0.463 seconds. The corresponding Qwen invocations took 2.753 and 3.731 seconds. Each returned a nonempty native feedback string. The study has separate task-outcome measurements for evaluating that feedback.

Four ordinary post-tool states subsequently used the same loaded session. The controller and study marker matched on the SHA-256 of the entire live receipt, session and authenticated worker public key. The local evidence is in `runs/remote-advisor-smoke/verified-smoke.json` and the matching session directory under `runs/variant-a-v1/advisor/sessions/`. A deployment should use its own readiness check and fresh probe receipt.

At the planned handoff, the final private version-2 receipt and its SQLite owner both recorded 114 distinct predictions, including the four probes. Harrier emitted 31 hints in 54 ordinary states, with median and nearest-rank p95 predictor times of 0.263 and 0.301 seconds. Qwen emitted 35 hints in 56 ordinary states, with median 2.954 and p95 3.062 seconds. The 110 ordinary predictor calls took 181.12 seconds in aggregate. The worker loop was alive for 3,188.5 seconds and the controller observed 3,232.8 seconds from first running status to receipt collection. These measurements include different scopes, and the per-state predictor interval is wall time around the synchronized native computation. The remaining free allowance announced by Kaggle at closure was 49,602.49 seconds.

The first experimental version exited after its initial attestation deadline. Kaggle's live SSE contained the public key while its one-shot logs endpoint returned an empty snapshot during execution. The final snapshot contained the public key. That version served zero states. The corrected controller reads the official version-pinned live stream.

## Free-quota wave supervision

The paid dispatcher can park an episode at a real post-tool input and visit another already planned episode in the same block. It persists the billed actor response, exact frozen state ID and available tool inventory. It replays that paid response and the deterministic tool observation when the matching GPU result becomes visible. Upstream provider concurrency, model selection, order within a resumed trajectory and the calibrated feedback stay fixed. Different episodes can finish at different calendar times. Keep request timestamps when interpreting a long study.

```sh
.venv/bin/python scripts/remote_advisor_supervisor.py serve --min-pending 160 --reserve-seconds 300
.venv/bin/python scripts/remote_advisor_supervisor.py status
.venv/bin/python scripts/remote_advisor_wave_plan.py
```

The supervisor requires an existing verified two-tier prewarm as initial evidence. It can adopt a running private worker while the dispatcher switches modes. After the parked dispatcher verifies the signed supervisor heartbeat, drain the previous continuously warm worker with `scripts/remote_advisor.py drain`. The current wave finishes its accepted work and releases its GPU. The controller's drain flag also prevents the previous process from submitting another continuous version. During the transition the exclusive local worker lock serializes submissions.

For a coordinated handoff, start with `--adopt-only`. This latch allows verification of the currently loaded worker while preventing every new GPU submission. Once the parked dispatcher is ready, run `scripts/remote_advisor_supervisor.py release` with the same queue directory. The release includes the current supervisor's nonce. A stale release file cannot arm a future adoption-only process.

The usual admission threshold is 160 distinct, eligible, genuine waiting states. A fresh complete frontier from the sole dispatcher permits a smaller drain when all remaining runnable episodes are parked. A frontier older than 45 seconds cannot open a new session. Backlog workers close on their first empty queue after the existing backlog and four prewarm inputs have been processed. The idle safety limit is 12 seconds. A small end-of-block frontier gets a bounded 20-minute worker with a 120-second idle cutoff to serve successive dependent states. The notebook runs the existing predictor once per state and reuses weights across its waves.

Every new version checks pay-to-scale and its official current free allowance immediately before submission. The outer timeout plus a 300-second reserve must fit. When less than 1,800 seconds remain for the smallest next version, further admission pauses. While waiting, the local process samples quota at five-minute intervals. It can resume once a new free allowance is available. The heartbeat is signed and bound to the local queue and OS lock. A stale heartbeat or quota hold stops approval of new paid decisions. A changed model, proof, state ID or result provenance raises an operational failure.

Each registered session stores a compact `probe-registration.json` with its two groups of probe IDs, the immutable `verified-smoke.json`, `controller.json` and its final GPU receipt. The queue database adds a completion clock in the same transaction that publishes each new result. For records scored before this clock existed, completion time remains empty. `verify_result` binds a returned native record to its model, state digest, owner session, weight/source proof and raw result hash. The reported enqueue-to-completion time includes deferred batching and cold admission. `gpu_seconds` retains only the synchronized per-state predictor call. The dispatcher can record the additional interval from durable completion until resumption separately.

`scripts/remote_advisor_supervisor.py stop` prevents new waves and drains an owned active wave. A subsequent intentional `resume` clears the operator stop. After a host restart, restore the private queue database and each session's controller/probe evidence, start the supervisor, verify its fresh identity and let the existing paid dispatcher resume from its own journals. A lost local tunnel can take until the finite worker's outage deadline to close. The supervisor resolves the prior pinned Kaggle version before admitting another. An ambiguous unversioned submission or repeated failed versions require an operator to reconcile the private version before spending more compute.
