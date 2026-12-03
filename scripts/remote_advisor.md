# Private TCIN inference on Kaggle

The local dispatcher saves distinct synthetic Workbench states in SQLite. Each new GPU job receives one fixed packet embedded in a private Kaggle notebook version. The controller polls that exact version and retrieves one signed JSON file through the official Kaggle CLI. All communication between the machines uses private Kaggle files and version status. The local process opens zero listening ports. OpenRouter credentials stay with the separate actor dispatcher.

## Normal operation

Use the project's virtual environment with the cloud dependencies and an authenticated Kaggle account. The registration in `testing/bench/results/trained-summary.json` pins both full checkpoints. The controller verifies the hash of every registered predictor file before packaging. Kaggle needs internet access to install the pinned inference dependencies and fetch the public backbone weights.

```sh
.venv/bin/python scripts/remote_advisor.py status
.venv/bin/python scripts/remote_advisor.py quota
.venv/bin/python scripts/remote_advisor_supervisor.py serve
```

A fresh queue needs an initial verified packet of genuine registered states. Run the one-packet command below after the first states are enqueued. The supervisor then signs its local heartbeat and references the latest verified pair of checkpoints. An explicit previous stop persists until the operator runs `remote_advisor_supervisor.py resume`. The stop command prevents new versions and lets an already submitted file complete.

```sh
.venv/bin/python scripts/remote_advisor.py batch --batch-size 160 --publish-probe-to runs/remote-advisor-smoke/verified-smoke.json
.venv/bin/python scripts/remote_advisor_supervisor.py status
.venv/bin/python scripts/remote_advisor_supervisor.py stop
```

The standard trigger is 160 distinct pending requests. The dispatcher can publish a smaller final frontier when every remaining runnable episode in the block is waiting. The supervisor checks freshness and exact coverage. Each submission takes at most 300 ordinary states. Newly arriving requests wait for a later version. A single controller lock prevents duplicate submissions. The controller checks that paid scaling is off and the full bounded timeout plus a 300 second reserve fits the current free allowance.

## What a result proves

Every packet begins with two successive synthetic probe pairs, each evaluated by Harrier 0.6B and Qwen3 8B. The notebook checks the complete mounted adapter, heads, calibration and model metadata against registered hashes. It then evaluates the ordinary records individually with the existing native predictor, sharing cached weights and schema representations.

The notebook signs its complete output with a one-use Ed25519 key generated on the GPU host. Trust in the public key comes from the authenticated output of the pinned Kaggle version. The signature binds the session, input hash, ordered IDs, weights, predictor identity, probe order, timings and every native result. The controller verifies the file and validates every tool prediction against the corresponding observable catalogue. Only then does it publish the proof and commit all predictions atomically to SQLite. Subsequent reads compare each stored result with its signed digest. Historical sessions retain their original evidence format.

For file packets, `claimed_at` means local packet assembly. `queue_seconds` spans enqueue to that lease. `observed_to_completion_seconds` also covers admission, model loading, prediction, download and verification. `gpu_seconds` measures the CUDA-synchronized native predictor on one model-state pair. The four probes are excluded from ordinary latency and hint denominators.

## Recovery and reporting

Retain the private database, queue journal, session directory, input manifest, staged notebook, controller, probe registration, verified proof and final signed file together. The transaction supports replay after a crash between verification, SQLite publication and final local acknowledgement. A confirmed version is always polled and collected by its original number.

```sh
.venv/bin/python scripts/remote_advisor.py recover --publish-probe-to runs/remote-advisor-smoke/verified-smoke.json
.venv/bin/python scripts/report_variant_a_gpu_sessions.py
```

If Kaggle accepted the upload but the acknowledgement was interrupted, identify its version in the private notebook history. Use the recovery command with `--recover-version N`. Recovery obtains that version through the official CLI and checks privacy plus the exact submitted code cells before adopting it. A confirmed failure releases pending ordinary leases. Missing evidence or mismatched output keeps the records unavailable for paid continuation.

The public session table contains aggregate counts, receipt hashes, timings and comparable account-level quota snapshots. Private packets, observations and provider responses stay under the ignored study directory.
