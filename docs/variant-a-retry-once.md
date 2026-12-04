# One additional attempt after an actor failure

This optional follow-up measures what happens when the same actor gets one fresh attempt at a task that previously ended in `actor_failure`. The primary study keeps the original outcome, including every failure. The repeat population is selected by the primary outcome. Recovery rates in this population cannot estimate an unbiased effect of TCIN or of a new provider.

## Eligibility and inputs

The live command requires all eight sealed blocks. It verifies the ZIP checksums, unpacks the final archive privately, checks the outcome index, rebuilds the independent report, regrades completed turns and reconciles the delivered billing decisions. It binds the live primary receipts and complete financial history to that snapshot. A pending charge outside the registered quarantine categories blocks the handoff. Confirmed charges and all remaining reserves count against the shared limit.

Each unique actor, harness, condition and case with terminal status `actor_failure` gets one assignment. This includes actor output limits, stopped outputs and exhausted episode budgets. Completed wrong answers and infrastructure failures are outside the population. A shared silence control receives one assignment. Cells take turns in a deterministic order. The frozen study seed and a digest of the full job fix the order within each cell. Concurrency, technical waits and partial coverage can change the completion order.

The alias `retry1-<original-id>` separates the new receipt, billing scope, lock and Codex clock. Both messages, the initial sandbox, case family, grading contract, tools, harness, actor, condition and original seed stay unchanged. Every new attempt starts at the first message with empty conversation history. An interruption resumes the existing scope using the ordinary replay safeguards. A terminal result is final even when the actor fails again.

The current registered provider epoch applies to all new calls. The script checks the provider qualification, historical boundary and tariff evidence. In particular, an original Baidu episode can have a CoreWeave repeat. Both use the same model identifier. The local worker and its signed activation must be available. A single explicit directory symlink points to the primary advisor queue. New predictor states run on Metal. An exact verified cache hit can retain a historical CUDA result. No Kaggle job or remote advisor service is started. Report provider and predictor changes alongside any subsequent recovery analysis.

## Offline inspection

Run from the repository root using the existing study environment. These commands make no provider calls and acquire no dispatcher locks.

```sh
.venv/bin/python -B -m scripts.variant_a_retry_once --preview-block 1
.venv/bin/python -B -m scripts.variant_a_retry_once
```

The first command sizes an earlier closed prefix. Its counts, routes and financial headroom describe that archive only. The second checks the final population and any existing continuation. It exits with a diagnostic until the final ZIP is present. The local archives, their adjacent checksums and the working directories must come from trusted study storage.

## Explicit live entry

Use only after the primary study closes and the additional spend has been authorized. Keep the ordinary local Metal worker running. The CLI accepts no alternate billing path, study root, model or route. This example requests at most ten remaining assignments, with up to two simultaneous provider calls.

```sh
.venv/bin/python -B -u -m scripts.variant_a_retry_once --live --limit 10 --workers 2 --max-in-flight 2
```

Omit `--limit` to cover all remaining assignments as funds permit. Worker count and physical concurrency default to one. Both are bounded by 30 and the physical limit cannot exceed the worker count. The original paid transport reserves before dispatch, counts concurrent exposure and enforces the registered key binding, ordinary ceiling of USD 36 including qualification, and absolute ceiling of USD 40. This procedure grants no additional budget. The existing qualification allowance stays within the same total. Budget exhaustion or a technical hold can leave part of the population unattempted.

### One financial continuation

The primary dispatcher lock and primary billing lock remain held throughout live execution. On first use a SQLite backup carries the entire original ledger into `runs/variant-a-v1-retry-once/`. That sibling ledger becomes the sole authority for further spending. All new rows use the existing ordinary transport and distinct prefixed scopes. SQL admission accepts only an opened assignment on its registered route. The secondary directory also contains the historical qualification records, protocol lineage and the earlier receipts required to verify the provider boundary.

Keep the primary directory in place. The new `retry-once-handoff.json` and `retry-once-claims/` beside the original study record the database identity, hashes, prior admissions and completed work. The primary outcome files, billing rows and ZIPs remain frozen. After handoff, never dispatch from the old ledger, run another clone, remove the markers or restore an older balance. The original executable has no knowledge of the new handoff marker after the locks are released. Exclusive use of this continuation is an operational requirement. A second invocation verifies the original cut, current database identity, manifest, code, copied evidence, receipts and payment lineage. A moved or restored database requires independent reconciliation.

### Stops and recovery

For a planned stop, use the ordinary cooperative drain command with the **secondary** directory. Read the exact current PID, run ID and design digest from its `dispatcher/active.json`. The control refuses stale identities. The scheduler stops admissions, lets active jobs return and records the checkpoint.

```sh
.venv/bin/python -B -m testing.bench.variant_a_study drain \
  --study runs/variant-a-v1-retry-once \
  --pid "$PID" --run-id "$RUN_ID" --design-sha256 "$DESIGN_SHA256"
```

After a normal stop, repeat the same live command. The limit applies to the remaining queue for that invocation. A documented, eligible rate refusal can use the existing bounded physical retry and cooldown checks for the identical decision. The script does not enable replacement of an undelivered 504 or an ambiguous Responses error. A delivered `quarantined_incomplete` response counts as terminal for replay only when the registered transport verifies its evidence. Its unresolved financial amount remains reserved.

After a process crash, first preserve both directories and check the private ledger, outstanding requests and original in-place files. Only if that inspection supports continuation, add `--resume-interrupted` to the explicit live command. The flag permits a verified extension of the last recorded prefix. It cannot repair a lost ledger, replace missing receipts, override an ambiguous in-flight turn or reset financial limits. A process killed between an admission and its first receipt can require manual investigation. Failures of provenance, unresolved delivery, incomplete handoff, or suspected filesystem rollback require a stop. The local hashes detect ordinary damage. They cannot protect against coordinated replacement of both directories.

## Records and interpretation

All run artifacts are private. The manifest binds the cohort to the original receipts and source archive. Per-episode receipts and the standard attempt archives retain the two-turn histories, tool use, model decisions and grades. The append-only events log records progress. The status, cell coverage and handoff checkpoints refresh between groups of up to 64 assignments and on orderly exit. The exit snapshot includes SQLite backups, the verified advisor files, claims and the technical summaries. An interrupted checkpoint can be marked for manual audit. Backups support verification. They are never automatically reopened for spending.

`status.json` distinguishes total confirmed spend, all held funds and the additional physical requests and charges above the primary cutoff. The total already includes the copied primary ledger. `coverage.json` groups technical status counts by actor, harness and condition. No repeat grades are pooled into a primary estimate. Reconstruct primary results from the original closed ZIP. For future secondary analysis, select only prefixed assignments in the manifest, distinguish technical completion from solving both turns, retain missing denominators and identify shared controls.

## Paired file index

After both collections close, run `.venv/bin/python -m scripts.variant_a_collection`. It checks the primary receipt hashes against the outcome database and the secondary hashes against the handoff record. It writes a private `paired-files.csv` and `collection.json` in the continuation directory. Resolve receipt paths relative to `runs/`. Each of the 3,600 rows retains the original observation. Only eligible rows have populated retry columns. The billing ID joins to `paid_requests.episode_id`. The CSV covers ordinary attempts. Study totals also include qualification. Treat unverified usage as missing in any token analysis.
