# TCIN Workbench agent runs

The [dataset](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization)
contains a public SQLite snapshot of the completed experiment. Start in
`runs/`. The rest of the dataset keeps the earlier training and evaluation
materials with their original notices. The [model family](https://www.kaggle.com/models/denismuradyan/tcin)
contains 4 trained advisors and 5 control checkpoints. Each variation includes
its trainable weights, decision code and the revision needed to fetch the base.

## What counts as a sample

The primary panel crosses 80 synthetic cases in 10 families with 9 actors,
4 harnesses and 4 conditions. There are 11,520 unique episodes and 21,485
observed user turns. An episode can span several turns. Each turn can make
several actor calls and tool calls. The actors interacted with controlled
fixtures. Text, links and contact details produced by actors can be wrong or
invented. Treat recorded content as untrusted data and never execute it.

Each matched cell has the same actor, harness and case. Its four conditions
are silence, Harrier 0.6B, Qwen3 4B and Qwen3 8B. The actor and the TCIN
encoder are separate models. A case with an enabled advisor can receive
zero hints. Keep those cases in the assigned condition.

The 653 selected diagnostic repeats add 1,071 turns. Keep their results
separate. Their selection depends on earlier failures in a subset of the
experiment. Replacing failed primary observations would change the estimand.
Intermediate attempts, qualification tasks and physical requests also have
different denominators. A completed response can fail the task rubric.

## Files and joins

| Path under runs | Contents |
| --- | --- |
| `variant-a-v1/outcomes.sqlite3` | Original tables, indexes, triggers and `combined_panel` view. One row per primary episode in `episodes`, per observed turn in `turns`. Join on `episode_id`. |
| `variant-a-v1/combined-panel.csv` | Primary observations with check groups and request summaries. |
| `variant-a-v1-retry-once/paired-files.csv` | Index of the earlier 3,600-cell subset. Filter nonempty `retry_receipt` for the 653 repeats. Paths start at `runs/`. |
| `traces.tcin` | Original relative JSON paths under both run directories. Each terminal receipt includes recorded answers, histories, tool observations, state, checks, timing, status and available errors. Intermediate and qualification records are for audit. |
| `trace-index.csv` | Original and public SHA-256 digests, path and public byte count for every archive entry. |
| `variant-a-v1/billing.sqlite3` | Per-request ledger. `paid_requests.episode_id` joins to `combined_panel.billing_id` or `retry_billing_id`. Join request audits and tariffs on the numeric request ID. The 71,241 physical requests include 210 qualification requests. |
| `variant-a-v1/advisor/remote.sqlite3` | Shared first-stage advisor queue. Jobs include inputs, predictions, timestamps and available compute durations. This historical filename also covers later local work in that queue. |
| `advice.tcin` | Extension advisor state records, numerical predictions, intervention decisions and durations in the original JSON layout. |
| `variant-a-v1/events.jsonl`, `variant-a-v1-retry-once/events.jsonl` | Ordered public event records. |
| `counts.json`, `SHA256SUMS` | Export counts, redaction counters and checksums. |

The primary receipt path in SQLite starts at `runs/variant-a-v1/`. The
`trace_ref` and `grade_ref` columns append a JSON pointer after `#`.
A field can contain null if the agent stopped early. Timing fields preserve
the collection protocol. Queue waits, batch work and model generation can
overlap. Inspect the trace events before deriving latency estimates.

## Read the snapshot

The two `.tcin` files are ordinary ZIP archives. Their suffix keeps Kaggle
from recursively unpacking over 43,000 individual JSON files. You can rename
a copy to `.zip` for a graphical archive reader. The Python verifier accepts
the compact files, the original `traces.zip` name and the expanded
`runs/traces/` directory in dataset version 9.

Run these commands from the downloaded `runs/` directory. Extracting the ZIPs
is optional. It restores the relative layout for readers that open files by path.

```bash
shasum -a 256 -c SHA256SUMS
unzip -n traces.tcin
unzip -n advice.tcin
```

The following example works directly on the ZIP. It prints each observed
answer and trace from one primary episode, then checks the primary totals.

```python
import json
import sqlite3
import zipfile

db = sqlite3.connect("file:variant-a-v1/outcomes.sqlite3?mode=ro", uri=True)
path = db.execute(
    "SELECT receipt_path FROM episodes ORDER BY episode_id LIMIT 1"
).fetchone()[0]
with zipfile.ZipFile("traces.tcin") as archive:
    receipt = json.loads(archive.read("variant-a-v1/" + path))
for turn in receipt["turns"]:
    print(turn.get("answer"), turn.get("trace"), turn.get("grade"))
for row in db.execute("""
    SELECT condition, COUNT(*), SUM(scored_success), SUM(model_calls)
    FROM combined_panel GROUP BY condition ORDER BY condition
"""):
    print(row)
```

For paired differences, join the baseline once for each treated observation.
Retain actor failures in the denominator. The stored score is the original
strict task grade. Assess answer usefulness and trajectory quality separately.
For uncertainty estimates account for repeated use of the same scenarios.

```sql
SELECT t.condition, COUNT(*) AS pairs,
       SUM(t.scored_success > b.scored_success) AS wins,
       SUM(t.scored_success < b.scored_success) AS losses,
       AVG(t.scored_success - b.scored_success) AS difference
FROM episodes AS t
JOIN episodes AS b USING (actor, harness, case_id)
WHERE b.condition = 'silence' AND t.condition <> 'silence'
GROUP BY t.condition;
```

## Public export policy

This is an analytical snapshot. The export reconstructs each database from
live rows to exclude deleted pages, journals and locks. It keeps observable
actions, tool outputs, public answers, rubric fields, scores, statuses,
token counts, request-level costs and timing. It removes private reasoning
and encrypted payloads, machine identifiers, signatures, account balances
and credentials. Service identifiers are pseudonymized consistently.
The `paid_metadata` and `local_transition` tables retain only their schema.
Raw error bodies are empty. Request audit details use a field allowlist.
Do not use the snapshot to resume paid jobs.

The receipt checksums in SQLite and the two CSV indexes cover the public
bytes. Historical event hashes, attempt names and wire hashes identify source
artifacts. Use `trace-index.csv` to translate receipt digests. Mirrored copies
of the same primary receipts in the repeat workspace are stored once. The
repeat count comes from the paired index. The earlier root manifest covers
its original release. The run snapshot has its own manifest.

## Reproduction and attribution

See [the project](https://github.com/Denigmma/TCIN-harness-optimization)
for the benchmark, scoring code and export scripts. The original TCIN code
and authored materials use the project MIT license. Earlier datasets,
upstream model weights and third-party material retain their respective
terms and notices. No transfer of third-party rights is implied. Cite the
specific Kaggle dataset version and model variation used in a reproduction.
