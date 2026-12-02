# Workbench on a private Kaggle CUDA host

The recommended study runs one actor request at a time. Block 1 has 240 two-turn episodes across 24 conditions. Its central estimate is $5.45. This is a traffic estimate, and `--stop-after-block 1` limits work by case count. [Budget](openrouter-budget-v2.md)

## Prepare the host without an OpenRouter key

From the populated local checkout, package the exact runner, all 330 files of dataset V6 and all nine registered checkpoint directories. The packer verifies data and checkpoint hashes, includes the small trained adapters and heads, and prints the SHA-256 of the entire ZIP. Keep that digest outside Kaggle. The archive excludes `.env`, previous runs and base models. The same bytes can be rebuilt from the released checkout, dataset and training outputs. [Dataset V6](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization/versions/6) · [Checkpoint paths, pinned kernels and hashes](../testing/bench/results/trained-summary.json)

```bash
.venv/bin/python -m scripts.workbench_host pack --out outputs/workbench-host/workbench-host-v6.zip
```

Attach this ZIP as a private input to one private notebook. Select the CUDA GPU and keep the original container image and GPU type for later sessions. The following commands run in the same Bash terminal. `BUNDLE_SHA` is the independently saved digest. Use `/kaggle/temp` for the working copy and base downloads. The four base snapshots currently occupy about 23 GiB. Keep `/kaggle/working` for receipts and exported files. [Kaggle environments and versioned outputs](https://www.kaggle.com/docs/notebooks)

```bash
set -eu
bundle=$(find /kaggle/input -type f -name workbench-host-v6.zip -print -quit)
: "${BUNDLE_SHA:?Set BUNDLE_SHA from the trusted local packing log}"
printf '%s  %s\n' "$BUNDLE_SHA" "$bundle" | sha256sum -c -
mkdir /kaggle/temp/tcin-workbench
cd /kaggle/temp/tcin-workbench
python -m zipfile -e "$bundle" .
python -m pip install -e '.[model,claude]'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python scripts/fetch_backbones.py
python -m testing.bench.plan_v2 --profile recommended --dry-run
python -m scripts.workbench_host preflight --cuda --out /kaggle/temp/workbench-check
```

The GPU preflight invokes `run_v2` on `source-search-01` using the offline actor. Four framework checks exercise their real runtimes, including the Claude subprocess. Five separate native checks load every checkpoint used by the recommended plan, including both Qwen NF4 models. Each check requires two successful turns, an actual advisor call and zero actor charges. `preflight` saves receipts and `constraints.txt`. On a resumed host, restore that file from the journal first and add `-c /kaggle/working/study-v2/constraints.txt` to the `pip install` command. Use the same input ZIP and base revisions. The paid dispatcher verifies the control and treatment protocol including backend package versions, Python and CUDA device identity. [Runtime fingerprint](../testing/bench/run_v2.py)

## Dispatch just the approved block

Keep these one-off commands in the interactive console. Kaggle **Save & Run All** starts a separate session. Replaying a paid cell there with an empty journal would start a second study. Keep a single running writer and record its session, the input ZIP digest and journal generation on the operator's durable machine before each live launch. Mark the generation active until its successor has been downloaded and verified. Only attach the named Kaggle secret once the run has been approved.

From the project directory, use Python in the console for the initial launch. The child process receives the secret from Kaggle Secrets. Its value is never printed. A failed launch can leave valid receipts; snapshot them before closing the session.

```python
import os
import subprocess
import sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient

project = Path('/kaggle/temp/tcin-workbench')
study = Path('/kaggle/working/study-v2')
resume = False  # Set True only when continuing the verified latest journal.
assert (study / 'study.json').is_file() if resume else not study.exists()
command = [sys.executable, '-m', 'testing.bench.plan_v2', '--profile', 'recommended',
           '--execute', '--stop-after-block', '1', '--output', str(study)]
if resume:
    command.append('--resume')
subprocess.run(command, cwd=project, check=True, env={
    **os.environ, 'OPENROUTER_API_KEY': UserSecretsClient().get_secret('OPENROUTER_API_KEY'),
    'TCIN_ENABLE_LIVE': '1', 'HF_HUB_OFFLINE': '1', 'OPENAI_AGENTS_DISABLE_TRACING': '1',
})
```

## Seal and recover the same journal

After the dispatcher and its children exit, take the following steps from the project directory. The snapshot takes the same exclusive locks as the parent and every arm, and preserves `study.json`, receipts, partial billing records, seals, summaries and constraints. Use a fresh archive name for each generation. Download the ZIP from the private session **before ending it**. Compare its SHA-256 on the durable machine to the hash printed on the host. Record that verified hash as the latest closed generation.

```bash
cp /kaggle/temp/workbench-check/constraints.txt /kaggle/working/study-v2/constraints.txt
python -m testing.bench.study_outcomes --study /kaggle/working/study-v2
python -m scripts.workbench_host snapshot --study /kaggle/working/study-v2 \
  --out /kaggle/working/study-v2-gen01.zip
```

On the next private host, attach the verified latest archive alongside the original input bundle. Restore into a newly created writable directory. `JOURNAL_SHA` must come from the durable operator record. Change `gen01` to the latest closed generation.

```bash
set -eu
archive=$(find /kaggle/input -type f -name study-v2-gen01.zip -print -quit)
: "${JOURNAL_SHA:?Set JOURNAL_SHA from the latest verified closed generation}"
printf '%s  %s\n' "$JOURNAL_SHA" "$archive" | sha256sum -c -
mkdir /kaggle/working/study-v2
python -m zipfile -e "$archive" /kaggle/working/study-v2
test -f /kaggle/working/study-v2/study.json
```

Inspect `outcomes.json`, then resume with `resume = True` and the same absolute block ceiling. Completed cases are reused. An in-flight turn can already have been billed; it becomes `unknown_outcome` and is never automatically retried. If a session disappears after dispatch and only a pre-dispatch snapshot survives, its missing receipts cannot be reconstructed from that ZIP. Keep the generation unresolved and stop dispatch. File locks apply to one filesystem only. Reusing the previous generation on another host can duplicate paid calls. [Interruption and receipt semantics](workbench-v2.md#paid-dispatch-integrity)

The shipping package was extracted into a fresh environment and installed from scratch. The keyless four-framework check passed all eight turns. The stopped-journal recovery check reproduced all 22 files byte for byte and rejected snapshots while either the parent or a child held its lock.

## Recorded CUDA acceptance

The complete GPU preflight ran in a clean private Kaggle notebook on a Tesla T4. The captured cell timestamps start at 20:25:09 and end at 20:33:23 Moscow time on 1 December 2026. All nine arms passed both turns of `source-search-01`. Each arm took six scripted actor decisions, four tool calls and four advisor calls. Actor charges were $0. Dependency installation took 34.62 s, checkpoint verification and downloading the four pinned bases took 230.89 s, and all nine arm processes together took 228.48 s including model loading.

| Native checkpoint | Passed turns | Hints sent | Advisor time, s | Two turns, s |
|---|---:|---:|---:|---:|
| Harrier 270M matched reference | 2/2 | 4 | 0.80 | 0.80 |
| Harrier 270M without strategy | 2/2 | 0 | 0.76 | 0.76 |
| Harrier 0.6B | 2/2 | 4 | 2.30 | 2.30 |
| Qwen 4B NF4 | 2/2 | 3 | 5.61 | 5.61 |
| Qwen 8B NF4 | 2/2 | 4 | 10.30 | 10.30 |

The last column times the two native turns after loading the checkpoint. The 270M ablation abstained on all four observations in this case. This run measures the integration and its overhead. The independent collector regraded all 18 turns from the saved evidence, checked the five complete checkpoint inventories and recorded each receipt digest. The version 1 notebook reported the overall pass count. The per-arm measurements in the table come from its individual receipts. [Private Kaggle version](https://www.kaggle.com/code/denismuradyan/tcin-workbench-cuda-preflight/versions/1) · [Executed notebook](../notebooks/executed/tcin-workbench-cuda-preflight-v1.ipynb) · [Metrics, timings and hashes](../testing/bench/results/workbench-v2/cuda-preflight.json)

```bash
.venv/bin/kaggle kernels output denismuradyan/tcin-workbench-cuda-preflight/1 \
  -p outputs/workbench-host/v1 --page-size 100 -q
.venv/bin/python scripts/collect_workbench_cuda.py --version 1
```
