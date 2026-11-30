# Paired participant pilot

Each participant sends the same messages to two copies of an actor running in the same harness. One copy receives feedback from a selected TCIN checkpoint after tool calls. The other copy gets ordinary tool results. The server randomly assigns the two copies to A and B once per chat. A participant can compare complete conversations before choosing a side. The assignment, timing, traces and tool feedback stay server-side.

## Start the local demo

For a fresh checkout, create an isolated environment from the repository root. The CPU demo has a Python 3.12 constraints file with exact versions and platform markers. The model and cloud extras are separate.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c testing/server/pilot-cp312-constraints.txt -e '.[test]'
.venv/bin/python -m pip check
```

Start the server from that same directory.

```bash
TCIN_ENABLE_LIVE=0 .venv/bin/python -m uvicorn testing.server.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Enter a name or pseudonym, read the consent text and save the recovery code shown on first login. This browser remembers the login through an HTTP-only cookie for 90 days. Returning on another device, clearing cookies or logging out requires the name and recovery code. The server stores credential hashes.

Choose a harness, actor and TCIN version before sending the first request. The selections remain fixed throughout that chat. The offline actor returns scripted answers using the local catalogue and the demo advisor supplies a fixed hint. Both are intended for integration tests. They have no measured model quality.

## Participant task

Use the simulated service catalogue. For example, ask the agent to find an available offer within a budget including fees. In a later message change one constraint, ask it to verify a detail, and check what it actually reserved. The tools expose inventory, policies, offer details and reservations. They operate on a separate copy of the same initial state in each arm. The shared tools can also read attached text, locate numbered passages, aggregate tabular data and calculate. An alternative task is to upload a CSV ledger and a PDF policy, ask for a filtered total, then request the rows and policy passage supporting it. Both copies receive every participant message. Their subsequent tool calls, results, memories and reservations can diverge.

The first vote opens after five complete pairs. Participants may continue up to ten messages and update their evaluation at each later prefix. Select A, B or a tie. Optional checkboxes attach each issue to the specific side that showed it. A free-text note records the reason for the preference. Progress bars count up to five messages in the longest chat for each actor, harness and TCIN configuration. Opening the progress panel also shows which configurations have a vote.

A participant can attach up to two files of 3 MiB each per turn. UTF-8 TXT, Markdown, CSV and TSV, text-based PDF and DOCX are extracted as text, up to 20,000 characters per file. PDFs have a 24-page limit. Scans need to be submitted as images for an image-capable actor. The service accepts PNG, JPEG or WebP up to 12 megapixels, resizes the longest side to 1,600 pixels, removes source metadata and sends JPEG bytes. Text-only actors reject image uploads before either branch runs. File contents and follow-up messages are identical for both arms.

## Connect trained checkpoints

Set `TCIN_CHECKPOINT_ROOT` to the local directory containing downloaded artifacts. The default is `outputs/`. The server searches for `model.json` manifests with adjacent `heads.safetensors`, `adapter/adapter_config.json` and `adapter/adapter_model.safetensors`. The relative path identifies the TCIN version and is stored with every conversation. Model loading uses `tcin_model.load_advisor` on the inference host. On the inference host install the model group with `.venv/bin/python -m pip install -e ".[model]"` and provision a device that can load the selected encoder. Keep each evaluated checkpoint in its own immutable directory.

Paid actors appear only when `TCIN_ENABLE_LIVE=1` and `OPENROUTER_API_KEY` are configured. They require a trained checkpoint. Actor names, pricing and supported input modalities come from `configs/actors.json`. Use the live flag only for an approved run, in a process launched with the correct environment or uvicorn's `--env-file .env`. Keep the service bound to loopback for local checks. If the pilot later uses a tunnel, terminate HTTPS at the trusted proxy and configure uvicorn to accept forwarded headers only from that proxy.

## Data and export

The default database is `testing/server/storage/pilot.sqlite3`. Set `TCIN_PILOT_DB` before startup to use a separate database for deployment, offline smoke tests or a new cohort. SQLite runs in WAL mode. The directory contains participant data and should remain private. A live pilot sends the conversation and prepared attachments to the model provider through OpenRouter. Consent version and acceptance time are recorded at login.

| Table | Contents |
| --- | --- |
| users, tokens, consents | Stable participant ID, name, hashed device and recovery credentials, consent record |
| chats | Participant ID, harness, actor, checkpoint and blinded arm assignment |
| turns | Prompt, prepared attachments, two separate replies, branch histories, state, traces, token and timing metrics, retry state |
| attempts | Start and end of each branch attempt, status and error class for retries |
| votes | Conversation and prefix length, A/B/tie choice, side-specific criteria, comment and submission time |

An idempotency key identifies each client submission. The server persists each successful arm before showing the pair. If one branch fails, the interface offers to retry the missing reply with the original inputs. A lease prevents two simultaneous requests from running the same turn. A server crash can interrupt an external provider request after it was billed but before its response was saved. A retry can incur another charge in that case.

To export one record per rated conversation, run this command from the repository root.

```bash
.venv/bin/python -m testing.server.export testing/server/storage/pilot.sqlite3 outputs/pilot-votes.csv
```

The export uses the latest rated prefix, resolves A/B to TCIN/control, sums branch measurements through that prefix, and retains the pseudonymous participant ID, side-specific issues and comment. Earlier prefix votes remain in SQLite. Multiple chats by one participant are correlated. Summarize uncertainty by participant and report ties, sample sizes, configurations and dropouts. Exclude the offline actor and demo advisor from analyses of model quality. Review free-text comments before sharing an export.

The participant interface renders escaped Markdown and locally bundled KaTeX. The included KaTeX distribution carries its original MIT license in `testing/server/static/vendor/katex/LICENSE`. [KaTeX project](https://github.com/KaTeX/KaTeX)

## Verify the server

```bash
.venv/bin/python -m pytest -q tests/test_server*.py
```

For an HTTP and notebook deployment smoke test, also install `nbclient` and `ipykernel`. Run the command from the repository root after installing the constrained pilot dependencies.

```bash
.venv/bin/python -m pip install -c testing/server/pilot-cp312-constraints.txt nbclient==0.11.0 ipykernel==7.4.0
.venv/bin/python -m testing.server.verify_deployment
```

This check creates a temporary home, starts the ordinary uvicorn command on loopback, submits five paired turns and a vote, and takes a SQLite snapshot. It then executes the unmodified pilot notebook with a real Jupyter kernel, with internet-based package resolution disabled. Both the original browser cookie and a new device with the recovery code must restore the user's history. The recovered participant continues with a sixth message. The temporary databases and servers are removed at exit. The check requires free loopback ports for uvicorn and Jupyter.

The deployment smoke was verified on 29 November 2026 from a clean Git checkout on macOS arm64 with Python 3.12.14, FastAPI 0.165.0, uvicorn 0.55.0, nbclient 0.11.0 and ipykernel 7.4.0. The clean checkout started with no dotenv file, database, checkpoints or run outputs. Both HTTP processes exited cleanly. All 67 runtime constraints applicable on that platform matched the installed versions. The two remaining platform-specific rows apply to Windows or Emscripten. `pip check`, notebook lint and eight server tests passed. On 30 November 2026 the final pilot bundle passed the same HTTP and Jupyter smoke again from an isolated source copy. The local output tree and the Kaggle input index both discovered all six saved checkpoints: the four full backbones and the two 270M ablations. This check fingerprinted the artifacts without loading weights. The archive test also compares the deployed notebook to the current repository sources. The optional HTTPS tunnel and paid actors were disabled. A simulated tunnel-start failure verifies cleanup of its isolated agent and server.

The tests use disposable SQLite files and injected actors. They cover participant isolation and recovery, consent, blind rendering, voting limits, synchronized multi-turn histories, repeat submissions, partial failures, file parsing, export and rejection of cross-origin writes.

## Run the pilot on a Kaggle GPU

1. Import `notebooks/pilot.ipynb` into a **private interactive notebook**. It contains the server, interface, harnesses, TCIN inference code, registries and a SHA-256 checked source archive. A repository checkout and a separate code dataset are unnecessary. To refresh the embedded code after editing the repository, run `.venv/bin/python -m testing.server.bundle` and upload the regenerated notebook.
2. Attach the saved training notebook outputs via **Add Input**. Use their exact artifact versions across sessions. The notebook discovers completed head and adapter weights and fingerprints their content, so a change in Kaggle mount names preserves the identifier. Enable internet for package installation and downloads of pinned public base encoders. Select a GPU and set `USE_TRAINED=True` for checkpoint inference. The server lazily loads one backbone at a time. [Kaggle notebook inputs and versions](https://www.kaggle.com/docs/notebooks)
3. For an approved provider run set `ENABLE_LIVE=True` and grant access to `OPENROUTER_API_KEY` in Kaggle Secrets. To open an invited HTTPS endpoint set `OPEN_TUNNEL=True` and grant `NGROK_AUTHTOKEN`. The flags are independent and default to false. Uvicorn listens on loopback. The public session generates a fresh invitation URL that admits a browser before its normal participant login. Share it privately with the cohort. If the domain or browser changes, the participant uses their saved recovery code. [Kaggle Secrets](https://github.com/Kaggle/docker-python/blob/main/patches/kaggle_secrets.py) · [pyngrok connection API](https://pyngrok.readthedocs.io/en/stable/api.html)
4. Keep this interactive session running during the scheduled pilot. Review the notebook status between participants. To close it, set `STOP_SESSION=True` in the last cell and run that cell. The server disconnects the tunnel and saves a consistent SQLite backup in `/kaggle/working/tcin-pilot/pilot.sqlite3`. A background thread also refreshes the backup once per minute. Download the final file to private storage before ending the interactive session. Kaggle **Save & Run All** starts a separate execution and cannot reproduce participant actions performed in the interactive kernel. [Kaggle notebook execution and versions](https://www.kaggle.com/docs/notebooks)
5. Restore from the downloaded file, mounted privately as an input, by setting `RESTORE_SNAPSHOT` to its path. Automatic restore also supports a single attached `tcin-pilot/pilot.sqlite3` snapshot. The working copy, including existing cookies and votes, takes precedence if the current session is already running. Model inference and tool calls then execute on Kaggle while the volunteer uses a browser.

The private SQLite snapshot contains conversations and prepared attachments. Keep it separate from the MIT training dataset. Saved notebook outputs can include a temporary invitation URL when a tunnel is enabled. Local smoke tests exercise the packaged notebook, SQLite snapshot and recovery. Kaggle GPU inference, the public tunnel and metered actor calls are separate execution checks for the live pilot.

## Analyze participant preferences

Run the reporting CLI on a private snapshot. The JSON groups results by actor, harness and checkpoint. It excludes the offline actor and demo advisor by default. Add `--include-demo` for integration QA.

```bash
.venv/bin/python -m testing.server.report outputs/pilot.sqlite3 \
  --output outputs/pilot-report.json --bootstrap 5000 --seed 42
```

If the cohort has a study schedule, pass `--assignments path/to/assignments.csv`. Its columns are `participant_id,actor,harness,advisor`, with one planned configuration per enrolled participant per row. Repeated rows count once. The report includes planned cells with zero chats, participants who never started, participants who started without rating and starts outside the schedule. Without this file, the report counts observed starts and returns null for planned participation. The interface lets participants select configurations themselves. A/B randomization applies to the side receiving TCIN within a chat.

The operator-only SQLite view `pilot_vote_outcomes` decodes the preference and the issue flags for **every rated prefix**. It includes the internal participant ID, chat ID, configuration, rated turn, submission timestamp and an `is_latest` indicator. A local SQL query can inspect a particular prefix. The participant API serves only blinded answers and choices. Both reporting commands also support old snapshots through a temporary read-only view.

| Report field | Interpretation |
| --- | --- |
| `chats` and `participants` | Counts at the time of the snapshot. A chat becomes eligible after five completed pairs. Separate fields count chats below that threshold, eligible chats awaiting a vote, and chats that continued after their latest vote. An unrated chat may still be resumed. |
| `tcin_randomized_side` | Counts of created chats in which TCIN appeared on A or B. |
| `preference` | The last available rating in each chat contributes one win, tie or loss from the perspective of TCIN. |
| `participant_balanced_score` | Score each rated chat as 1 for TCIN, 0.5 for a tie and 0 for control. Average within each participant and then across participants. A score of 0.5 denotes equal preference under that scoring rule. |
| `ci95` | Percentile interval from seeded sampling of whole participants with replacement within that configuration. Each draw carries all of the selected participant's ratings. Zero or one rater yields no interval. Small cohorts give imprecise intervals. |
| `criteria` | For every issue, counts and fractions of rated chats flagging TCIN, control or both; each side contributes at most once per issue per chat. The denominator includes all rated chats. These optional flags measure reports of a problem, so an unchecked box cannot establish that the problem was absent. |

The JSON contains aggregate counts only. The per-chat CSV export retains pseudonymous IDs and free-text comments for the research team. Synthetic tests check both A/B placements, changing votes across prefixes, repeated ratings by one person, an untouched planned cell, attrition, and a known participant-balanced score.
