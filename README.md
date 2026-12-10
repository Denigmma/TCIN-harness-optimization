# TCIN Harness Optimization

TCIN is an external advisor for a frozen tool-using language model. After a tool returns an observation, the advisor reads the available history and tool catalogue, diagnoses the previous step, and scores a strategy and a tool. The harness can attach a short template to the observation in the agent's next ordinary call. The agent retains the full catalogue and chooses its own action.

The research question is whether a learned advisor can identify moments where sending a particular hint improves the rest of the task, at an acceptable cost in latency and tokens. Training signals include a measured contrast between sending a hint and remaining silent in a replayable service simulator. Performance on a real LLM requires a separate paired evaluation.

[Architecture and research question](docs/method.md) · [Thesis handoff in Russian](docs/thesis-handoff.md) · [Annotated bibliography](references/bibliography.md) · [Implementation record](reasoning-stages-of-implementation.md)

## Final Workbench analysis

[Full report, figures and paired examples (Russian)](docs/analysis/REPORT.md) · [Reproduction and tables](docs/analysis/README.md) · [Public SQLite snapshot](docs/kaggle-release.md) · [Kaggle Models](https://www.kaggle.com/models/denismuradyan/tcin)

The final analysis uses one trajectory per planned cell. It substitutes 275 completed retries regardless of correctness and keeps unresolved stops as failures. Control solved 567/2,880, Harrier 568, Qwen3 4B 551 and Qwen3 8B 603. The 8B difference was +1.25 percentage points with a descriptive family interval of −0.38 to +3.19. The two Qwen actors gained 40 tasks in total. The other seven lost four in aggregate. The retry policy was chosen after collection and applied where retries existed. The single-attempt reference below preserves the original comparison.

For the reported comparison, use [episode_metrics.csv](docs/analysis/tables/episode_metrics.csv). Its `replaced` field identifies each selected retry. The [run archive](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization/versions/10) keeps the first attempts and repeats separately. A direct query of its primary SQLite view reproduces the single-attempt counts below. [Version 11](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization/versions/11) includes both the archive and the final analysis.

A [second rubric](docs/analysis/annotations/CONTENT.md) checks equivalent action descriptions, unambiguous identifiers and evidence from earlier reads of immutable sources. It accepts 953, 968, 915 and 967 episodes respectively. Under this rubric the smallest and largest advisors finish one episode apart. [Coursework and thesis materials](https://github.com/Denigmma/Works_LaTex/pull/1) include the study design, equations and defense slides.

## Frozen single-attempt collection

Collection is closed. The expanded panel contains **11,520 primary episodes** on the same 80 scenarios, with nine actors, four harnesses and four feedback conditions. The original 3,600 observations remain intact. We added 7,920 observations and kept 653 selected repeats separate. All 21 new actor and harness combinations passed qualification.

Qwen3 8B had the highest strict pass rate, 587/2,880 (20.38%) against 552/2,880 (19.17%) in the silent control. The paired difference was +1.22 percentage points, with a descriptive family bootstrap interval from -0.28 to +3.09. The two Qwen actors accounted for the entire net gain. The expanded comparisons are exploratory. The original registered comparison remains unchanged.

[Findings and limitations](docs/variant-a-expanded-summary.md) · [Paired results](docs/variant-a-expanded-results.md) · [Costs, timing and tool use](docs/variant-a-expanded-operations.md)

[Extension design, costs and runbook](docs/variant-a-extension.md) · [Original results and grading diagnostics](docs/variant-a-diagnostics.md) · [Claude Code adapter](docs/claude-agent-sdk.md) · [Local 4B checks](docs/variant-a-4b.md) · [Provider pins](docs/variant-a-extension-routes.md)

## Experimental results

| Question | Measurement |
|---|---|
| Does feedback change final outcomes? | [Paired proxy rollouts](docs/paired-policies.md) · [Harrier and ensemble on Kaggle](docs/harrier-evaluation.md) · [Same-weight gate ablation](docs/gate-ablation.md) · [Single-intervention headroom](docs/internal-evaluation.md) |
| What does the model learn from the labels? | [Training and held-out scores](docs/training-results.md) · [Decision differences by source](testing/bench/results/paired-trained/paired-decisions.md) · [Blinded reference audit](docs/retail-audit-models.md) |
| Does tool ranking transfer? | [Catalogue expansion](docs/catalogue-transfer.md) · [API-Bank](docs/external-transfer.md) · [Frozen encoder comparison](docs/dense-baseline.md) · [Independent ToolACE study](docs/toolace-transfer.md) |
| How much does an intervention cost? | [GPU timings](docs/training-results.md) · [Cold and warm CPU measurements](docs/cpu-inference.md) |
| Do the deployed harnesses deliver real checkpoint feedback? | [Original three-framework Kaggle CPU test](docs/trained-harness-smoke.md) · [Paired participant pilot](docs/pilot.md) |

Across the four full advisors, joint strategy/tool accuracy on 492 held-out states ranged from 65.9% to 86.8%. Qwen3-Embedding 4B had the highest label agreement and a 710 ms median GPU forward. Harrier 0.6B achieved 84.3% agreement at 102 ms and the highest simulator success among the four full single models, 185/192 against 173/192 for silence. The replay contains eight independent requests. A fixed-weight check on the 270M advisor reduced repeated hints from 961 to 715 while retaining all 184 successful outcomes. [Trained checkpoint comparison](docs/training-results.md) · [Gate intervention](docs/gate-ablation.md)

External tool rankings depended on the dataset. On 24 observed API-Bank calls the frozen 270M encoder reached MRR 0.523 against 0.036 for the learned ranker. On 35 ToolACE follow-up calls the same comparison gave 0.484 and 0.589. The learned model's ability to accept arbitrary tool schemas is distinct from its accuracy on those schemas. The Workbench collection covers API actors. Volunteer preferences require a separate study. [API-Bank comparison](docs/dense-baseline.md) · [ToolACE comparison](docs/toolace-transfer.md)

The controlled 270M ablations do not establish higher task success from every architectural connection. Removing the strategy embedding from the tool and effect heads increased joint accuracy from 66.3% to 84.6% on the internal split. It solved 188/192 proxy continuations versus 184/192 with the matched full model. The request-cluster interval for the paired success difference includes zero. [Ablation results and training provenance](docs/ablation-results.md)

## Layout

| Path | Contents |
|---|---|
| src/tcin_model | Encoder adapters, dynamic tool attention, diagnostic and intervention heads, calibration, training and inference |
| src/tcin_harness | Native, LangGraph, Codex CLI, OpenAI Agents SDK and Claude Agent SDK integrations |
| configs | Pinned backbone revisions and versioned actor choices with provider pricing |
| data | Source cards, preparation scripts, annotation prompts, local originals and labels |
| testing/bench | Branch collector and outcome-graded paired benchmark |
| testing/server | FastAPI participant study, SQLite persistence and a browser interface |
| notebooks | Kaggle training source and retrieved notebooks with executed outputs |
| scripts | Kaggle packaging, dataset restoration and versioned result collection |
| outputs | Local downloaded model weights, plots, metrics and run manifests; excluded from Git |

## Historical pretest plan, December 2026

The proposed primary comparison uses Harrier 0.6B. The size panel includes 270M, 0.6B, 4B and 8B on the same actor and tasks. On API-Bank, original Qwen 8B cosine ranking put 19/24 observed calls in its top three, against 0/24 for its trained TCIN head. On ToolACE the trained head achieved the higher MRR. [Representation audit](docs/qwen-representation-v1.md) Workbench v2 adds 80 two-turn cases in ten families. A common control is reused within each actor, framework, case and seed. The estimated cost of the selected study is $20.05 for 16,800 actor calls under the central traffic assumptions. The later collection and amendment are linked above. [Model capacity audit](docs/qwen-capacity-v1.md) · [Benchmark coverage and grader audit](docs/workbench-v2.md) · [Claude Code integration](docs/claude-agent-sdk.md) · [Trained 0.6B runtime check](docs/workbench-acceptance.md) · [Current actor prices, power and study budget](docs/openrouter-budget-v2.md) · [Kaggle host and resumable blocks](docs/workbench-kaggle-host.md)

The CUDA preflight passed all 18 offline turns on Tesla T4 with five verified checkpoints. The trained 8B head ranked the same three tools first on all 24 original API-Bank calls. A separately selectable policy uses the original embeddings for catalogues above 14 tools. On 48 new API-Bank calls it improved top-three retrieval from 18 to 42 and correctly named the next tool in 12 delivered suggestions versus four. On a separate ToolACE sample it reproduced the original ranking and feedback on all 72 states. Warm advisor latency increased by 0.98 seconds on the 21-tool catalogue. [CUDA receipts](docs/workbench-kaggle-host.md) · [Error analysis](docs/ranker-diagnosis-v1.md) · [Ranking policy](docs/support-ranker.md) · [Independent results](docs/support-confirmation.md)

## Install

From a checkout with Python 3.11 or 3.12, create a virtual environment and install the project. The code runs from the repository root so that configs and study assets are available.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cloud,test,claude]'
cp -n .env.example .env
python scripts/restore_data.py
python -m pytest
```

Dataset restoration uses the Kaggle CLI and verifies every file against the versioned release manifest. Model inference additionally requires `pip install -e '.[model]'`. A 4B or 8B quantized checkpoint is intended for a CUDA environment. The learned artifact consists of the adapter and TCIN heads together with a pinned base model. For offline deployment, `python scripts/fetch_backbones.py` downloads the released base snapshots under outputs/backbones and verifies their LFS digests. The loader discovers the appropriate local revision automatically. Run records contain the effective precision and GPU. [Backbone selection and architecture](docs/encoders.md) · [Dataset](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization)

## Offline evaluation and participant site

```sh
python testing/bench/run_pairs.py --harness native --output runs/native-example
.venv/bin/uvicorn testing.server.app:app --host 127.0.0.1 --port 8000 --env-file .env
```

The fixture actor exercises the four framework integrations offline. Claude Code runs against a local Messages responder. Open the participant site at http://127.0.0.1:8000. Each conversation compares separate histories with shared participant inputs and a hidden assignment. The site asks for a preference from turn five through turn ten, stores criterion-level feedback, and restores progress for returning participants. Synthetic fixtures and demo feedback are identified in the interface. Use the study with live actors only after choosing the models, budget and checkpoints.

Use `python -m testing.bench.plan_v2 --profile recommended --dry-run` to inspect the proposed Workbench v2 study. Profiles `full-four` and `all-nine` enumerate all compatible combinations. The actor catalogue in configs/actors.json contains the exact OpenRouter identifiers. For a separately approved live run, configure OPENROUTER_API_KEY, enable TCIN_ENABLE_LIVE and pass a trained checkpoint. Preserve paired inputs, budgets and independent branch states. Cost estimates depend on provider accounting and the recorded price snapshot. [Actor catalogue](configs/actors.json) · [Harnesses and measurements](docs/harness.md) · [Participant study](docs/pilot.md)

![Paired participant workspace showing two blinded conversations after five turns](docs/pilot-preview.png)

## Kaggle GPU training

The [Workbench v2 release](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization/versions/6) contains two training sources, a document task suite, two external transfer panels from API-Bank and ToolACE, and the frozen Workbench v2 study. The [ranker confirmation release](https://www.kaggle.com/datasets/denismuradyan/tcin-harness-optimization/versions/8) adds 140 separate evaluation states and five source notices. The packaging script embeds the selected Python training source and notebook in each submission. It reads only the named package files and encoder registry.

```sh
python scripts/prepare_kaggle.py harrier-270m
kaggle kernels push -p .kaggle-staging/tcin-harrier-270m --accelerator NvidiaTeslaT4
kaggle kernels status denismuradyan/tcin-harrier-270m
python scripts/collect_run.py harrier-270m 1
```

The same procedure accepts harrier-0.6b, qwen3-4b and qwen3-8b. Training uses fixed family-level splits, validation selection and post-selection test evaluation. The kernel streams training events and writes an executed notebook, calibration, losses, plots, measured timings, memory and checkpoint files to Kaggle output. The local collector verifies their presence and writes hashes before registering a completed run. [Implementation and measured results](reasoning-stages-of-implementation.md)

## Restore the trained checkpoints

With the Kaggle credentials configured, these commands download the selected adapters, heads, evaluation results and executed notebooks from version 1. Their base weights can be fetched once for offline use. The machine-readable [checkpoint index](testing/bench/results/trained-summary.json) records each relative directory, file hash and base revision.

```sh
for tier in harrier-270m harrier-0.6b qwen3-4b qwen3-8b
do
    python scripts/collect_run.py "$tier" 1
done
python scripts/collect_run.py harrier-270m 1 --variant without_strategy
python scripts/fetch_backbones.py
```

## Original Variant A registration

The original collection is complete. All 3,600 primary episodes and 653 separate one-time repeats are archived. The [collection record](docs/variant-a-collection.md) documents technical coverage, spending and the private file index. The paired experiment covers five OpenRouter actors, three harnesses, two trained TCIN models and their shared silent control. The frozen manifest identifies all 80 two-turn cases and the primary comparison. [Experiment protocol](docs/variant-a-protocol.md)

TCIN runs locally on Apple Metal. Earlier CUDA results retain their original checkpoint and device records. The first block used Baidu for DeepSeek. CoreWeave passed all three harness checks before the switch at the start of block two. The analysis separates results by inference device and provider. [Local inference comparison](local_inference/measurement.md) · [Earlier GPU execution and recovery](docs/variant-a-gpu-waves.md)

All fifteen actor and harness combinations completed the two-turn qualification through their registered OpenRouter routes. The two trained advisors completed independent checks on a private Kaggle T4. The paired evaluation uses separate tasks and records both user turns, tool use, delivered feedback, billing and timing. [Compatibility results](testing/bench/results/variant-a-v1/qualification.json) · [GPU results](testing/bench/results/variant-a-v1/cuda.json) · [Outcome and cost definitions](docs/variant-a-report-measures.md)

## License

MIT covers the original project code and simulation. The copied retail subset carries Sierra's MIT notice. API-Bank and ToolACE evaluation material retains the authors' Apache License 2.0. Vendored web assets and external model weights retain their own notices and licenses. [Project license](LICENSE) · [Retail notice](data/tau-retail/SOURCE-LICENSE) · [API-Bank notice](data/api-bank/SOURCE-LICENSE) · [ToolACE notice](data/toolace-transfer/SOURCE-LICENSE)
