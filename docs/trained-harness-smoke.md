# Trained advisor integration across three harnesses

The production native loop, LangGraph StateGraph and OpenAI Agents SDK Runner each executed the same two tasks on Kaggle CPU. All six matched pairs used a scripted offline actor. The advisor loaded the trained Harrier 270M heads and LoRA adapter selected at epoch 2. Each arm received the same initial state, seed, system and user messages, attachments and tool budget.

| Harness | Task | Control / advised success | Advisor calls | Hints delivered |
|---|---|---:|---:|---:|
| native | library-77-book | 1 / 1 | 6 | 6 |
| langgraph | library-77-book | 1 / 1 | 6 | 6 |
| openai-agents | library-77-book | 1 / 1 | 6 | 6 |
| native | service_credits-10000-total | 1 / 1 | 4 | 4 |
| langgraph | service_credits-10000-total | 1 / 1 | 4 | 4 |
| openai-agents | service_credits-10000-total | 1 / 1 | 4 | 4 |

Each control had zero advisor calls. The collector verified four diagnostic scores at every advised tool observation, checked each delivered message against the actor-visible history, and graded both final states again. All actor requests were local. This exercise tests the transport and score plumbing. Volunteer preferences and real-actor effects require separate observations.

Frameworks were LangGraph 1.2.24, OpenAI Agents SDK 0.26.0 and OpenAI 3.60.0. The published JSON pins the checkpoint, backbone and trace digest. The complete per-tool predictions, histories, outcomes and state snapshots are in the versioned notebook output `output/trained-harness-traces.jsonl`. [Kaggle run](https://www.kaggle.com/code/denismuradyan/tcin-trained-harness-smoke/versions/1) · [Measured JSON](../testing/bench/results/trained-harness-smoke.json) · [Executed notebook](../notebooks/executed/tcin-trained-harness-smoke-v1.ipynb)

After restoring the saved outputs, repeat local verification with the following command.

```bash
.venv/bin/python scripts/collect_trained_harness_smoke.py --version 1 --local-only
```
