# Document packets

This MIT-licensed test-only dataset contains 18 synthetic requests with a CSV ledger and a policy memo. It tests whether a tool-using actor can reconcile current rules and source evidence. The memo contains an obsolete rate, an active category filter, an active rate and a credit allowance. The ledger includes eligible and ineligible rows with positive numeric quantities.

The families cover service credits, project hours and shipment units. Three independently generated inventories, indexed by seeds 10000 through 10002, are paired with gross-charge and remaining-allowance requests. Each mode generates its own memo and ledger. The final set contains six tasks per family. The documents are new synthetic text. There are no participants, external providers or generative annotators.

`original/cases.jsonl` contains the actor's public request and initial simulator state, with the two original documents under stable source IDs. `annotated/outcomes.jsonl` is the separate private evaluation key, joined on the case ID. It is never passed to the actor or advisor. The answer must contain precisely one numeric RESULT field and cite D1 and D2. Both document bodies must remain intact.

The packets are held out from all TCIN training. Regenerate them or replay the frozen artifact from the repository root.

```sh
python testing/bench/export_packets.py --seeds 3
python testing/bench/run_pairs.py --suite documents --packet-root data/document-packets --seeds 3 --harness native --output outputs/frozen-document-run
```

The simulator, generator, benchmark adapter and grader are versioned with TCIN. No model inference, network access or generative prompt is needed to recreate the data.
