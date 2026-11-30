# Harrier 270M component ablations

We retrained the full model and four component variants on the same training implementation. Each row describes a single trained checkpoint. All comparisons use the checkpoint selected by the lowest validation loss for its own objective.

| Checkpoint | Selected epoch | Test joint accuracy | Tool MRR | Repeat success / 192 | Repeat change vs silence, pp [95% interval] | Repeat hints |
|---|---:|---:|---:|---:|---:|---:|
| Matched full | 2 | 0.663 | 0.828 | 184 | +5.73 [+2.08, +9.90] | 712 |
| without_diagnosis | 2 | 0.654 | 0.826 | 186 | +6.77 [+2.60, +11.46] | 815 |
| without_strategy | 3 | 0.846 | 0.918 | 188 | +7.81 [+2.08, +15.10] | 779 |
| parallel | 2 | 0.669 | 0.834 | 187 | +7.29 [+2.08, +13.54] | 957 |
| without_cf | 2 | 0.663 | 0.832 | 187 | +7.29 [+2.08, +13.54] | 978 |
| Original full | 2 | 0.659 | 0.826 | 184 | +5.73 [+2.08, +9.90] | 714 |

The shared silent actor solved 173/192 continuations. Joint accuracy requires the selected strategy and top tool to agree with supervision. MRR ranks the first acceptable tool under the labelled strategy and includes the NO_TOOL sentinel. These two supervised metrics use 492 held-out labelled states from the combined corpus. The closed-loop tests use 48 held-out Service World snapshots from eight requests in two families, with four common seeds per snapshot.

## Direct matched contrasts

| Comparator | Timing | Matched full / comparator, successes | Difference, pp [95% interval] | Full wins / ties / losses | Full / comparator, hints |
|---|---|---:|---:|---:|---:|
| without_diagnosis | once | 176 / 176 | +0.00 [+0.00, +0.00] | 0 / 192 / 0 | 148 / 164 |
| without_diagnosis | repeat | 184 / 186 | -1.04 [-2.60, +0.00] | 0 / 190 / 2 | 712 / 815 |
| without_strategy | once | 176 / 175 | +0.52 [+0.00, +1.56] | 2 / 189 / 1 | 148 / 148 |
| without_strategy | repeat | 184 / 188 | -2.08 [-6.77, +1.04] | 2 / 184 / 6 | 712 / 779 |
| parallel | once | 176 / 176 | +0.00 [+0.00, +0.00] | 0 / 192 / 0 | 148 / 192 |
| parallel | repeat | 184 / 187 | -1.56 [-4.69, +0.00] | 0 / 189 / 3 | 712 / 957 |
| without_cf | once | 176 / 176 | +0.00 [+0.00, +0.00] | 0 / 192 / 0 | 148 / 192 |
| without_cf | repeat | 184 / 187 | -1.56 [-4.69, +0.00] | 0 / 189 / 3 | 712 / 978 |
| Original full | once | 176 / 176 | +0.00 [+0.00, +0.00] | 0 / 192 / 0 | 148 / 148 |
| Original full | repeat | 184 / 184 | +0.00 [+0.00, +0.00] | 0 / 192 / 0 | 712 / 714 |

The reference-minus-comparator interval resamples eight independent requests, keeping their snapshots and seeds together, across 2,000 bootstrap replicates. Once mode permits a hint only at the restored first decision. Repeat mode permits a hint at every decision. All pairs have the same silent trajectory down to the individual action, result and side effect.

## Interpretation

For repeated advice, none of the four comparisons establishes higher success for the matched full model with a paired interval entirely above zero.

Removing the strategy embeddings from ranking and effect prediction changed joint accuracy by +18.29 percentage points and conditional tool MRR by +0.089 versus matched full. The two policies respectively solved 188 and 184 of the 192 repeated-advice continuations. The direct paired interval is reported above.

There is one training seed per variant. The intervals describe requests under this simulator and exclude training-seed uncertainty. They are descriptive intervals for multiple comparisons. Differences in MRR or intermediate labels alone cannot establish a gain in the success of a real LLM actor.

## What each comparison changes

- **Matched full**. All diagnostic, strategy, ranking and effect paths. Trained with the same package as the four simplifications.
- **without_diagnosis**. Pass a zero vector in place of the predicted diagnostics to the strategy, rank and effect heads. The critic, its loss and its template output remain active.
- **without_strategy**. Zero the strategy embeddings used in both tool and effect scoring. All strategies then have identical tool rankings and effect rows for a given state. The strategy classifier and its supervised loss remain active.
- **parallel**. Zero both the diagnostic input to the downstream heads and the strategy embeddings for ranking and effect estimation. The supervised heads and shared state representation still train together.
- **without_cf**. Drop both the pairwise intervention preference loss and the measured-effect regression loss. Mark the effect head as unsupervised and always send the selected strategy and tool. Training and sending behavior both change.
- **Original full**. Historical full model, trained using an earlier source package. Its comparison measures run and implementation sensitivity.

The separate fixed-weight gate study checks the effect of sending a selected hint under the original full checkpoint. [Gate ablation](gate-ablation.md)

## Training provenance

The five contemporaneous submissions have identical embedded ZIP bytes and identical executable wrappers after removing the payload, checksum and variant assignment. The archived notebook source was checked against the downloaded executed cells. Bundle SHA-256 is `0f3249f98982166d4aca28033838b6817f8a6c1c501e8253b034522cd0915dfd`.

All six submitted source notebooks were retrieved independently from their numbered Kaggle versions. The JSON records each downloaded notebook hash and all hashes inside its embedded archive.

The historical full submission has different file hashes for `notebooks/train_tcin.ipynb`, `src/tcin_model/encoder.py`, `src/tcin_model/network.py`, `src/tcin_model/train.py`, `src/tcin_model/predict.py`. The contemporaneous full checkpoint provides the controlled comparison on a common training implementation.

Seed 42, 3 epochs, nominal microbatch 1, effective batch 8, context/schema limits 384/128 tokens, learning rates 0.001 for the heads and 5e-05 for the adapter. Every run used the same encoder revision, training and evaluation data hashes, runtime versions and Tesla T4 GPU model. The report includes the selected epochs and hashes of the weights, code, paired predictions and other source artifacts.

[Matched full](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-matched-reference/versions/1) · [without_diagnosis](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-diagnosis/versions/1) · [without_strategy](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-strategy/versions/1) · [parallel](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-parallel/versions/1) · [without_cf](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m-without-cf/versions/1) · [Original full](https://www.kaggle.com/code/denismuradyan/tcin-harrier-270m/versions/1)

[Machine-readable report](../testing/bench/results/ablation-results.json)
