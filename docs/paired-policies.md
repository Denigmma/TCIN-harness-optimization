# Paired proxy policy comparisons

The reference is the full 270M TCIN. Each difference is its success rate minus that of the named policy on the same states, actor and random draws. The intervals resample whole requests. Each mode has eight independent requests and 192 paired continuations. Estimates describe this simulator and one training seed per variant.

| Policy compared with 270M | Advice | 270M success | Other success | Difference, pp [95% interval] | 270M wins / ties / losses |
|---|---|---:|---:|---:|---:|
| ensemble | once | 91.7% | 91.7% | +0.00 [+0.00, +0.00] | 0 / 192 / 0 |
| fixed | once | 91.7% | 26.0% | +65.62 [+51.56, +77.60] | 126 / 66 / 0 |
| harrier-0.6b | once | 91.7% | 91.7% | +0.00 [+0.00, +0.00] | 0 / 192 / 0 |
| lexical | once | 91.7% | 90.1% | +1.56 [+0.52, +3.12] | 4 / 187 / 1 |
| silence | once | 91.7% | 90.1% | +1.56 [+0.00, +3.65] | 4 / 187 / 1 |
| ensemble | repeat | 95.8% | 96.9% | -1.04 [-4.69, +1.56] | 1 / 188 / 3 |
| fixed | repeat | 95.8% | 12.0% | +83.85 [+67.71, +96.88] | 161 / 31 / 0 |
| harrier-0.6b | repeat | 95.8% | 96.4% | -0.52 [-4.69, +2.60] | 3 / 185 / 4 |
| lexical | repeat | 95.8% | 77.1% | +18.75 [+11.98, +26.04] | 40 / 148 / 4 |
| silence | repeat | 95.8% | 90.1% | +5.73 [+2.08, +9.90] | 15 / 173 / 4 |
