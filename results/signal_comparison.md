| signal | crossed before grokking | median lead (steps) | median lead / grokking step | false alarms |
|---|---|---|---|---|
| Top-5 Fourier energy >= 0.3 | 13/13 | 3400 | 0.44 | 0/6 |
| Validation accuracy >= 10% | 13/13 | 2700 | 0.32 | 0/6 |
| Validation accuracy >= 20% | 13/13 | 1600 | 0.19 | 0/6 |
| Validation accuracy >= 30% | 13/13 | 1300 | 0.14 | 0/6 |
| Gini of frequency energies >= 0.35 | 13/13 | 2900 | 0.39 | 0/6 |

Paired comparison. A positive difference means the Fourier measure crossed 0.3 before validation accuracy reached 10%.

| weight decay | init scale | train fraction | seed | Fourier >= 0.3 | val acc >= 10% | difference |
|---|---|---|---|---|---|---|
| 1 | 0.3 | 0.3 | 0 | 3900 | 8300 | 4400 |
| 1 | 0.3 | 0.3 | 1 | 6800 | 12400 | 5600 |
| 1 | 11.3 | 0.3 | 0 | 11500 | 100 | -11400 |
| 1 | 11.3 | 0.3 | 1 | 14500 | 100 | -14400 |
| 1 | 1 | 0.3 | 0 | 6600 | 9000 | 2400 |
| 1 | 1 | 0.3 | 1 | 5200 | 6800 | 1600 |
| 1 | 1 | 0.3 | 2 | 3700 | 3900 | 200 |
| 1 | 3 | 0.3 | 0 | 8700 | 8100 | -600 |
| 1 | 3 | 0.3 | 1 | 6200 | 2000 | -4200 |
| 3 | 1 | 0.3 | 0 | 4500 | 6200 | 1700 |
| 3 | 1 | 0.3 | 1 | 1300 | 2100 | 800 |
| 1 | 1 | 0.5 | 0 | 200 | 200 | 0 |
| 1 | 1 | 0.5 | 1 | 600 | 300 | -300 |

Fourier measure earlier in 7 runs, later in 5, tied in 1; median difference 200 steps.
