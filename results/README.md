# Results

UAV model identification (14 classes), test split. Frequency shift = circular shift of the frequency axis by the given fraction of the band (simulated centre-frequency change).

| Model | Params | Size (KB) | acc @ 0% | acc @ 5% | acc @ 10% | acc @ 25% | acc @ 50% | macro-F1 @ 0% | latency (ms, bs=1) |
|---|---|---|---|---|---|---|---|---|---|
| Baseline (raw, no shift aug) | 296K | 1172.6 | 97.8 | 89.1 | 91.5 | 95.6 | 95.7 | 97.8 | 0.669 |
| Raw + shift aug | 296K | 1172.6 | 97.2 | 97.4 | 97.4 | 97.3 | 97.3 | 97.2 | 0.658 |
| LiteRF (row-norm + shift aug) | 296K | 1172.6 | 96.9 | 97.0 | 96.9 | 97.0 | 96.8 | 96.9 | 0.628 |

## Accuracy by location (no shift)

| Model | indoor01 | indoor02 | indoor03 | outdoor01 | outdoor02 | outdoor03 |
|---|---|---|---|---|---|---|
| Baseline (raw, no shift aug) | 98.5 | 99.6 | 98.7 | 96.5 | 96.5 | 97.3 |
| Raw + shift aug | 98.5 | 99.4 | 98.8 | 95.1 | 94.1 | 97.2 |
| LiteRF (row-norm + shift aug) | 97.7 | 99.1 | 98.3 | 94.5 | 95.8 | 96.0 |
