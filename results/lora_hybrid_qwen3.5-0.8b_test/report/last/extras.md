# Extra experiments (test, seeds [42, 43, 44], checkpoint=last)

## Adapters trained with demonstrations (Q2 control)

Change = accuracy with Nc demonstrations minus the same adapter with none.

| Nw | Nc | Seeds | Trained without demos (%) | Change | Trained with demos (%) | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 154 | 0 | 3 | 72.4 ± 1.6 | +0.0 ± 0.0 | 72.6 ± 2.0 | +0.0 ± 0.0 |
| 154 | 8 | 3 | 68.4 ± 0.3 | -4.0 ± 1.9 | 73.0 ± 0.7 | +0.4 ± 2.0 |
| 154 | 16 | 3 | 67.8 ± 1.6 | -4.5 ± 1.2 | 73.9 ± 0.6 | +1.3 ± 1.7 |
| 154 | 32 | 3 | 67.8 ± 2.0 | -4.6 ± 0.5 | 74.4 ± 0.8 | +1.8 ± 1.4 |
| 154 | 64 | 3 | 67.7 ± 1.5 | -4.7 ± 0.5 | 74.5 ± 1.1 | +1.9 ± 1.2 |
| 154 | 77 | 3 | 69.8 ± 1.1 | -2.6 ± 1.0 | 74.8 ± 1.7 | +2.2 ± 1.0 |
| 308 | 0 | 3 | 77.6 ± 1.7 | +0.0 ± 0.0 | 77.6 ± 0.8 | +0.0 ± 0.0 |
| 308 | 8 | 3 | 75.7 ± 1.4 | -1.9 ± 1.8 | 78.7 ± 1.2 | +1.0 ± 0.5 |
| 308 | 16 | 3 | 74.3 ± 1.6 | -3.4 ± 0.6 | 79.4 ± 1.0 | +1.8 ± 0.6 |
| 308 | 32 | 3 | 74.9 ± 1.8 | -2.7 ± 0.2 | 80.0 ± 1.4 | +2.4 ± 1.2 |
| 308 | 64 | 3 | 74.9 ± 1.6 | -2.7 ± 1.5 | 80.4 ± 1.7 | +2.8 ± 1.0 |
| 308 | 77 | 3 | 75.1 ± 0.9 | -2.5 ± 2.2 | 80.9 ± 1.2 | +3.2 ± 0.6 |

## Coverage control

The 16 intents are those of the N=16 adapter; the others are the remaining 61.

| Adapter | Examples | Intents | Seeds | Accuracy (%) | On the 16 intents (%) | On the others (%) | Predictions on the 16 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| main, N=16 | 16 | 16 | 3 | 52.8 | 77.1 | 46.5 | 45.0 |
| coverage control | 64 | 16 | 3 | 55.0 | 87.6 | 46.5 | 46.0 |
| main, N=64 | 64 | 64 | 3 | 64.4 | 72.2 | 62.3 | 23.1 |

## Early stopping (validation after every step)

| N | Seeds | Best step per seed | Last step (%) | Best step (%) | Change | ICL, same examples (%) |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 3 | 1/10, 1/10, 9/10 | 47.7 ± 8.8 | 52.8 ± 4.0 | +5.1 ± 4.9 | 54.7 ± 0.7 |
| 16 | 3 | 1/10, 10/10, 5/10 | 52.8 ± 9.7 | 56.0 ± 4.4 | +3.2 ± 5.5 | 54.6 ± 0.6 |
| 32 | 3 | 15/20, 19/20, 12/20 | 60.1 ± 3.3 | 60.1 ± 3.4 | -0.1 ± 0.1 | 56.1 ± 1.1 |

