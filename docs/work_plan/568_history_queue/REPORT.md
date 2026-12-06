# 568. Paired history comparison

Decision: stop_no_promotion

| Seed | Arm | Epochs | Best epoch | Monitor MAE | BUY bp | SELL bp |
|---:|---|---:|---:|---:|---:|---:|
| 7 | original | 179 | 1 | 1.3762871 | 29.27252 | 29.27043 |
| 7 | extended | 179 | 1 | 1.3763303 | 29.27436 | 29.27042 |
| 7 | updates | 179 | 1 | 1.3763822 | 29.27488 | 29.27211 |
| 31 | original | 180 | 100 | 1.3764451 | 29.27405 | 29.27562 |
| 31 | extended | 179 | 2 | 1.3769922 | 29.28745 | 29.28549 |
| 31 | updates | 179 | 80 | 1.3768865 | 29.28300 | 29.28544 |

Extended minus reference (normalized MAE, paired weekly 95% interval):

- original: +0.0002951 [-0.0038824, +0.0045048]
- updates: +0.0000269 [-0.0051311, +0.0052603]
