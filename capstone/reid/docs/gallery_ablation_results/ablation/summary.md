# Lost-object gallery ablation: results

Controlled check (internal tracks identical in both arms): **True**

## Standard MOTS metrics (KITTI MOTS val, car)

| Arm | HOTA | AssA | IDF1 | IDSW | sMOTSA |
|---|---|---|---|---|---|
| no_gallery | 80.02 | 82.84 | 89.03 | 24 | 77.44 |
| gallery | 79.55 | 81.85 | 88.79 | 19 | 77.51 |

## Natural returns: correct ID recovery rate

| Arm | Stratum | Events | Correct | New ID | Wrong ID | Recovery rate [95% CI] |
|---|---|---|---|---|---|---|
| no_gallery | all | 41 | 27 | 10 | 4 | 65.9% [50.5%, 78.4%] |
| no_gallery | short | 36 | 26 | 6 | 4 | 72.2% [56.0%, 84.2%] |
| no_gallery | long | 5 | 1 | 4 | 0 | 20.0% [3.6%, 62.4%] |
| gallery | all | 41 | 32 | 3 | 6 | 78.0% [63.3%, 88.0%] |
| gallery | short | 36 | 28 | 2 | 6 | 77.8% [61.9%, 88.3%] |
| gallery | long | 5 | 4 | 1 | 0 | 80.0% [37.6%, 96.4%] |

## Natural reassociation claims: incorrect reassociation rate

| Arm | Stratum | Claims | Correct | Incorrect | Unscored | Incorrect rate [95% CI] |
|---|---|---|---|---|---|---|
| no_gallery | all | 32 | 24 | 3 | 5 | 11.1% [3.9%, 28.1%] |
| no_gallery | short | 32 | 24 | 3 | 5 | 11.1% [3.9%, 28.1%] |
| no_gallery | long | 0 | 0 | 0 | 0 | n/a [n/a, n/a] |
| gallery | all | 55 | 31 | 16 | 8 | 34.0% [22.2%, 48.3%] |
| gallery | short | 39 | 26 | 6 | 7 | 18.8% [8.9%, 35.3%] |
| gallery | long | 16 | 5 | 10 | 1 | 66.7% [41.7%, 84.8%] |

## Controlled blackout (25 frames, beyond the 15-frame local buffer)

| Arm | Targets | Scored | Correct | New ID | Wrong ID | Recovery rate [95% CI] | Unenrolled | Not reacquired | Prior ID stolen |
|---|---|---|---|---|---|---|---|---|---|
| no_gallery | 72 | 60 | 0 | 55 | 5 | 0.0% [0.0%, 6.0%] | 11 | 1 | 5 |
| gallery | 72 | 60 | 23 | 31 | 6 | 38.3% [27.1%, 51.0%] | 11 | 1 | 7 |

Paired vs no_gallery: gallery recovered 23 targets that no_gallery missed, and missed 0 that no_gallery recovered (72 targets); exact McNemar p = 2.38e-07.

## Gallery reconnection decisions (natural videos)

| Arm | Total | Correct | Incorrect | Unscored |
|---|---|---|---|---|
| no_gallery | 0 | 0 | 0 | 0 |
| gallery | 23 | 6 | 14 | 3 |
