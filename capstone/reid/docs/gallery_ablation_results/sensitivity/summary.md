# Lost-object gallery ablation: results

Controlled check (internal tracks identical in both arms): **True**

## Standard MOTS metrics (KITTI MOTS val, car)

| Arm | HOTA | AssA | IDF1 | IDSW | sMOTSA |
|---|---|---|---|---|---|
| no_gallery | 80.02 | 82.84 | 89.03 | 24 | 77.44 |
| gallery_t070 | 79.55 | 81.85 | 88.79 | 19 | 77.51 |
| gallery_t080 | 80.36 | 83.53 | 90.21 | 20 | 77.49 |
| gallery_t090 | 80.63 | 84.07 | 90.29 | 21 | 77.48 |

## Natural returns: correct ID recovery rate

| Arm | Stratum | Events | Correct | New ID | Wrong ID | Recovery rate [95% CI] |
|---|---|---|---|---|---|---|
| no_gallery | all | 41 | 27 | 10 | 4 | 65.9% [50.5%, 78.4%] |
| no_gallery | short | 36 | 26 | 6 | 4 | 72.2% [56.0%, 84.2%] |
| no_gallery | long | 5 | 1 | 4 | 0 | 20.0% [3.6%, 62.4%] |
| gallery_t070 | all | 41 | 32 | 3 | 6 | 78.0% [63.3%, 88.0%] |
| gallery_t070 | short | 36 | 28 | 2 | 6 | 77.8% [61.9%, 88.3%] |
| gallery_t070 | long | 5 | 4 | 1 | 0 | 80.0% [37.6%, 96.4%] |
| gallery_t080 | all | 41 | 31 | 6 | 4 | 75.6% [60.7%, 86.2%] |
| gallery_t080 | short | 36 | 27 | 5 | 4 | 75.0% [58.9%, 86.2%] |
| gallery_t080 | long | 5 | 4 | 1 | 0 | 80.0% [37.6%, 96.4%] |
| gallery_t090 | all | 41 | 30 | 7 | 4 | 73.2% [58.1%, 84.3%] |
| gallery_t090 | short | 36 | 27 | 5 | 4 | 75.0% [58.9%, 86.2%] |
| gallery_t090 | long | 5 | 3 | 2 | 0 | 60.0% [23.1%, 88.2%] |

## Natural reassociation claims: incorrect reassociation rate

| Arm | Stratum | Claims | Correct | Incorrect | Unscored | Incorrect rate [95% CI] |
|---|---|---|---|---|---|---|
| no_gallery | all | 32 | 24 | 3 | 5 | 11.1% [3.9%, 28.1%] |
| no_gallery | short | 32 | 24 | 3 | 5 | 11.1% [3.9%, 28.1%] |
| no_gallery | long | 0 | 0 | 0 | 0 | n/a [n/a, n/a] |
| gallery_t070 | all | 55 | 31 | 16 | 8 | 34.0% [22.2%, 48.3%] |
| gallery_t070 | short | 39 | 26 | 6 | 7 | 18.8% [8.9%, 35.3%] |
| gallery_t070 | long | 16 | 5 | 10 | 1 | 66.7% [41.7%, 84.8%] |
| gallery_t080 | all | 42 | 29 | 6 | 7 | 17.1% [8.1%, 32.7%] |
| gallery_t080 | short | 36 | 25 | 4 | 7 | 13.8% [5.5%, 30.6%] |
| gallery_t080 | long | 6 | 4 | 2 | 0 | 33.3% [9.7%, 70.0%] |
| gallery_t090 | all | 38 | 28 | 3 | 7 | 9.7% [3.3%, 24.9%] |
| gallery_t090 | short | 35 | 25 | 3 | 7 | 10.7% [3.7%, 27.2%] |
| gallery_t090 | long | 3 | 3 | 0 | 0 | 0.0% [0.0%, 56.2%] |

## Controlled blackout (25 frames, beyond the 15-frame local buffer)

| Arm | Targets | Scored | Correct | New ID | Wrong ID | Recovery rate [95% CI] | Unenrolled | Not reacquired | Prior ID stolen |
|---|---|---|---|---|---|---|---|---|---|
| no_gallery | 72 | 60 | 0 | 55 | 5 | 0.0% [0.0%, 6.0%] | 11 | 1 | 5 |
| gallery_t070 | 72 | 60 | 23 | 31 | 6 | 38.3% [27.1%, 51.0%] | 11 | 1 | 7 |
| gallery_t080 | 72 | 60 | 14 | 41 | 5 | 23.3% [14.4%, 35.4%] | 11 | 1 | 6 |
| gallery_t090 | 72 | 60 | 8 | 47 | 5 | 13.3% [6.9%, 24.2%] | 11 | 1 | 6 |

Paired vs no_gallery: gallery_t070 recovered 23 targets that no_gallery missed, and missed 0 that no_gallery recovered (72 targets); exact McNemar p = 2.38e-07.

Paired vs no_gallery: gallery_t080 recovered 14 targets that no_gallery missed, and missed 0 that no_gallery recovered (72 targets); exact McNemar p = 0.000122.

Paired vs no_gallery: gallery_t090 recovered 8 targets that no_gallery missed, and missed 0 that no_gallery recovered (72 targets); exact McNemar p = 0.00781.

## Gallery reconnection decisions (natural videos)

| Arm | Total | Correct | Incorrect | Unscored |
|---|---|---|---|---|
| no_gallery | 0 | 0 | 0 | 0 |
| gallery_t070 | 23 | 6 | 14 | 3 |
| gallery_t080 | 10 | 4 | 4 | 2 |
| gallery_t090 | 6 | 4 | 0 | 2 |
