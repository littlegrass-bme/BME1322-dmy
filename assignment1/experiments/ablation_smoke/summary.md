# B0–B3 module ablation

Ablation chain: B0 → B1 (+TT) → B2 (+Threat Extension) → B3 (+Progressive Neighborhood).

| N | K | Config | W/D/L | Win rate | Mean s/move | Max s/move | Mean depth | Mean nodes | Mean plies | Timeouts | Failures |
|---:|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3 | B0 | 2/0/0 | 100.0% | 0.0048 | 0.0257 | 1.00 | 41.3 | 5.5 | 1 | 0 |
| 5 | 3 | B1 | 2/0/0 | 100.0% | 0.0049 | 0.0211 | 1.33 | 54.8 | 5.5 | 0 | 0 |
| 5 | 3 | B2 | 2/0/0 | 100.0% | 0.0046 | 0.0256 | 1.00 | 92.8 | 5.5 | 1 | 0 |
| 5 | 3 | B3 | 2/0/0 | 100.0% | 0.0023 | 0.0094 | 0.67 | 25.7 | 5.5 | 0 | 0 |

## Targeted module checks

Fixed-depth TT position (depth 3): cold B0/B1 nodes=329/329, scores=12500.000/12500.000; repeated B1 nodes=1, hits=1.
Threat Extension horizon fixture: 1 extension(s); extended score=-0.000, static score=-176250.000.
PN candidate fixture: old candidates=12, progressive=18 (tiers 0/1/2=[8, 8, 2]); B2/B3 moves and search counts are in JSON.

Seed base: 20260929; games/config/pair: 2, evenly split by color; time limit: 0.03s.

Detailed JSON: `results.json`.
