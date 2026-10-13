# Assignment 2 — V2 research report


## Post-evaluation verification and report provenance

The saved prediction artifacts, hashes, recomputed metrics, split indices, and source maps were validated by the frozen analysis loader. This post-evaluation renderer reads saved JSON/NPZ/extraction metadata; it does not fit models or call the official-test loader. The error illustration reads only official train IDX images at saved outer-validation indices.

- Frozen `analysis.py` SHA256: `11fb41953a0a37c3dcdd31d903086cf3c11b59140d0439a70dcda8c1b52e12ff`; the nine-module package source map in each run matches its locked value.
- Post-evaluation reporter SHA256 (separate report stage): `70bad6dd326c78ecfb4c7a119daddde2954f092ce1bb284a24c2e948c65fd75a`.
- Teacher `results.json` SHA256: `45c5c921a2b9b153176c8c76050ab1382b7be595a6b78b9b0e6820d6601aa51e`; config SHA256: `0dc6bb3f17e4d01834720fbf39120bd4a8c0464219b28dee873b5249656d35b2`.
- Teacher extraction SHA256: `914188b59bcb60c501ad015ef80754faaefed61442ea848b9fc70aabff4cb085`.
- Locked-final `results.json` SHA256: `745fdd9e4e3f4be5c57aa5bb69a2fb044637a6f90e05480017d41e4a82ced4d0`; config SHA256: `8f23be5c95d45808e98a0322763e4d4bd719b312ec1d6738374e4edcb0790639`.
- `final_lock.json` SHA256: `ab2e1ebcf03be8683e0ea85f59a2269f331eff6aba95fc7a800c21d4a5fa9ac5`; final extraction SHA256: `6f04370e30fd1e1c26618bdcea8ac8a4c8ecb0a89c021cd1848049d85d107aea`.
- The official-test set is reported as a locked acceptance evaluation. Frozen V1 had already used this set, so it is not historically unseen and was not used for feature or cut selection.
- The paired six-fold summaries are development results, not nested or untouched final estimates. Paired differences are descriptive; no significance or causal claim follows.
- The N0/N1 cache comparison shows their actual same-sample feature agreement; it is not a controlled explanation for their observed metric differences.
- Manual B0 is the fixed snapshot of 55 training examples and has no held-out score. B1–B4 scoring remains pending real collection; B4 stays locked-final. No synthetic fixture is counted as manual data.
- On locked-final BN accuracy, N1 − N0 = −0.03 percentage points (82.29% vs 82.32%). This is no observed gain for N1 and is descriptive, not evidence of a controlled effect.
- No claim is made that V2 is the best project recognizer: frozen V1 pixel baselines P-B and P-C have previously reported 84.33% and 84.64% accuracy, above the V2 full BN result. Those historical results were not rerun here.
- Q=0 is the defined unmeasurable state. A measurable Q value and any performance association do not establish that the classifier has learned curvature causally.

### Public aggregate figures

Run JSON, NPZ, split, cache, and extraction links in this report refer to ignored local reproduction artifacts. They were checked in this workspace and are not guaranteed to resolve on GitHub. The PNGs in `research_v2/figures/` are separate aggregate figures intended for the public whitelist.

#### Fixed SmallBN structure

![Fixed V2 base SmallBN DAG](research_v2/figures/v2_dag.png)

Computed from declarative `SmallBN().metadata` without fitting: 13 nodes, 14 edges, 840 CPT probability cells, 649 free parameters; G→Q is disabled. `models.py` SHA256 `5cfe1fd3ef116ad9b5ca29fca5550e083b5c728db1e7fd597e1ab1956f977ee7`, metadata SHA256 `7e88aba9ab11853bad1ed41af87adb6796276d35a004153f5ba90de6797ec55a`, figure SHA256 `b4d93f2e38e6d31a5cc239ad645c71175ce46706c32e86c0465876f5047828df`. Source: [`models.py`](research_v2/models.py).

#### Locked-final confusion matrix

![Locked official-final GQ-BN confusion matrix](research_v2/figures/locked_official_confusion.png)

True labels are rows and predicted labels are columns. This is the saved once-final N1+G+Q SmallBN prediction artifact (10,000 cases; accuracy 83.9300%), already validated by the frozen analysis loader; no official images were opened and evaluation was not rerun. Source NPZ SHA256 `8aeba0e0eab0dd865aab0c7fb7b57d300854d4ceca21773001780c786110e687`, figure SHA256 `4d0d0a0649a3bc377c3851fa1dab26f94d68c5158acf41a0232f62d188866ff8`: [`N1+G+Q__BN.npz`](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G+Q__BN.npz).

#### Teacher G/Q feature states

![Teacher G and Q feature-state distributions](research_v2/figures/teacher_feature_distributions.png)

Marginal state counts use only the saved teacher feature cache at fixed cut 0.2 (60,000 samples). State 0 means unmeasurable. G counts `[21706, 1430, 5467, 9766, 21631]`; Q counts `[44770, 3853, 5191, 2259, 3927]`. Cache SHA256 `81b1517061aaf9489379a8ead8bdba64fde0764e9191e2f08b52f4172a8c698c`, extraction SHA256 `914188b59bcb60c501ad015ef80754faaefed61442ea848b9fc70aabff4cb085`, figure SHA256 `677e991171267089e5e122de4e431e98ceba584d1746265e2c1a074515bf23ce`: [`features.npz`](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/data/features.npz). These are teacher-data aggregates, not manual-data results.


### Regenerate this report

This command reads saved run JSON/NPZ, extraction metadata, the teacher feature cache, and frozen model metadata to regenerate this report and all four aggregate figures. It does not fit models or rerun evaluation.

```powershell
Set-Location -LiteralPath $env:TEMP
@'
from pathlib import Path
import sys
repository = Path('F:\\大学\\大三上\\人工智能\\BME1322-dmy')
sys.path.insert(0, str(repository))
from assignment2.research_v2.reporting.report import render_post_evaluation
teacher_run = Path('F:\\大学\\大三上\\人工智能\\BME1322-dmy\\assignment2\\runs\\v2\\teacher-dev-20261012T195738Z-f5e1a41b')
final_run = Path('F:\\大学\\大三上\\人工智能\\BME1322-dmy\\assignment2\\runs\\v2\\teacher-dev-20261012T195738Z-f5e1a41b')
render_post_evaluation(
    repository,
    development_run=teacher_run,
    final_run=final_run,
    output_path=Path('F:\\大学\\大三上\\人工智能\\BME1322-dmy\\assignment2\\research_v2_report.md'),
    source_root=Path('F:\\大学\\大三上\\人工智能\\BME1322-dmy\\assignment2\\research_v2'),
)
'@ | & 'C:\\Users\\21895\\miniconda3\\python.exe' -B -
```

This report is rendered from saved V2 result JSON and prediction NPZ artifacts. It does not fit models or tune parameters.

Report rendering time (UTC): `2026-10-12T20:28:48.274666+00:00`.

## Evaluation status
- Teacher six-fold development: verified; 60 row/model/fold artifacts. [assignment2/runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/results.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/results.json)
- Locked official-test evaluation: verified; 10 row/model artifacts. [assignment2/runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/results.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/results.json). The final run is an acceptance evaluation, not a historically unseen blind test.

## Registered teacher development results

Each cell is the mean ± population standard deviation across the six registered stratified outer folds. These are development summaries, not nested or untouched final estimates. The six-fold mean also informs development choices and is not an unbiased final estimate.

| Registered row | Model | Folds | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| N0 | NB | 6 | 0.8135 ± 0.0035 | 0.8125 ± 0.0037 | 0.8100 ± 0.0035 | 0.8092 ± 0.0037 |
| N0 | BN | 6 | 0.8179 ± 0.0034 | 0.8182 ± 0.0035 | 0.8145 ± 0.0035 | 0.8139 ± 0.0035 |
| N1 | NB | 6 | 0.8135 ± 0.0035 | 0.8125 ± 0.0037 | 0.8100 ± 0.0035 | 0.8092 ± 0.0036 |
| N1 | BN | 6 | 0.8179 ± 0.0034 | 0.8182 ± 0.0035 | 0.8145 ± 0.0035 | 0.8139 ± 0.0035 |
| N1+G | NB | 6 | 0.8198 ± 0.0034 | 0.8210 ± 0.0034 | 0.8168 ± 0.0034 | 0.8175 ± 0.0035 |
| N1+G | BN | 6 | 0.8235 ± 0.0036 | 0.8256 ± 0.0035 | 0.8205 ± 0.0036 | 0.8213 ± 0.0036 |
| N1+Q | NB | 6 | 0.8262 ± 0.0038 | 0.8267 ± 0.0040 | 0.8238 ± 0.0038 | 0.8236 ± 0.0039 |
| N1+Q | BN | 6 | 0.8293 ± 0.0034 | 0.8307 ± 0.0036 | 0.8269 ± 0.0035 | 0.8271 ± 0.0035 |
| N1+G+Q | NB | 6 | 0.8286 ± 0.0036 | 0.8308 ± 0.0033 | 0.8262 ± 0.0038 | 0.8270 ± 0.0037 |
| N1+G+Q | BN | 6 | 0.8322 ± 0.0040 | 0.8353 ± 0.0038 | 0.8298 ± 0.0041 | 0.8308 ± 0.0041 |

### Paired fold differences

Paired fold differences use the same validation indices, labels, and selected cut. They are descriptive development summaries, not an independent test or significance claim.

**Row effect relative to N1 (same architecture)**

| Row | Model | Δ Accuracy | Δ Macro F1 |
|---|---|---:|---:|
| N0 | NB | 0.0000 ± 0.0000 | -0.0000 ± 0.0000 |
| N0 | BN | 0.0000 ± 0.0000 | -0.0000 ± 0.0000 |
| N1 | NB | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| N1 | BN | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| N1+G | NB | 0.0064 ± 0.0024 | 0.0082 ± 0.0026 |
| N1+G | BN | 0.0055 ± 0.0025 | 0.0074 ± 0.0026 |
| N1+Q | NB | 0.0128 ± 0.0011 | 0.0143 ± 0.0012 |
| N1+Q | BN | 0.0114 ± 0.0007 | 0.0132 ± 0.0009 |
| N1+G+Q | NB | 0.0151 ± 0.0036 | 0.0177 ± 0.0039 |
| N1+G+Q | BN | 0.0142 ± 0.0028 | 0.0169 ± 0.0029 |

**Fixed SmallBN minus categorical NB (same feature row and fold)**

| Row | Δ Accuracy (BN − NB) | Δ Macro F1 (BN − NB) |
|---|---:|---:|
| N0 | 0.0045 ± 0.0011 | 0.0047 ± 0.0011 |
| N1 | 0.0045 ± 0.0011 | 0.0047 ± 0.0011 |
| N1+G | 0.0037 ± 0.0008 | 0.0038 ± 0.0007 |
| N1+Q | 0.0031 ± 0.0009 | 0.0035 ± 0.0010 |
| N1+G+Q | 0.0036 ± 0.0015 | 0.0038 ± 0.0016 |

N0 is a new-run reference adapter using the frozen ten-feature path on the same V2 split and estimator budget. The earlier six published V1 runs were not rerun or overwritten.

### Inner selections

| Outer fold | Chosen cap-ratio cut | Inner train n | Inner validation n | Selection rule |
|---:|---:|---:|---:|---|
| 0 | 0.35 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |
| 1 | 0.20 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |
| 2 | 0.35 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |
| 3 | 0.20 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |
| 4 | 0.20 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |
| 5 | 0.35 | 40000 | 10000 | mean inner NB/BN G+Q accuracy; tie .20 |

### G/Q feature availability

Valid and unmeasurable counts below come directly from the saved `extraction.json` `valid` and `unmeasurable` fields. The frozen legacy analysis formatter looks for `unavailable`, which the runner does not write; its empty value is not used here.

Source: [`extraction.json`](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/extraction.json); SHA256 `914188b59bcb60c501ad015ef80754faaefed61442ea848b9fc70aabff4cb085`; denominator `60000`.

| Geometry cut | Feature | Valid | Unmeasurable (state 0) | Valid rate | Unmeasurable rate |
|---:|---|---:|---:|---:|---:|
| 0.2 | G | 38294 | 21706 | 63.8233% | 36.1767% |
| 0.2 | Q | 15230 | 44770 | 25.3833% | 74.6167% |
| 0.35 | G | 38294 | 21706 | 63.8233% | 36.1767% |
| 0.35 | Q | 15230 | 44770 | 25.3833% | 74.6167% |

### N0/N1 same-sample feature agreement

N0 and N1 are compared row by row on the same 60,000 saved samples. This is a cache description, not evidence that the normalization causes an accuracy change.

| Geometry cut | Exact ten-feature rows | Exact row agreement | Total differing cells | A | V | L | K | Ru | Rl | H | C | E | J |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 59992 | 99.9867% | 11 | 6 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 2 |
| 0.35 | 59992 | 99.9867% | 11 | 6 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 2 | 2 |

Feature cache: [`features.npz`](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/data/features.npz); SHA256 `81b1517061aaf9489379a8ead8bdba64fde0764e9191e2f08b52f4172a8c698c`.

### Saved outer-fold error examples

![Three saved teacher validation errors](research_v2/figures/teacher_outer_errors.png)

The examples are the earliest fold-0 N1+G+Q SmallBN errors by saved training index, with actual 1→7 and 3→5 examples preferred when present. Raw images were recovered from the official train IDX files at the saved validation indices; N1 views use the frozen deterministic normalizer. G/Q codes are the saved feature states, with 0 meaning unmeasurable. These examples illustrate outer-validation errors and do not establish causes. Figure SHA256 `527b6f2dd180d258856582e9548589cbd53816cd09dceb849df1bb4208861de1`; selected error examples `3`.

### Per-fold results and prediction/CM source artifacts

Each linked NPZ contains saved truth and predictions; teacher archives also carry validation indices. The report recomputed the metrics from these arrays and checked them against results.json. Its arrays are sufficient to reproduce each fold's 10-class confusion matrix.

| Fold | Row | Model | Accuracy | Macro F1 | Δ Acc vs N1 | Δ Macro F1 vs N1 | Fit s | Predict s | Prediction/CM source | NPZ SHA256 | Stored hash check |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 0 | N0 | NB | 0.8126 | 0.8083 | 0.0000 | 0.0000 | 0.0065 | 0.0059 | [fold-0_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N0_NB.npz) | `3c8910b15cba45e46d7c7be1c84379ec0ad3ef60b6fccf7f1e80587e11beae44` | recorded and matched |
| 0 | N0 | BN | 0.8160 | 0.8117 | 0.0000 | 0.0000 | 0.0092 | 0.0084 | [fold-0_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N0_BN.npz) | `48c7316650bc6bab470e722a85f436c6762c31050675d51b6431dc0397a1662e` | recorded and matched |
| 0 | N1 | NB | 0.8126 | 0.8083 | 0.0000 | 0.0000 | 0.0097 | 0.0050 | [fold-0_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1_NB.npz) | `3c8910b15cba45e46d7c7be1c84379ec0ad3ef60b6fccf7f1e80587e11beae44` | recorded and matched |
| 0 | N1 | BN | 0.8160 | 0.8117 | 0.0000 | 0.0000 | 0.0084 | 0.0046 | [fold-0_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1_BN.npz) | `48c7316650bc6bab470e722a85f436c6762c31050675d51b6431dc0397a1662e` | recorded and matched |
| 0 | N1+G | NB | 0.8156 | 0.8133 | 0.0030 | 0.0050 | 0.0088 | 0.0060 | [fold-0_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G_NB.npz) | `849659ac6a98a4a565f9f394298ab6a2261af00eb81b99561e68ff0a256c9a2f` | recorded and matched |
| 0 | N1+G | BN | 0.8184 | 0.8163 | 0.0024 | 0.0046 | 0.0080 | 0.0059 | [fold-0_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G_BN.npz) | `46a31edd7cdfba58a8c8c21b5725d642ac04402f2e4a835a620fd4da462b346f` | recorded and matched |
| 0 | N1+Q | NB | 0.8235 | 0.8205 | 0.0109 | 0.0123 | 0.0083 | 0.0046 | [fold-0_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+Q_NB.npz) | `3f5dc8f60c110e4c52e50cdf057fad539b4106f3de5ecf31aa42ee998e84a438` | recorded and matched |
| 0 | N1+Q | BN | 0.8260 | 0.8234 | 0.0100 | 0.0117 | 0.0118 | 0.0051 | [fold-0_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+Q_BN.npz) | `c188aa27ef104a4895c09361d6b930c3af403a28df18cb4636c825542bfb19b5` | recorded and matched |
| 0 | N1+G+Q | NB | 0.8229 | 0.8212 | 0.0103 | 0.0129 | 0.0114 | 0.0052 | [fold-0_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G+Q_NB.npz) | `7ae13e620cba70e76c25dc4e639ae056d9d31ded1ffdd9343200ad5715aeb5f6` | recorded and matched |
| 0 | N1+G+Q | BN | 0.8261 | 0.8245 | 0.0101 | 0.0129 | 0.0140 | 0.0060 | [fold-0_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G+Q_BN.npz) | `58b4f0611d096b005c1755479eff11db6154e918d1665babc5899246b2c0336d` | recorded and matched |
| 1 | N0 | NB | 0.8116 | 0.8069 | 0.0000 | -0.0000 | 0.0118 | 0.0064 | [fold-1_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N0_NB.npz) | `197979603b9bd3e40c73d89e64e1dcc0e6229f9b078d19bdcfaa2453c1dacab5` | recorded and matched |
| 1 | N0 | BN | 0.8181 | 0.8133 | 0.0000 | 0.0000 | 0.0099 | 0.0051 | [fold-1_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N0_BN.npz) | `6a262a06f9f91fb5ef21f3199130d5eac5d622c76941ac07f8a5c1dbecc7ef69` | recorded and matched |
| 1 | N1 | NB | 0.8116 | 0.8069 | 0.0000 | 0.0000 | 0.0111 | 0.0059 | [fold-1_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1_NB.npz) | `318387acbe5895906e25b15910e392a43c0469647fd71dc62c3c9337a49551c7` | recorded and matched |
| 1 | N1 | BN | 0.8181 | 0.8133 | 0.0000 | 0.0000 | 0.0099 | 0.0068 | [fold-1_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1_BN.npz) | `6a262a06f9f91fb5ef21f3199130d5eac5d622c76941ac07f8a5c1dbecc7ef69` | recorded and matched |
| 1 | N1+G | NB | 0.8218 | 0.8192 | 0.0102 | 0.0123 | 0.0109 | 0.0079 | [fold-1_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G_NB.npz) | `80500dc6dd1522df51c00654c606e7a70adb7e3c5acb13d4ecdb5b6788dababc` | recorded and matched |
| 1 | N1+G | BN | 0.8253 | 0.8227 | 0.0072 | 0.0095 | 0.0099 | 0.0060 | [fold-1_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G_BN.npz) | `c656f7fca3371f721086248defdbfeca3d633848d108f87c5893c5d9e507354d` | recorded and matched |
| 1 | N1+Q | NB | 0.8261 | 0.8232 | 0.0145 | 0.0163 | 0.0119 | 0.0062 | [fold-1_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+Q_NB.npz) | `29e7ef3b5a84eced8578bd509f0f410a8b521f67e744de481569e5bd88902cd5` | recorded and matched |
| 1 | N1+Q | BN | 0.8302 | 0.8279 | 0.0121 | 0.0146 | 0.0113 | 0.0068 | [fold-1_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+Q_BN.npz) | `815d6bcedc5fa6956fb13aeb472e0ce620d08dadef365ba7b96687667031e3c9` | recorded and matched |
| 1 | N1+G+Q | NB | 0.8332 | 0.8317 | 0.0216 | 0.0248 | 0.0110 | 0.0057 | [fold-1_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G+Q_NB.npz) | `2f0a94744f888996fb72520ddf266755bc9e61177fb117a2e6867bc4f075d1ac` | recorded and matched |
| 1 | N1+G+Q | BN | 0.8347 | 0.8332 | 0.0166 | 0.0199 | 0.0096 | 0.0072 | [fold-1_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G+Q_BN.npz) | `5232af113d3b2ddba125bcc857c8d9a3a8eb42d71aab83ac918ff60030da7c9c` | recorded and matched |
| 2 | N0 | NB | 0.8160 | 0.8120 | 0.0000 | 0.0000 | 0.0069 | 0.0048 | [fold-2_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N0_NB.npz) | `598b1cdd8e420aedbafd0b1bba7392e649607e81a78786d9bbccbce3a2e2140a` | recorded and matched |
| 2 | N0 | BN | 0.8191 | 0.8151 | 0.0000 | 0.0000 | 0.0098 | 0.0045 | [fold-2_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N0_BN.npz) | `dfc91e720cb5bdb588cfc5fd06faa6af54c647652731b33e7d140d8853a20bb8` | recorded and matched |
| 2 | N1 | NB | 0.8160 | 0.8120 | 0.0000 | 0.0000 | 0.0075 | 0.0043 | [fold-2_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1_NB.npz) | `598b1cdd8e420aedbafd0b1bba7392e649607e81a78786d9bbccbce3a2e2140a` | recorded and matched |
| 2 | N1 | BN | 0.8191 | 0.8151 | 0.0000 | 0.0000 | 0.0071 | 0.0053 | [fold-2_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1_BN.npz) | `dfc91e720cb5bdb588cfc5fd06faa6af54c647652731b33e7d140d8853a20bb8` | recorded and matched |
| 2 | N1+G | NB | 0.8224 | 0.8200 | 0.0064 | 0.0081 | 0.0086 | 0.0047 | [fold-2_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G_NB.npz) | `0879d8b6bc1eb603d664b86c668e3068356d13bde2b01f6d106d5db8a16401bb` | recorded and matched |
| 2 | N1+G | BN | 0.8274 | 0.8251 | 0.0083 | 0.0100 | 0.0085 | 0.0049 | [fold-2_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G_BN.npz) | `d03a5df8da27aa707c35b93f3cba04035d00c6517adb48824cbef6856a17d188` | recorded and matched |
| 2 | N1+Q | NB | 0.8289 | 0.8263 | 0.0129 | 0.0143 | 0.0071 | 0.0050 | [fold-2_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+Q_NB.npz) | `c1a13a6d736ea45c10ae4b8f92894722746e13631bf859bae5804e9c4507ca4b` | recorded and matched |
| 2 | N1+Q | BN | 0.8308 | 0.8285 | 0.0117 | 0.0135 | 0.0099 | 0.0048 | [fold-2_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+Q_BN.npz) | `8127b581570f8c4a7f50a082972bbbdd11324de5250bb5e1ab0583d3a51edeba` | recorded and matched |
| 2 | N1+G+Q | NB | 0.8306 | 0.8289 | 0.0146 | 0.0169 | 0.0080 | 0.0054 | [fold-2_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G+Q_NB.npz) | `f1efbcfe538fb4cb1432d25b28cf3ae0f8c6f1bb3e4fca92054b41abf2d3007a` | recorded and matched |
| 2 | N1+G+Q | BN | 0.8349 | 0.8334 | 0.0158 | 0.0183 | 0.0110 | 0.0053 | [fold-2_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G+Q_BN.npz) | `272d911c15c2325d5fd018e6431a28533058b99c8e000d5614541e6e7ef29238` | recorded and matched |
| 3 | N0 | NB | 0.8091 | 0.8050 | 0.0000 | 0.0000 | 0.0066 | 0.0044 | [fold-3_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N0_NB.npz) | `bda2b11e6bb41c3bdc65e231e31d7fc33bd7bd2e75a19c5b00a3e820d511f1a4` | recorded and matched |
| 3 | N0 | BN | 0.8134 | 0.8097 | 0.0000 | 0.0000 | 0.0070 | 0.0055 | [fold-3_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N0_BN.npz) | `92bc35ba2fe20d16e35e6abb82b719049c0a3142bf78fbd7d360c2cdebd3f61c` | recorded and matched |
| 3 | N1 | NB | 0.8091 | 0.8050 | 0.0000 | 0.0000 | 0.0079 | 0.0041 | [fold-3_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1_NB.npz) | `bda2b11e6bb41c3bdc65e231e31d7fc33bd7bd2e75a19c5b00a3e820d511f1a4` | recorded and matched |
| 3 | N1 | BN | 0.8134 | 0.8097 | 0.0000 | 0.0000 | 0.0089 | 0.0043 | [fold-3_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1_BN.npz) | `92bc35ba2fe20d16e35e6abb82b719049c0a3142bf78fbd7d360c2cdebd3f61c` | recorded and matched |
| 3 | N1+G | NB | 0.8177 | 0.8160 | 0.0086 | 0.0109 | 0.0071 | 0.0051 | [fold-3_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G_NB.npz) | `d8da34b38db9ec387f20b9e1b55a42edcd4ad08e80ac9347ed2517f711e6b60a` | recorded and matched |
| 3 | N1+G | BN | 0.8219 | 0.8201 | 0.0085 | 0.0103 | 0.0086 | 0.0047 | [fold-3_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G_BN.npz) | `246b0f1abd4c5bdd9c48d20ced9ac372bf9aaa3917ca4e5ea2b47f9c1913ef4b` | recorded and matched |
| 3 | N1+Q | NB | 0.8219 | 0.8195 | 0.0128 | 0.0144 | 0.0085 | 0.0040 | [fold-3_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+Q_NB.npz) | `0e14ca63742c1e1657a43a5df00b08ec653d2d2afda3b42918d142b28a2f612e` | recorded and matched |
| 3 | N1+Q | BN | 0.8252 | 0.8231 | 0.0118 | 0.0134 | 0.0074 | 0.0046 | [fold-3_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+Q_BN.npz) | `eb3f180bd243ac86bec441e0bd94cd8a72ab0a0ea420dff4b567d6dba00aecf3` | recorded and matched |
| 3 | N1+G+Q | NB | 0.8263 | 0.8252 | 0.0172 | 0.0201 | 0.0078 | 0.0060 | [fold-3_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G+Q_NB.npz) | `720a0c45e251b3e8b57b2a96046e14d6e11d80523e09a785d90c48a069380fba` | recorded and matched |
| 3 | N1+G+Q | BN | 0.8314 | 0.8304 | 0.0180 | 0.0207 | 0.0087 | 0.0049 | [fold-3_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G+Q_BN.npz) | `244d8f39fe893ac66ef70f8b9a93388eaea5cbebf85b8de9a0ef5dd1e67a68ea` | recorded and matched |
| 4 | N0 | NB | 0.8116 | 0.8074 | 0.0000 | -0.0000 | 0.0066 | 0.0040 | [fold-4_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N0_NB.npz) | `290f6be3f18113d9e328a461a09f9c0c6020edb4c49a6ad5cbf6c5500b792267` | recorded and matched |
| 4 | N0 | BN | 0.8165 | 0.8128 | 0.0000 | -0.0000 | 0.0072 | 0.0045 | [fold-4_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N0_BN.npz) | `46f167a82ba37c32790812aba1db0b5f64c8ee452b04a29022ed8e9a51f4db4c` | recorded and matched |
| 4 | N1 | NB | 0.8116 | 0.8074 | 0.0000 | 0.0000 | 0.0072 | 0.0038 | [fold-4_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1_NB.npz) | `2a1eedb81ab4934bcd54b2698a2ee12a45e1fafc0c29adc48e3d270b8868ed92` | recorded and matched |
| 4 | N1 | BN | 0.8165 | 0.8129 | 0.0000 | 0.0000 | 0.0083 | 0.0040 | [fold-4_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1_BN.npz) | `389a7766a39da51e302d4597ade9974e6e4d0d295246df648236331f337ce34a` | recorded and matched |
| 4 | N1+G | NB | 0.8164 | 0.8136 | 0.0048 | 0.0063 | 0.0075 | 0.0040 | [fold-4_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G_NB.npz) | `5c9f83b682995de4f559c565bdb77d9d7dc5e7de59b2033e559b0acb9e31e563` | recorded and matched |
| 4 | N1+G | BN | 0.8199 | 0.8176 | 0.0034 | 0.0047 | 0.0080 | 0.0055 | [fold-4_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G_BN.npz) | `b250c1e83dea7aa75c184c256a04f056f70fc322c48ae317a5f3236e6146416d` | recorded and matched |
| 4 | N1+Q | NB | 0.8240 | 0.8211 | 0.0124 | 0.0137 | 0.0076 | 0.0047 | [fold-4_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+Q_NB.npz) | `7ce896b805be8e3ab2816826ee4e59a052ad5a0f2c02013e737f0abca1811918` | recorded and matched |
| 4 | N1+Q | BN | 0.8284 | 0.8259 | 0.0119 | 0.0131 | 0.0082 | 0.0046 | [fold-4_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+Q_BN.npz) | `05ec1f7a4e09c2645606f3222e6aa193c59f1d4dca1b796831566550fbaa9caa` | recorded and matched |
| 4 | N1+G+Q | NB | 0.8264 | 0.8245 | 0.0148 | 0.0172 | 0.0099 | 0.0063 | [fold-4_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G+Q_NB.npz) | `05392f4254ce30a4a39293021495fb57ed3a7585c388d09364e15b8f080b6360` | recorded and matched |
| 4 | N1+G+Q | BN | 0.8284 | 0.8269 | 0.0119 | 0.0141 | 0.0096 | 0.0047 | [fold-4_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G+Q_BN.npz) | `d70c30058fb54f99f92a637e3452615be5bea251e1d28bc8d22a03c430626abe` | recorded and matched |
| 5 | N0 | NB | 0.8199 | 0.8159 | 0.0000 | 0.0000 | 0.0065 | 0.0044 | [fold-5_N0_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N0_NB.npz) | `df251c7bc986e4843334a189980d231b2c4ed03dd1665d9e4b8d85cc6c803515` | recorded and matched |
| 5 | N0 | BN | 0.8245 | 0.8209 | 0.0000 | 0.0000 | 0.0071 | 0.0038 | [fold-5_N0_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N0_BN.npz) | `7bd9efe88ce7f5458799b8e7e60a7f625e4f22ad9091d8843801f064313de4ef` | recorded and matched |
| 5 | N1 | NB | 0.8199 | 0.8159 | 0.0000 | 0.0000 | 0.0068 | 0.0037 | [fold-5_N1_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1_NB.npz) | `df251c7bc986e4843334a189980d231b2c4ed03dd1665d9e4b8d85cc6c803515` | recorded and matched |
| 5 | N1 | BN | 0.8245 | 0.8209 | 0.0000 | 0.0000 | 0.0084 | 0.0042 | [fold-5_N1_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1_BN.npz) | `7bd9efe88ce7f5458799b8e7e60a7f625e4f22ad9091d8843801f064313de4ef` | recorded and matched |
| 5 | N1+G | NB | 0.8250 | 0.8228 | 0.0051 | 0.0068 | 0.0074 | 0.0042 | [fold-5_N1+G_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G_NB.npz) | `623a0ea7764e6037d5f31d9c7f93d0d10b311bd4b92cff73df8799ea83289e80` | recorded and matched |
| 5 | N1+G | BN | 0.8279 | 0.8259 | 0.0034 | 0.0050 | 0.0073 | 0.0060 | [fold-5_N1+G_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G_BN.npz) | `2ec4ec2e1b51f00015f1ce1e823a6c4e3624d3f6970d8d2b3abf83355a79fd6e` | recorded and matched |
| 5 | N1+Q | NB | 0.8331 | 0.8308 | 0.0132 | 0.0149 | 0.0093 | 0.0039 | [fold-5_N1+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+Q_NB.npz) | `3ffaf8a915fe7018a853d20c02bdd238ce3e2697de730b972cf236625614682c` | recorded and matched |
| 5 | N1+Q | BN | 0.8354 | 0.8335 | 0.0109 | 0.0127 | 0.0081 | 0.0042 | [fold-5_N1+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+Q_BN.npz) | `61a7265726c9aba847d1e0009351f623ecdbaf418a4993e4462cf0d0bf026569` | recorded and matched |
| 5 | N1+G+Q | NB | 0.8319 | 0.8305 | 0.0120 | 0.0145 | 0.0079 | 0.0063 | [fold-5_N1+G+Q_NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G+Q_NB.npz) | `877b952bed18fd4bd540cf2f168cb50ca800a8bb0619ca0791451530591e90eb` | recorded and matched |
| 5 | N1+G+Q | BN | 0.8375 | 0.8365 | 0.0130 | 0.0156 | 0.0085 | 0.0058 | [fold-5_N1+G+Q_BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G+Q_BN.npz) | `0eac17a30c741987f795b8ae486f56687b67db7d190007d508e9d578aa27b770` | recorded and matched |

### Grouped permutation summary

The values below summarize predictive dependence after joint permutation without refitting. Each outer validation fold uses seed 2026 and five repeats. Permutation breaks a group's joint relation to the remaining features; it is not causal importance.

| Architecture / group | Folds | Mean accuracy drop across fold means | SD across fold means | Mean within-fold permutation SD |
|---|---:|---:|---:|---:|
| BN:C+E | 6 | 0.029940 | 0.002968 | 0.002135 |
| BN:G | 6 | 0.025430 | 0.003080 | 0.001716 |
| BN:H+J | 6 | 0.105927 | 0.004011 | 0.002908 |
| BN:Q | 6 | 0.032153 | 0.002069 | 0.001518 |
| NB:C+E | 6 | 0.028633 | 0.003097 | 0.002180 |
| NB:G | 6 | 0.025497 | 0.002726 | 0.002017 |
| NB:H+J | 6 | 0.111930 | 0.003329 | 0.002468 |
| NB:Q | 6 | 0.029880 | 0.000903 | 0.001486 |

### Pooled out-of-fold confusion matrices and per-class metrics

Matrices below pool the saved out-of-fold predictions over all six folds. The primary comparison remains the fold mean and spread above.

<details><summary>N0 / NB: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5439 | 2 | 136 | 18 | 9 | 56 | 73 | 6 | 179 | 5 |
| 1 | 0 | 6215 | 64 | 218 | 15 | 197 | 5 | 25 | 0 | 3 |
| 2 | 55 | 53 | 4091 | 566 | 62 | 415 | 393 | 59 | 256 | 8 |
| 3 | 14 | 351 | 350 | 4479 | 183 | 201 | 36 | 340 | 86 | 91 |
| 4 | 6 | 8 | 115 | 175 | 5217 | 31 | 22 | 48 | 14 | 206 |
| 5 | 31 | 827 | 306 | 667 | 104 | 2940 | 96 | 343 | 86 | 21 |
| 6 | 42 | 79 | 536 | 37 | 13 | 108 | 5064 | 0 | 39 | 0 |
| 7 | 0 | 89 | 5 | 176 | 434 | 93 | 0 | 5353 | 2 | 113 |
| 8 | 48 | 12 | 166 | 43 | 100 | 80 | 128 | 5 | 5074 | 195 |
| 9 | 54 | 22 | 8 | 78 | 418 | 34 | 0 | 295 | 104 | 4936 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9561 | 0.9183 | 0.9368 |
| 1 | 6742 | 0.8116 | 0.9218 | 0.8632 |
| 2 | 5958 | 0.7082 | 0.6866 | 0.6972 |
| 3 | 6131 | 0.6937 | 0.7305 | 0.7116 |
| 4 | 5842 | 0.7959 | 0.8930 | 0.8417 |
| 5 | 5421 | 0.7076 | 0.5423 | 0.6140 |
| 6 | 5918 | 0.8706 | 0.8557 | 0.8631 |
| 7 | 6265 | 0.8268 | 0.8544 | 0.8404 |
| 8 | 5851 | 0.8688 | 0.8672 | 0.8680 |
| 9 | 5949 | 0.8849 | 0.8297 | 0.8564 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N0_NB.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N0_NB.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N0_NB.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N0_NB.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N0_NB.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N0_NB.npz)

</details>

<details><summary>N0 / BN: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5440 | 2 | 121 | 20 | 9 | 47 | 105 | 6 | 170 | 3 |
| 1 | 0 | 6202 | 56 | 224 | 16 | 209 | 5 | 26 | 1 | 3 |
| 2 | 52 | 53 | 4168 | 586 | 69 | 408 | 328 | 58 | 231 | 5 |
| 3 | 15 | 352 | 326 | 4519 | 189 | 201 | 34 | 359 | 65 | 71 |
| 4 | 2 | 8 | 110 | 184 | 5247 | 33 | 13 | 72 | 7 | 166 |
| 5 | 32 | 807 | 305 | 680 | 119 | 2937 | 110 | 344 | 69 | 18 |
| 6 | 40 | 53 | 453 | 43 | 12 | 41 | 5240 | 0 | 36 | 0 |
| 7 | 0 | 89 | 5 | 167 | 475 | 75 | 0 | 5374 | 2 | 78 |
| 8 | 25 | 14 | 217 | 51 | 94 | 91 | 109 | 6 | 5048 | 196 |
| 9 | 49 | 23 | 7 | 74 | 418 | 35 | 0 | 358 | 84 | 4901 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9620 | 0.9185 | 0.9397 |
| 1 | 6742 | 0.8157 | 0.9199 | 0.8647 |
| 2 | 5958 | 0.7226 | 0.6996 | 0.7109 |
| 3 | 6131 | 0.6901 | 0.7371 | 0.7128 |
| 4 | 5842 | 0.7893 | 0.8982 | 0.8402 |
| 5 | 5421 | 0.7204 | 0.5418 | 0.6184 |
| 6 | 5918 | 0.8816 | 0.8854 | 0.8835 |
| 7 | 6265 | 0.8139 | 0.8578 | 0.8353 |
| 8 | 5851 | 0.8836 | 0.8628 | 0.8731 |
| 9 | 5949 | 0.9008 | 0.8238 | 0.8606 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N0_BN.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N0_BN.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N0_BN.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N0_BN.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N0_BN.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N0_BN.npz)

</details>

<details><summary>N1 / NB: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5439 | 2 | 136 | 18 | 9 | 56 | 73 | 6 | 179 | 5 |
| 1 | 0 | 6215 | 64 | 218 | 15 | 197 | 5 | 25 | 0 | 3 |
| 2 | 55 | 53 | 4092 | 566 | 62 | 415 | 393 | 59 | 255 | 8 |
| 3 | 14 | 351 | 350 | 4479 | 183 | 201 | 36 | 340 | 86 | 91 |
| 4 | 6 | 8 | 115 | 175 | 5217 | 31 | 22 | 48 | 14 | 206 |
| 5 | 31 | 827 | 306 | 667 | 104 | 2940 | 96 | 343 | 86 | 21 |
| 6 | 42 | 79 | 536 | 37 | 13 | 108 | 5064 | 0 | 39 | 0 |
| 7 | 0 | 89 | 5 | 176 | 434 | 93 | 0 | 5353 | 2 | 113 |
| 8 | 48 | 12 | 168 | 43 | 99 | 80 | 128 | 5 | 5073 | 195 |
| 9 | 54 | 22 | 8 | 78 | 418 | 34 | 0 | 295 | 104 | 4936 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9561 | 0.9183 | 0.9368 |
| 1 | 6742 | 0.8116 | 0.9218 | 0.8632 |
| 2 | 5958 | 0.7080 | 0.6868 | 0.6972 |
| 3 | 6131 | 0.6937 | 0.7305 | 0.7116 |
| 4 | 5842 | 0.7960 | 0.8930 | 0.8417 |
| 5 | 5421 | 0.7076 | 0.5423 | 0.6140 |
| 6 | 5918 | 0.8706 | 0.8557 | 0.8631 |
| 7 | 6265 | 0.8268 | 0.8544 | 0.8404 |
| 8 | 5851 | 0.8690 | 0.8670 | 0.8680 |
| 9 | 5949 | 0.8849 | 0.8297 | 0.8564 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1_NB.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1_NB.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1_NB.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1_NB.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1_NB.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1_NB.npz)

</details>

<details><summary>N1 / BN: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5440 | 2 | 121 | 20 | 9 | 47 | 105 | 6 | 170 | 3 |
| 1 | 0 | 6202 | 56 | 224 | 16 | 209 | 5 | 26 | 1 | 3 |
| 2 | 52 | 53 | 4168 | 586 | 69 | 408 | 328 | 58 | 231 | 5 |
| 3 | 15 | 352 | 326 | 4519 | 189 | 201 | 34 | 359 | 65 | 71 |
| 4 | 2 | 8 | 110 | 184 | 5247 | 33 | 13 | 72 | 7 | 166 |
| 5 | 32 | 807 | 305 | 680 | 119 | 2937 | 110 | 344 | 69 | 18 |
| 6 | 40 | 53 | 453 | 43 | 12 | 41 | 5240 | 0 | 36 | 0 |
| 7 | 0 | 89 | 5 | 167 | 475 | 75 | 0 | 5374 | 2 | 78 |
| 8 | 25 | 14 | 218 | 51 | 93 | 91 | 109 | 6 | 5048 | 196 |
| 9 | 49 | 23 | 7 | 74 | 418 | 35 | 0 | 358 | 84 | 4901 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9620 | 0.9185 | 0.9397 |
| 1 | 6742 | 0.8157 | 0.9199 | 0.8647 |
| 2 | 5958 | 0.7225 | 0.6996 | 0.7108 |
| 3 | 6131 | 0.6901 | 0.7371 | 0.7128 |
| 4 | 5842 | 0.7894 | 0.8982 | 0.8403 |
| 5 | 5421 | 0.7204 | 0.5418 | 0.6184 |
| 6 | 5918 | 0.8816 | 0.8854 | 0.8835 |
| 7 | 6265 | 0.8139 | 0.8578 | 0.8353 |
| 8 | 5851 | 0.8836 | 0.8628 | 0.8731 |
| 9 | 5949 | 0.9008 | 0.8238 | 0.8606 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1_BN.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1_BN.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1_BN.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1_BN.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1_BN.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1_BN.npz)

</details>

<details><summary>N1+G / NB: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5325 | 2 | 154 | 19 | 10 | 132 | 78 | 4 | 195 | 4 |
| 1 | 0 | 6276 | 71 | 184 | 23 | 150 | 2 | 34 | 0 | 2 |
| 2 | 36 | 50 | 4114 | 666 | 64 | 504 | 260 | 66 | 190 | 8 |
| 3 | 11 | 314 | 302 | 4505 | 167 | 261 | 41 | 395 | 74 | 61 |
| 4 | 2 | 11 | 106 | 166 | 5277 | 24 | 21 | 103 | 10 | 122 |
| 5 | 27 | 513 | 269 | 607 | 88 | 3381 | 107 | 339 | 69 | 21 |
| 6 | 32 | 86 | 574 | 19 | 12 | 104 | 5049 | 0 | 42 | 0 |
| 7 | 0 | 86 | 6 | 161 | 397 | 101 | 0 | 5469 | 2 | 43 |
| 8 | 60 | 11 | 279 | 43 | 90 | 85 | 96 | 11 | 4977 | 199 |
| 9 | 48 | 20 | 6 | 117 | 397 | 31 | 0 | 408 | 106 | 4816 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9610 | 0.8990 | 0.9290 |
| 1 | 6742 | 0.8517 | 0.9309 | 0.8895 |
| 2 | 5958 | 0.6995 | 0.6905 | 0.6950 |
| 3 | 6131 | 0.6945 | 0.7348 | 0.7141 |
| 4 | 5842 | 0.8087 | 0.9033 | 0.8534 |
| 5 | 5421 | 0.7084 | 0.6237 | 0.6633 |
| 6 | 5918 | 0.8930 | 0.8532 | 0.8726 |
| 7 | 6265 | 0.8008 | 0.8729 | 0.8353 |
| 8 | 5851 | 0.8786 | 0.8506 | 0.8644 |
| 9 | 5949 | 0.9128 | 0.8095 | 0.8581 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G_NB.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G_NB.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G_NB.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G_NB.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G_NB.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G_NB.npz)

</details>

<details><summary>N1+G / BN: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5323 | 1 | 167 | 19 | 11 | 134 | 89 | 3 | 173 | 3 |
| 1 | 0 | 6284 | 55 | 195 | 31 | 139 | 3 | 33 | 0 | 2 |
| 2 | 29 | 46 | 4270 | 606 | 70 | 494 | 222 | 64 | 152 | 5 |
| 3 | 11 | 315 | 324 | 4497 | 173 | 263 | 35 | 401 | 62 | 50 |
| 4 | 3 | 12 | 105 | 162 | 5296 | 25 | 19 | 105 | 8 | 107 |
| 5 | 28 | 509 | 282 | 611 | 106 | 3355 | 124 | 333 | 57 | 16 |
| 6 | 35 | 78 | 528 | 16 | 14 | 52 | 5158 | 0 | 37 | 0 |
| 7 | 0 | 86 | 7 | 159 | 415 | 85 | 0 | 5478 | 1 | 34 |
| 8 | 34 | 13 | 319 | 50 | 101 | 103 | 88 | 11 | 4941 | 191 |
| 9 | 46 | 22 | 6 | 119 | 396 | 34 | 0 | 435 | 85 | 4806 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9662 | 0.8987 | 0.9312 |
| 1 | 6742 | 0.8531 | 0.9321 | 0.8908 |
| 2 | 5958 | 0.7043 | 0.7167 | 0.7104 |
| 3 | 6131 | 0.6989 | 0.7335 | 0.7158 |
| 4 | 5842 | 0.8008 | 0.9065 | 0.8504 |
| 5 | 5421 | 0.7163 | 0.6189 | 0.6640 |
| 6 | 5918 | 0.8989 | 0.8716 | 0.8850 |
| 7 | 6265 | 0.7982 | 0.8744 | 0.8346 |
| 8 | 5851 | 0.8958 | 0.8445 | 0.8694 |
| 9 | 5949 | 0.9217 | 0.8079 | 0.8611 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G_BN.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G_BN.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G_BN.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G_BN.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G_BN.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G_BN.npz)

</details>

<details><summary>N1+Q / NB: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5514 | 4 | 45 | 23 | 10 | 38 | 97 | 7 | 180 | 5 |
| 1 | 0 | 6288 | 63 | 248 | 17 | 100 | 8 | 14 | 1 | 3 |
| 2 | 54 | 25 | 3880 | 584 | 75 | 628 | 408 | 24 | 272 | 8 |
| 3 | 14 | 316 | 292 | 4556 | 213 | 170 | 35 | 352 | 89 | 94 |
| 4 | 9 | 6 | 111 | 188 | 5247 | 22 | 22 | 17 | 14 | 206 |
| 5 | 23 | 357 | 281 | 809 | 134 | 3529 | 79 | 94 | 94 | 21 |
| 6 | 44 | 115 | 347 | 38 | 14 | 30 | 5289 | 0 | 41 | 0 |
| 7 | 0 | 95 | 6 | 255 | 514 | 65 | 0 | 5202 | 2 | 126 |
| 8 | 44 | 9 | 167 | 48 | 100 | 55 | 125 | 4 | 5103 | 196 |
| 9 | 52 | 21 | 5 | 95 | 438 | 88 | 0 | 175 | 108 | 4967 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9583 | 0.9309 | 0.9444 |
| 1 | 6742 | 0.8690 | 0.9327 | 0.8997 |
| 2 | 5958 | 0.7466 | 0.6512 | 0.6957 |
| 3 | 6131 | 0.6657 | 0.7431 | 0.7023 |
| 4 | 5842 | 0.7760 | 0.8982 | 0.8326 |
| 5 | 5421 | 0.7469 | 0.6510 | 0.6956 |
| 6 | 5918 | 0.8723 | 0.8937 | 0.8829 |
| 7 | 6265 | 0.8833 | 0.8303 | 0.8560 |
| 8 | 5851 | 0.8643 | 0.8722 | 0.8682 |
| 9 | 5949 | 0.8829 | 0.8349 | 0.8582 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+Q_NB.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+Q_NB.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+Q_NB.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+Q_NB.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+Q_NB.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+Q_NB.npz)

</details>

<details><summary>N1+Q / BN: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5491 | 4 | 51 | 26 | 10 | 41 | 115 | 7 | 175 | 3 |
| 1 | 0 | 6290 | 57 | 250 | 22 | 96 | 9 | 13 | 2 | 3 |
| 2 | 51 | 22 | 3991 | 604 | 77 | 623 | 326 | 21 | 237 | 6 |
| 3 | 16 | 317 | 273 | 4614 | 210 | 166 | 29 | 347 | 67 | 92 |
| 4 | 5 | 6 | 105 | 196 | 5268 | 28 | 12 | 15 | 7 | 200 |
| 5 | 23 | 352 | 277 | 822 | 166 | 3513 | 77 | 93 | 80 | 18 |
| 6 | 43 | 68 | 349 | 44 | 13 | 25 | 5334 | 0 | 42 | 0 |
| 7 | 1 | 94 | 5 | 260 | 517 | 53 | 0 | 5208 | 2 | 125 |
| 8 | 23 | 9 | 216 | 59 | 97 | 65 | 100 | 5 | 5085 | 192 |
| 9 | 49 | 21 | 6 | 101 | 434 | 89 | 0 | 198 | 85 | 4966 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9630 | 0.9271 | 0.9447 |
| 1 | 6742 | 0.8757 | 0.9330 | 0.9034 |
| 2 | 5958 | 0.7488 | 0.6699 | 0.7071 |
| 3 | 6131 | 0.6614 | 0.7526 | 0.7041 |
| 4 | 5842 | 0.7731 | 0.9017 | 0.8325 |
| 5 | 5421 | 0.7476 | 0.6480 | 0.6943 |
| 6 | 5918 | 0.8887 | 0.9013 | 0.8950 |
| 7 | 6265 | 0.8817 | 0.8313 | 0.8557 |
| 8 | 5851 | 0.8795 | 0.8691 | 0.8742 |
| 9 | 5949 | 0.8860 | 0.8348 | 0.8596 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+Q_BN.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+Q_BN.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+Q_BN.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+Q_BN.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+Q_BN.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+Q_BN.npz)

</details>

<details><summary>N1+G+Q / NB: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5354 | 8 | 106 | 35 | 14 | 106 | 88 | 7 | 200 | 5 |
| 1 | 0 | 6305 | 72 | 221 | 26 | 89 | 5 | 21 | 0 | 3 |
| 2 | 34 | 22 | 4052 | 681 | 72 | 613 | 255 | 25 | 196 | 8 |
| 3 | 11 | 285 | 257 | 4635 | 205 | 209 | 40 | 343 | 76 | 70 |
| 4 | 2 | 7 | 101 | 168 | 5344 | 21 | 22 | 24 | 10 | 143 |
| 5 | 21 | 324 | 260 | 743 | 108 | 3681 | 81 | 104 | 75 | 24 |
| 6 | 35 | 128 | 395 | 22 | 14 | 68 | 5213 | 0 | 43 | 0 |
| 7 | 1 | 83 | 6 | 250 | 499 | 62 | 0 | 5287 | 2 | 75 |
| 8 | 56 | 11 | 280 | 45 | 97 | 63 | 98 | 6 | 4993 | 202 |
| 9 | 47 | 25 | 5 | 154 | 440 | 79 | 0 | 244 | 106 | 4849 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9628 | 0.9039 | 0.9324 |
| 1 | 6742 | 0.8759 | 0.9352 | 0.9046 |
| 2 | 5958 | 0.7322 | 0.6801 | 0.7052 |
| 3 | 6131 | 0.6665 | 0.7560 | 0.7084 |
| 4 | 5842 | 0.7837 | 0.9148 | 0.8442 |
| 5 | 5421 | 0.7375 | 0.6790 | 0.7071 |
| 6 | 5918 | 0.8985 | 0.8809 | 0.8896 |
| 7 | 6265 | 0.8723 | 0.8439 | 0.8579 |
| 8 | 5851 | 0.8758 | 0.8534 | 0.8644 |
| 9 | 5949 | 0.9015 | 0.8151 | 0.8561 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G+Q_NB.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G+Q_NB.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G+Q_NB.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G+Q_NB.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G+Q_NB.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G+Q_NB.npz)

</details>

<details><summary>N1+G+Q / BN: six-fold pooled out-of-fold predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5350 | 6 | 107 | 36 | 13 | 112 | 109 | 7 | 181 | 2 |
| 1 | 0 | 6310 | 53 | 231 | 37 | 81 | 6 | 20 | 2 | 2 |
| 2 | 26 | 21 | 4210 | 615 | 78 | 587 | 226 | 26 | 164 | 5 |
| 3 | 12 | 283 | 276 | 4641 | 212 | 204 | 34 | 351 | 62 | 56 |
| 4 | 3 | 6 | 104 | 164 | 5372 | 23 | 21 | 25 | 9 | 115 |
| 5 | 23 | 319 | 285 | 746 | 134 | 3641 | 83 | 107 | 64 | 19 |
| 6 | 35 | 101 | 405 | 20 | 14 | 28 | 5276 | 0 | 39 | 0 |
| 7 | 1 | 83 | 7 | 250 | 511 | 49 | 0 | 5312 | 1 | 51 |
| 8 | 26 | 11 | 316 | 55 | 104 | 77 | 87 | 7 | 4974 | 194 |
| 9 | 46 | 21 | 5 | 152 | 451 | 86 | 0 | 259 | 85 | 4844 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 0.9689 | 0.9033 | 0.9349 |
| 1 | 6742 | 0.8812 | 0.9359 | 0.9077 |
| 2 | 5958 | 0.7299 | 0.7066 | 0.7181 |
| 3 | 6131 | 0.6716 | 0.7570 | 0.7118 |
| 4 | 5842 | 0.7756 | 0.9195 | 0.8415 |
| 5 | 5421 | 0.7449 | 0.6716 | 0.7064 |
| 6 | 5918 | 0.9031 | 0.8915 | 0.8973 |
| 7 | 6265 | 0.8688 | 0.8479 | 0.8582 |
| 8 | 5851 | 0.8912 | 0.8501 | 0.8702 |
| 9 | 5949 | 0.9160 | 0.8143 | 0.8622 |

Saved per-fold prediction arrays: [fold 0](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-0_N1+G+Q_BN.npz), [fold 1](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-1_N1+G+Q_BN.npz), [fold 2](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-2_N1+G+Q_BN.npz), [fold 3](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-3_N1+G+Q_BN.npz), [fold 4](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-4_N1+G+Q_BN.npz), [fold 5](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/fold-5_N1+G+Q_BN.npz)

</details>


### Runtime and hardware

Machine: `Windows-11-10.0.26200-SP0`; processor: `AMD64 Family 25 Model 116 Stepping 1, AuthenticAMD`; extraction batch size: `256`.

| Stage | Seconds |
|---|---:|
| N0_extraction_seconds | 17.994924 |
| features_0.2_seconds | 74.412525 |
| features_0.35_seconds | 71.885077 |
| normalization_seconds | 12.196642 |
| model fit mean ± population SD | 0.008724 ± 0.001634 |
| model prediction mean ± population SD | 0.005159 ± 0.001018 |

Extraction details: [extraction.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/extraction.json).

### Development run hashes

- Saved result JSON: [results.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/results.json); SHA256 `45c5c921a2b9b153176c8c76050ab1382b7be595a6b78b9b0e6820d6601aa51e`.
- Canonical config SHA256: `0dc6bb3f17e4d01834720fbf39120bd4a8c0464219b28dee873b5249656d35b2`.
- Recorded source SHA256 values (full values remain in the linked run JSON):
  - [`__init__.py`](research_v2/__init__.py) — `463a6741912535596811ff0a8fc396d94b5b72f391be2a1a1980253e1c1ecdbf`
  - [`analysis.py`](research_v2/analysis.py) — `11fb41953a0a37c3dcdd31d903086cf3c11b59140d0439a70dcda8c1b52e12ff`
  - [`audit.py`](research_v2/audit.py) — `e5663ced44525834e91de2b96a333e197b9d01fd78201e2b4a0dc4a328ae51aa`
  - [`dataset_roles.py`](research_v2/dataset_roles.py) — `e377516123f1639eaf9df9729a61239fec0135375b713f8651375c0705b870a8`
  - [`evaluation.py`](research_v2/evaluation.py) — `0d33c002524443cecfe4d9771d531c0dea698348b9cf24f66a9498c32948654b`
  - [`experiments.py`](research_v2/experiments.py) — `dc3db563baca4fb3677c2bce8a5146668ba02d2a409eaccd5d6e1b092d7132c0`
  - [`features.py`](research_v2/features.py) — `defe98d3aff1ecf94bbae19dd55a7425681d2ff7052950c6c1d39750839fe873`
  - [`models.py`](research_v2/models.py) — `5cfe1fd3ef116ad9b5ca29fca5550e083b5c728db1e7fd597e1ab1956f977ee7`
  - [`preprocessing.py`](research_v2/preprocessing.py) — `80310dd4894f030c8bd09d9a97cbe3501eac2868164f0f6f0e312b94f7cc799a`
- Verified training-data file SHA256 values:
  - `images_sha256` — `741c988805d008ac6e4c904b69001ba184c24b2c540a4ef403f4c71b676cf757`
  - `labels_sha256` — `e474323ac02fc156161b0bbb1f8c9cfeb327a74bcd9f9680a8385269a24f566c`
- Frozen protocol SHA256: `1c64c6ca2952fd829f1d7826da1b919d234411c9e7dda4afa851cd8655cce690`.
- Split metadata: [split.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/split.json); SHA256 `089acca94467116429b66c5e287d07b0dafa172ba33ef3948309c4d64bf0f4f1`.

## Locked official-test results

The frozen V1 work had already used the official test and recorded errors. V2's official-test result is a locked acceptance check, not data historically unseen by this project; it was not used to choose features or thresholds.

### Inner selection used for the locked final

Final locked cap-ratio cut: **0.2**.

Selection record: `{"chosen": 0.2, "fit_n": 50000, "rule": "mean inner NB/BN G+Q accuracy; tie .20; same cut for all G rows", "scores": {"0.2": {"bn_accuracy": 0.8276, "mean_accuracy": 0.82575, "nb_accuracy": 0.8239}, "0.35": {"bn_accuracy": 0.8261, "mean_accuracy": 0.8243499999999999, "nb_accuracy": 0.8226}}, "train_indices_sha256": "d0b6d1887c0cdb5501c10a6cbe5e4bf90514a06acf2b92152e1d3fc1e9dcb26d", "validation_indices_sha256": "fe002a5311b67eb995cc92faf185df0cf6866918f18d732ca49774631f8917dc", "validation_n": 10000}`.

Candidate inner scores:

| Cut | NB accuracy | BN accuracy | Mean accuracy |
|---:|---:|---:|---:|
| 0.2 | 0.8239 | 0.8276 | 0.8257 |
| 0.35 | 0.8226 | 0.8261 | 0.8243 |

### Official-final G/Q feature availability

Valid and unmeasurable counts below come directly from the saved `extraction.json` `valid` and `unmeasurable` fields. The frozen legacy analysis formatter looks for `unavailable`, which the runner does not write; its empty value is not used here.

Source: [`extraction.json`](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/extraction.json); SHA256 `6f04370e30fd1e1c26618bdcea8ac8a4c8ecb0a89c021cd1848049d85d107aea`; denominator `10000`.

| Geometry cut | Feature | Valid | Unmeasurable (state 0) | Valid rate | Unmeasurable rate |
|---:|---|---:|---:|---:|---:|
| 0.2 | G | 6439 | 3561 | 64.3900% | 35.6100% |
| 0.2 | Q | 2686 | 7314 | 26.8600% | 73.1400% |
| 0.35 | G | 6439 | 3561 | 64.3900% | 35.6100% |
| 0.35 | Q | 2686 | 7314 | 26.8600% | 73.1400% |

### Final results and NPZ source artifacts

The saved truth/prediction arrays were hashed and their metrics were recomputed against the saved result JSON.

### Same-set differences

These are direct differences on the same locked official-test examples; the set is used once after all choices were frozen.

| Row | Model | Δ Accuracy vs same-model N1 | Δ Macro F1 vs same-model N1 |
|---|---|---:|---:|
| N0 | NB | 0.000000 | 0.000000 |
| N0 | BN | 0.000300 | 0.000294 |
| N1 | NB | 0.000000 | 0.000000 |
| N1 | BN | 0.000000 | 0.000000 |
| N1+G | NB | 0.000500 | 0.002065 |
| N1+G | BN | 0.004100 | 0.005462 |
| N1+Q | NB | 0.015900 | 0.017725 |
| N1+Q | BN | 0.013300 | 0.015193 |
| N1+G+Q | NB | 0.015600 | 0.018338 |
| N1+G+Q | BN | 0.016400 | 0.018851 |

| Row | Δ Accuracy (BN − NB) | Δ Macro F1 (BN − NB) |
|---|---:|---:|
| N0 | 0.003900 | 0.004293 |
| N1 | 0.003600 | 0.004000 |
| N1+G | 0.007200 | 0.007397 |
| N1+Q | 0.001000 | 0.001468 |
| N1+G+Q | 0.004400 | 0.004513 |

| Registered row | Model | n | Accuracy | Macro precision | Macro recall | Macro F1 | Fit s | Predict s | Prediction/CM source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| N0 | NB | 10000 | 0.8193 | 0.8201 | 0.8157 | 0.8156 | 0.0061 | 0.0042 | [N0__NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N0__NB.npz); SHA256 `d90b47161d96f1178b8e43c59fdbb53c14d3f5dbaff8e0ff232b8cae154f7fa9` |
| N0 | BN | 10000 | 0.8232 | 0.8251 | 0.8197 | 0.8199 | 0.0060 | 0.0051 | [N0__BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N0__BN.npz); SHA256 `26f7f89fa0d2b8bff46d0b0a804a9cdb543457c6cb7cb02a67cdcf96fe5609a4` |
| N1 | NB | 10000 | 0.8193 | 0.8201 | 0.8157 | 0.8156 | 0.0058 | 0.0042 | [N1__NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1__NB.npz); SHA256 `d90b47161d96f1178b8e43c59fdbb53c14d3f5dbaff8e0ff232b8cae154f7fa9` |
| N1 | BN | 10000 | 0.8229 | 0.8248 | 0.8194 | 0.8196 | 0.0061 | 0.0047 | [N1__BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1__BN.npz); SHA256 `62139f9bca8f5f8d4d7d343903ee41f05193d0cd6980f329b653ad9dc1cfc03e` |
| N1+G | NB | 10000 | 0.8198 | 0.8218 | 0.8168 | 0.8177 | 0.0065 | 0.0065 | [N1+G__NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G__NB.npz); SHA256 `a6065d61b843de45de7d95a61777561d8f3db7ce69124c66eb4b661c8941b327` |
| N1+G | BN | 10000 | 0.8270 | 0.8298 | 0.8241 | 0.8251 | 0.0083 | 0.0045 | [N1+G__BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G__BN.npz); SHA256 `656ec7b682a7433ea01fba503e30ff8ce602662c2677ec5e5809ff48df4378b7` |
| N1+Q | NB | 10000 | 0.8352 | 0.8358 | 0.8336 | 0.8333 | 0.0065 | 0.0046 | [N1+Q__NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+Q__NB.npz); SHA256 `e9cb50dbab2187575a8f054d3af2f307af25644c3e956a0e66d960a6fe941b92` |
| N1+Q | BN | 10000 | 0.8362 | 0.8379 | 0.8345 | 0.8348 | 0.0068 | 0.0049 | [N1+Q__BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+Q__BN.npz); SHA256 `bae7eb124789b1fe293c8329a53bbd844a51857414cddad1874bfec7b6dce317` |
| N1+G+Q | NB | 10000 | 0.8349 | 0.8378 | 0.8332 | 0.8339 | 0.0074 | 0.0050 | [N1+G+Q__NB.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G+Q__NB.npz); SHA256 `e45be5420ec25be73d7ef3c5317c5434a31cae1830428d68eed907c957dd546f` |
| N1+G+Q | BN | 10000 | 0.8393 | 0.8426 | 0.8375 | 0.8385 | 0.0074 | 0.0057 | [N1+G+Q__BN.npz](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G+Q__BN.npz); SHA256 `8aeba0e0eab0dd865aab0c7fb7b57d300854d4ceca21773001780c786110e687` |

### Pooled official-test confusion matrices and per-class metrics

<details><summary>N0 / NB: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 902 | 0 | 27 | 1 | 1 | 7 | 15 | 5 | 21 | 1 |
| 1 | 0 | 1065 | 5 | 33 | 0 | 29 | 0 | 3 | 0 | 0 |
| 2 | 4 | 12 | 732 | 85 | 9 | 78 | 67 | 15 | 29 | 1 |
| 3 | 1 | 59 | 48 | 756 | 27 | 25 | 3 | 70 | 8 | 13 |
| 4 | 0 | 0 | 20 | 35 | 877 | 2 | 2 | 9 | 3 | 34 |
| 5 | 6 | 143 | 54 | 96 | 20 | 491 | 7 | 65 | 6 | 4 |
| 6 | 9 | 14 | 96 | 3 | 1 | 17 | 815 | 0 | 3 | 0 |
| 7 | 0 | 25 | 0 | 29 | 75 | 14 | 0 | 869 | 0 | 16 |
| 8 | 7 | 1 | 19 | 9 | 14 | 10 | 26 | 1 | 850 | 37 |
| 9 | 7 | 5 | 1 | 17 | 71 | 3 | 0 | 53 | 16 | 836 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9637 | 0.9204 | 0.9415 |
| 1 | 1135 | 0.8044 | 0.9383 | 0.8662 |
| 2 | 1032 | 0.7305 | 0.7093 | 0.7198 |
| 3 | 1010 | 0.7105 | 0.7485 | 0.7290 |
| 4 | 982 | 0.8009 | 0.8931 | 0.8445 |
| 5 | 892 | 0.7263 | 0.5504 | 0.6263 |
| 6 | 958 | 0.8717 | 0.8507 | 0.8611 |
| 7 | 1028 | 0.7972 | 0.8453 | 0.8206 |
| 8 | 974 | 0.9081 | 0.8727 | 0.8901 |
| 9 | 1009 | 0.8875 | 0.8285 | 0.8570 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N0__NB.npz)

</details>

<details><summary>N0 / BN: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 898 | 0 | 28 | 1 | 3 | 8 | 18 | 4 | 19 | 1 |
| 1 | 0 | 1065 | 4 | 35 | 0 | 28 | 1 | 2 | 0 | 0 |
| 2 | 6 | 12 | 743 | 88 | 9 | 81 | 60 | 12 | 20 | 1 |
| 3 | 0 | 59 | 49 | 760 | 27 | 30 | 3 | 67 | 4 | 11 |
| 4 | 0 | 0 | 19 | 35 | 885 | 2 | 1 | 13 | 1 | 26 |
| 5 | 6 | 142 | 49 | 98 | 20 | 495 | 11 | 63 | 5 | 3 |
| 6 | 10 | 11 | 89 | 4 | 0 | 5 | 837 | 0 | 2 | 0 |
| 7 | 0 | 25 | 1 | 28 | 77 | 11 | 0 | 872 | 0 | 14 |
| 8 | 3 | 1 | 28 | 11 | 15 | 13 | 18 | 1 | 846 | 38 |
| 9 | 6 | 5 | 1 | 17 | 72 | 3 | 0 | 59 | 15 | 831 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9666 | 0.9163 | 0.9408 |
| 1 | 1135 | 0.8068 | 0.9383 | 0.8676 |
| 2 | 1032 | 0.7349 | 0.7200 | 0.7274 |
| 3 | 1010 | 0.7057 | 0.7525 | 0.7283 |
| 4 | 982 | 0.7987 | 0.9012 | 0.8469 |
| 5 | 892 | 0.7322 | 0.5549 | 0.6314 |
| 6 | 958 | 0.8820 | 0.8737 | 0.8778 |
| 7 | 1028 | 0.7978 | 0.8482 | 0.8223 |
| 8 | 974 | 0.9276 | 0.8686 | 0.8971 |
| 9 | 1009 | 0.8984 | 0.8236 | 0.8594 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N0__BN.npz)

</details>

<details><summary>N1 / NB: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 902 | 0 | 27 | 1 | 1 | 7 | 15 | 5 | 21 | 1 |
| 1 | 0 | 1065 | 5 | 33 | 0 | 29 | 0 | 3 | 0 | 0 |
| 2 | 4 | 12 | 732 | 85 | 9 | 78 | 67 | 15 | 29 | 1 |
| 3 | 1 | 59 | 48 | 756 | 27 | 25 | 3 | 70 | 8 | 13 |
| 4 | 0 | 0 | 20 | 35 | 877 | 2 | 2 | 9 | 3 | 34 |
| 5 | 6 | 143 | 54 | 96 | 20 | 491 | 7 | 65 | 6 | 4 |
| 6 | 9 | 14 | 96 | 3 | 1 | 17 | 815 | 0 | 3 | 0 |
| 7 | 0 | 25 | 0 | 29 | 75 | 14 | 0 | 869 | 0 | 16 |
| 8 | 7 | 1 | 19 | 9 | 14 | 10 | 26 | 1 | 850 | 37 |
| 9 | 7 | 5 | 1 | 17 | 71 | 3 | 0 | 53 | 16 | 836 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9637 | 0.9204 | 0.9415 |
| 1 | 1135 | 0.8044 | 0.9383 | 0.8662 |
| 2 | 1032 | 0.7305 | 0.7093 | 0.7198 |
| 3 | 1010 | 0.7105 | 0.7485 | 0.7290 |
| 4 | 982 | 0.8009 | 0.8931 | 0.8445 |
| 5 | 892 | 0.7263 | 0.5504 | 0.6263 |
| 6 | 958 | 0.8717 | 0.8507 | 0.8611 |
| 7 | 1028 | 0.7972 | 0.8453 | 0.8206 |
| 8 | 974 | 0.9081 | 0.8727 | 0.8901 |
| 9 | 1009 | 0.8875 | 0.8285 | 0.8570 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1__NB.npz)

</details>

<details><summary>N1 / BN: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 898 | 0 | 28 | 1 | 3 | 8 | 18 | 4 | 19 | 1 |
| 1 | 0 | 1065 | 4 | 35 | 0 | 28 | 1 | 2 | 0 | 0 |
| 2 | 6 | 12 | 743 | 88 | 9 | 81 | 60 | 12 | 20 | 1 |
| 3 | 0 | 59 | 49 | 758 | 27 | 30 | 3 | 69 | 4 | 11 |
| 4 | 0 | 0 | 19 | 35 | 885 | 2 | 1 | 13 | 1 | 26 |
| 5 | 6 | 142 | 49 | 98 | 20 | 495 | 11 | 63 | 5 | 3 |
| 6 | 10 | 11 | 89 | 4 | 0 | 5 | 837 | 0 | 2 | 0 |
| 7 | 0 | 25 | 1 | 28 | 77 | 11 | 0 | 872 | 0 | 14 |
| 8 | 3 | 1 | 29 | 11 | 15 | 13 | 18 | 1 | 845 | 38 |
| 9 | 6 | 5 | 1 | 17 | 72 | 3 | 0 | 59 | 15 | 831 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9666 | 0.9163 | 0.9408 |
| 1 | 1135 | 0.8068 | 0.9383 | 0.8676 |
| 2 | 1032 | 0.7342 | 0.7200 | 0.7270 |
| 3 | 1010 | 0.7051 | 0.7505 | 0.7271 |
| 4 | 982 | 0.7987 | 0.9012 | 0.8469 |
| 5 | 892 | 0.7322 | 0.5549 | 0.6314 |
| 6 | 958 | 0.8820 | 0.8737 | 0.8778 |
| 7 | 1028 | 0.7963 | 0.8482 | 0.8215 |
| 8 | 974 | 0.9276 | 0.8676 | 0.8966 |
| 9 | 1009 | 0.8984 | 0.8236 | 0.8594 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1__BN.npz)

</details>

<details><summary>N1+G / NB: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 883 | 0 | 31 | 2 | 2 | 20 | 15 | 5 | 21 | 1 |
| 1 | 0 | 1078 | 6 | 21 | 2 | 23 | 2 | 3 | 0 | 0 |
| 2 | 2 | 11 | 701 | 115 | 9 | 104 | 53 | 18 | 18 | 1 |
| 3 | 1 | 52 | 48 | 749 | 24 | 41 | 3 | 76 | 6 | 10 |
| 4 | 0 | 0 | 18 | 22 | 896 | 2 | 2 | 18 | 2 | 22 |
| 5 | 4 | 96 | 39 | 94 | 16 | 553 | 8 | 73 | 5 | 4 |
| 6 | 8 | 14 | 100 | 1 | 1 | 22 | 808 | 0 | 4 | 0 |
| 7 | 0 | 18 | 1 | 33 | 65 | 21 | 0 | 884 | 0 | 6 |
| 8 | 9 | 1 | 45 | 6 | 13 | 15 | 16 | 1 | 829 | 39 |
| 9 | 5 | 5 | 1 | 28 | 62 | 4 | 0 | 71 | 16 | 817 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9682 | 0.9010 | 0.9334 |
| 1 | 1135 | 0.8455 | 0.9498 | 0.8946 |
| 2 | 1032 | 0.7081 | 0.6793 | 0.6934 |
| 3 | 1010 | 0.6993 | 0.7416 | 0.7198 |
| 4 | 982 | 0.8220 | 0.9124 | 0.8649 |
| 5 | 892 | 0.6870 | 0.6200 | 0.6517 |
| 6 | 958 | 0.8908 | 0.8434 | 0.8665 |
| 7 | 1028 | 0.7694 | 0.8599 | 0.8121 |
| 8 | 974 | 0.9201 | 0.8511 | 0.8843 |
| 9 | 1009 | 0.9078 | 0.8097 | 0.8559 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G__NB.npz)

</details>

<details><summary>N1+G / BN: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 882 | 0 | 32 | 3 | 2 | 21 | 16 | 5 | 18 | 1 |
| 1 | 0 | 1079 | 5 | 22 | 3 | 22 | 2 | 2 | 0 | 0 |
| 2 | 5 | 11 | 746 | 90 | 8 | 95 | 47 | 18 | 11 | 1 |
| 3 | 1 | 52 | 44 | 758 | 22 | 37 | 3 | 79 | 5 | 9 |
| 4 | 0 | 0 | 18 | 21 | 901 | 2 | 2 | 17 | 3 | 18 |
| 5 | 3 | 96 | 42 | 95 | 16 | 558 | 10 | 64 | 5 | 3 |
| 6 | 9 | 13 | 85 | 2 | 0 | 9 | 838 | 0 | 2 | 0 |
| 7 | 0 | 19 | 1 | 33 | 77 | 17 | 0 | 876 | 0 | 5 |
| 8 | 7 | 1 | 54 | 6 | 16 | 15 | 14 | 2 | 819 | 40 |
| 9 | 5 | 5 | 1 | 29 | 64 | 4 | 0 | 72 | 16 | 813 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9671 | 0.9000 | 0.9323 |
| 1 | 1135 | 0.8456 | 0.9507 | 0.8951 |
| 2 | 1032 | 0.7257 | 0.7229 | 0.7243 |
| 3 | 1010 | 0.7158 | 0.7505 | 0.7327 |
| 4 | 982 | 0.8124 | 0.9175 | 0.8618 |
| 5 | 892 | 0.7154 | 0.6256 | 0.6675 |
| 6 | 958 | 0.8991 | 0.8747 | 0.8868 |
| 7 | 1028 | 0.7718 | 0.8521 | 0.8100 |
| 8 | 974 | 0.9317 | 0.8409 | 0.8840 |
| 9 | 1009 | 0.9135 | 0.8057 | 0.8562 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G__BN.npz)

</details>

<details><summary>N1+Q / NB: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 922 | 0 | 8 | 2 | 1 | 8 | 16 | 2 | 20 | 1 |
| 1 | 0 | 1071 | 5 | 39 | 0 | 19 | 0 | 1 | 0 | 0 |
| 2 | 4 | 2 | 681 | 92 | 9 | 140 | 65 | 4 | 34 | 1 |
| 3 | 1 | 49 | 39 | 766 | 31 | 31 | 1 | 70 | 9 | 13 |
| 4 | 0 | 0 | 20 | 36 | 883 | 2 | 2 | 2 | 3 | 34 |
| 5 | 4 | 45 | 45 | 118 | 21 | 620 | 7 | 21 | 6 | 5 |
| 6 | 11 | 14 | 54 | 3 | 1 | 8 | 864 | 0 | 3 | 0 |
| 7 | 0 | 24 | 0 | 45 | 84 | 9 | 0 | 849 | 0 | 17 |
| 8 | 7 | 1 | 20 | 10 | 14 | 5 | 25 | 1 | 854 | 37 |
| 9 | 7 | 7 | 1 | 19 | 75 | 11 | 0 | 31 | 16 | 842 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9644 | 0.9408 | 0.9525 |
| 1 | 1135 | 0.8829 | 0.9436 | 0.9123 |
| 2 | 1032 | 0.7801 | 0.6599 | 0.7150 |
| 3 | 1010 | 0.6779 | 0.7584 | 0.7159 |
| 4 | 982 | 0.7891 | 0.8992 | 0.8406 |
| 5 | 892 | 0.7268 | 0.6951 | 0.7106 |
| 6 | 958 | 0.8816 | 0.9019 | 0.8916 |
| 7 | 1028 | 0.8654 | 0.8259 | 0.8452 |
| 8 | 974 | 0.9037 | 0.8768 | 0.8900 |
| 9 | 1009 | 0.8863 | 0.8345 | 0.8596 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+Q__NB.npz)

</details>

<details><summary>N1+Q / BN: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 912 | 0 | 12 | 2 | 3 | 8 | 21 | 2 | 19 | 1 |
| 1 | 0 | 1072 | 4 | 40 | 0 | 17 | 1 | 1 | 0 | 0 |
| 2 | 5 | 2 | 696 | 99 | 9 | 137 | 58 | 3 | 22 | 1 |
| 3 | 0 | 49 | 41 | 774 | 27 | 31 | 1 | 68 | 4 | 15 |
| 4 | 0 | 0 | 19 | 37 | 888 | 1 | 1 | 2 | 1 | 33 |
| 5 | 4 | 44 | 47 | 120 | 23 | 616 | 8 | 21 | 6 | 3 |
| 6 | 12 | 10 | 60 | 4 | 0 | 5 | 864 | 0 | 3 | 0 |
| 7 | 0 | 24 | 1 | 44 | 82 | 8 | 0 | 851 | 0 | 18 |
| 8 | 3 | 1 | 28 | 14 | 15 | 7 | 17 | 1 | 850 | 38 |
| 9 | 6 | 7 | 1 | 20 | 75 | 11 | 0 | 35 | 15 | 839 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9682 | 0.9306 | 0.9490 |
| 1 | 1135 | 0.8867 | 0.9445 | 0.9147 |
| 2 | 1032 | 0.7657 | 0.6744 | 0.7172 |
| 3 | 1010 | 0.6707 | 0.7663 | 0.7153 |
| 4 | 982 | 0.7914 | 0.9043 | 0.8441 |
| 5 | 892 | 0.7325 | 0.6906 | 0.7109 |
| 6 | 958 | 0.8898 | 0.9019 | 0.8958 |
| 7 | 1028 | 0.8648 | 0.8278 | 0.8459 |
| 8 | 974 | 0.9239 | 0.8727 | 0.8976 |
| 9 | 1009 | 0.8850 | 0.8315 | 0.8574 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+Q__BN.npz)

</details>

<details><summary>N1+G+Q / NB: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 889 | 1 | 21 | 5 | 2 | 20 | 15 | 5 | 21 | 1 |
| 1 | 0 | 1075 | 6 | 31 | 4 | 15 | 2 | 2 | 0 | 0 |
| 2 | 0 | 4 | 697 | 124 | 10 | 122 | 51 | 5 | 18 | 1 |
| 3 | 1 | 43 | 39 | 772 | 31 | 32 | 2 | 73 | 7 | 10 |
| 4 | 0 | 0 | 18 | 23 | 911 | 1 | 2 | 1 | 2 | 24 |
| 5 | 4 | 52 | 40 | 104 | 18 | 634 | 7 | 23 | 6 | 4 |
| 6 | 8 | 17 | 62 | 1 | 1 | 10 | 855 | 0 | 4 | 0 |
| 7 | 0 | 22 | 1 | 47 | 82 | 10 | 0 | 859 | 0 | 7 |
| 8 | 8 | 1 | 46 | 8 | 13 | 8 | 17 | 0 | 834 | 39 |
| 9 | 5 | 8 | 1 | 36 | 69 | 10 | 0 | 40 | 17 | 823 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9716 | 0.9071 | 0.9383 |
| 1 | 1135 | 0.8790 | 0.9471 | 0.9118 |
| 2 | 1032 | 0.7487 | 0.6754 | 0.7101 |
| 3 | 1010 | 0.6707 | 0.7644 | 0.7145 |
| 4 | 982 | 0.7984 | 0.9277 | 0.8582 |
| 5 | 892 | 0.7355 | 0.7108 | 0.7229 |
| 6 | 958 | 0.8991 | 0.8925 | 0.8958 |
| 7 | 1028 | 0.8522 | 0.8356 | 0.8438 |
| 8 | 974 | 0.9175 | 0.8563 | 0.8858 |
| 9 | 1009 | 0.9054 | 0.8157 | 0.8582 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G+Q__NB.npz)

</details>

<details><summary>N1+G+Q / BN: locked official-test predictions; pooled confusion matrix and per-class metrics</summary>

Confusion matrix orientation: true labels are rows, predictions are columns.

| True \ Pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 886 | 1 | 18 | 8 | 2 | 22 | 21 | 3 | 18 | 1 |
| 1 | 0 | 1076 | 5 | 31 | 5 | 15 | 2 | 1 | 0 | 0 |
| 2 | 3 | 3 | 733 | 98 | 9 | 125 | 42 | 5 | 13 | 1 |
| 3 | 1 | 43 | 35 | 780 | 29 | 32 | 1 | 75 | 5 | 9 |
| 4 | 0 | 0 | 18 | 22 | 918 | 1 | 2 | 0 | 3 | 18 |
| 5 | 3 | 51 | 42 | 106 | 17 | 632 | 9 | 22 | 6 | 4 |
| 6 | 9 | 15 | 63 | 2 | 0 | 4 | 863 | 0 | 2 | 0 |
| 7 | 0 | 22 | 1 | 48 | 83 | 7 | 0 | 861 | 0 | 6 |
| 8 | 3 | 1 | 55 | 8 | 16 | 9 | 14 | 0 | 827 | 41 |
| 9 | 5 | 8 | 1 | 36 | 70 | 10 | 0 | 46 | 16 | 817 |

| Label | Support | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0 | 980 | 0.9736 | 0.9041 | 0.9376 |
| 1 | 1135 | 0.8820 | 0.9480 | 0.9138 |
| 2 | 1032 | 0.7549 | 0.7103 | 0.7319 |
| 3 | 1010 | 0.6848 | 0.7723 | 0.7259 |
| 4 | 982 | 0.7990 | 0.9348 | 0.8616 |
| 5 | 892 | 0.7375 | 0.7085 | 0.7227 |
| 6 | 958 | 0.9046 | 0.9008 | 0.9027 |
| 7 | 1028 | 0.8500 | 0.8375 | 0.8437 |
| 8 | 974 | 0.9292 | 0.8491 | 0.8873 |
| 9 | 1009 | 0.9108 | 0.8097 | 0.8573 |

Saved per-fold prediction arrays: [fold final](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/N1+G+Q__BN.npz)

</details>


### Runtime and hardware

Machine: `Windows-11-10.0.26200-SP0`; processor: `AMD64 Family 25 Model 116 Stepping 1, AuthenticAMD`; extraction batch size: `256`.

| Stage | Seconds |
|---|---:|
| N0_extraction_seconds | 2.933371 |
| features_0.2_seconds | 12.837934 |
| features_0.35_seconds | 12.399076 |
| normalization_seconds | 2.143490 |
| model fit mean ± population SD | 0.006693 ± 0.000759 |
| model prediction mean ± population SD | 0.004938 ± 0.000662 |

Extraction details: [extraction.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/extraction.json).

### Official-final run hashes

- Saved result JSON: [results.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/official_test/results.json); SHA256 `745fdd9e4e3f4be5c57aa5bb69a2fb044637a6f90e05480017d41e4a82ced4d0`.
- Canonical config SHA256: `8f23be5c95d45808e98a0322763e4d4bd719b312ec1d6738374e4edcb0790639`.
- Recorded source SHA256 values (full values remain in the linked run JSON):
  - [`__init__.py`](research_v2/__init__.py) — `463a6741912535596811ff0a8fc396d94b5b72f391be2a1a1980253e1c1ecdbf`
  - [`analysis.py`](research_v2/analysis.py) — `11fb41953a0a37c3dcdd31d903086cf3c11b59140d0439a70dcda8c1b52e12ff`
  - [`audit.py`](research_v2/audit.py) — `e5663ced44525834e91de2b96a333e197b9d01fd78201e2b4a0dc4a328ae51aa`
  - [`dataset_roles.py`](research_v2/dataset_roles.py) — `e377516123f1639eaf9df9729a61239fec0135375b713f8651375c0705b870a8`
  - [`evaluation.py`](research_v2/evaluation.py) — `0d33c002524443cecfe4d9771d531c0dea698348b9cf24f66a9498c32948654b`
  - [`experiments.py`](research_v2/experiments.py) — `dc3db563baca4fb3677c2bce8a5146668ba02d2a409eaccd5d6e1b092d7132c0`
  - [`features.py`](research_v2/features.py) — `defe98d3aff1ecf94bbae19dd55a7425681d2ff7052950c6c1d39750839fe873`
  - [`models.py`](research_v2/models.py) — `5cfe1fd3ef116ad9b5ca29fca5550e083b5c728db1e7fd597e1ab1956f977ee7`
  - [`preprocessing.py`](research_v2/preprocessing.py) — `80310dd4894f030c8bd09d9a97cbe3501eac2868164f0f6f0e312b94f7cc799a`
- Verified training-data file SHA256 values:
  - `images_sha256` — `741c988805d008ac6e4c904b69001ba184c24b2c540a4ef403f4c71b676cf757`
  - `labels_sha256` — `e474323ac02fc156161b0bbb1f8c9cfeb327a74bcd9f9680a8385269a24f566c`
- Frozen protocol SHA256: `1c64c6ca2952fd829f1d7826da1b919d234411c9e7dda4afa851cd8655cce690`.
- Split metadata: [split.json](runs/v2/teacher-dev-20261012T195738Z-f5e1a41b/split.json); SHA256 `089acca94467116429b66c5e287d07b0dafa172ba33ef3948309c4d64bf0f4f1`.

## Manual data roles and limits

- B0 is historical training data only. The last local snapshot contained about 55 samples; the user reported no active retraining, but the training history/provenance is incomplete. B0 is not a held-out score source.
- Future batches B1–B3 are rolling development observations. For each batch, the saved prediction must precede user labels, scoring, and promotion. They are not an untouched final set.
- B4 is the additional locked manual final. It remains unavailable for fitting, candidate selection, threshold changes, or post-error model changes until its locked evaluation is complete.
- No B1–B4 results are present in these teacher artifacts. Manual rolling results and B4 final are **pending real future collection**; no random B0 split, duplicate, augmentation, or toy fixture substitutes for them.
- Teacher-only versus teacher-plus-historical-manual training on the same B1–B4 batches is **pending**. The two domains are not combined into one score.
- The future batches from one writer support conclusions about that writer's later writing only, not unseen-writer generalization.

## Scope and unrun branches

- The executed registration contains N0, N1, N1+G, N1+Q and N1+G+Q, each with categorical NB and fixed SmallBN, alpha=1.
- The optional BN G→Q edge ablation and H* repair branch are **not run**. No result is implied for either branch.
- N1 reapplies a deterministic normalization to MNIST images that were already size-normalized and center-of-mass centered. N0/N1 is a preprocessing-module comparison; it does not by itself establish why a performance difference occurred.
- Manual UI images available to this project are already processed 28×28 images. A repeated transform cannot reconstruct the original 280×280 drawing surface.
- The six teacher folds are stratified, not writer-disjoint: the local training data has no dependable writer IDs for this split. No significance or stable-gain claim follows from six folds alone.
- G/Q state rates and measured results only describe these saved artifacts. Toy fixtures verify definitions and determinism; they are not model accuracy evidence. Claims about 1/7 or 3/5 separability require the real held-out results and remain unsupported if those results do not support them.

## Interpretation

The registered rows isolate preprocessing, feature additions, and the two specified graphical structures by sharing the saved folds and label supports. Any measured differences are specific to these data and protocols. Grouped permutation describes prediction dependence after feature groups are disrupted; it is not causal importance. UI log-score margins, if later reported, are local explanations and do not replace the global permutation summary.

## Method references

These references provide dataset, feature, and evaluation context only. They do not establish performance for this V2 feature combination.

- MNIST authors' database description documents the 60,000/10,000 split and the original 20×20 aspect-preserving normalization and center-of-mass placement: [LeCun, Cortes & Burges, MNIST database](https://yann.lecun.org/exdb/mnist/).
- A handwritten-digit benchmark survey compares feature extraction and classification methods on established digit datasets; its systems and results are not this implementation: [Liu et al. (2003)](https://doi.org/10.1016/S0031-3203(03)00085-2).
- A prior offline digit recognizer derives skeletons and structural graphs before classification: [Behnke, Pfister & Rojas (1997)](https://www.inf.fu-berlin.de/inst/ag-ki/rojas_home/documents/1997/Recognition_of_Handwritten_Digits.pdf).
- Stroke tracing work describes direction and length based structural matching in its own handprinted-digit system: [Parker (1995)](https://doi.org/10.1109/ANZIIS.1995.705716).
- HOG develops local gradient-orientation histograms for pedestrian detection; it is a method reference, not evidence of a digit-recognition gain: [Dalal & Triggs (2005)](https://www.cs.cmu.edu/~efros/courses/LBMV07/Papers/dalal-cvpr-05.pdf).
- Out-of-sample evaluation background: [Tashman (2000)](https://doi.org/10.1016/S0169-2070(00)00065-0).
- Sequential predictive evaluation background: [Dawid (1984), “The Prequential Approach”](https://academic.oup.com/jrsssa/article/147/2/278/7106293) and [Gama et al. (2009)](https://doi.org/10.1145/1557019.1557060).
- Rolling-origin evaluation is described for time-series forecasting, which is a methodological analogy rather than a digit-recognition result: [Hyndman & Athanasopoulos, time-series cross-validation](https://otexts.com/fpptr/tscv.html).
