# Assignment 2 — V2 iteration diagnostics

These diagnostics reuse saved teacher outer-fold predictions and the saved one-time final evaluation. No new teacher six-fold run, official-test inference, threshold search, or model tuning was performed. The final-test block is descriptive only.

Development artifact: `teacher-dev-20261012T195738Z-f5e1a41b`; stage: six-fold non-nested outer validation; rows share the locked inner-selected cut within each fold.
Saved `results.json` SHA256: `45c5c921a2b9b153176c8c76050ab1382b7be595a6b78b9b0e6820d6601aa51e`. Locked V2 source hashes and config SHA are recorded in `diagnostics.json`.
Aggregate generation source SHA256: `95e1229ab8a546761f513b096b8273550105e32edf29c746591fb3c5ec501480`; post-run report rendering source SHA256: `c99f224bb259bed09ead5419c6ac0ee29b4bc0418f519af083d3fcfc8903f3be`. UI source SHA256: `4d69e3bbb200ef9d8581fa24a9269fa58d8210869b6f90305ed5d5c4b17caef3`.

## Saved outer-validation model aggregates

Accuracy / 10-class macro-F1. Missing-class macro values are NA; observed-class macro is retained separately in the JSON.

| Feature row | NB | BN | BN−NB paired net corrections (BN) |
|---|---:|---:|---:|
| N0 | 81.35% / 80.92% | 81.79% / 81.39% | +268 |
| N1 | 81.35% / 80.92% | 81.79% / 81.39% | +268 |
| N1+G | 81.98% / 81.75% | 82.35% / 82.13% | +219 |
| N1+Q | 82.62% / 82.36% | 82.93% / 82.71% | +185 |
| N1+G+Q | 82.86% / 82.70% | 83.22% / 83.08% | +217 |

The paired count is a prediction transition summary on the same saved outer cases; it is not causal evidence. The full per-class support, precision, recall, F1, confusion matrices, directional 1↔7/3↔5 errors, and paired correction/regression counts are in the aggregate JSON.
On these outer predictions, BN's 3→5 errors were 201 for N0, 166 for N1+Q, and 204 for N1+G+Q; 5→3 errors were 680, 822, and 746, respectively. Q shifts the two directions differently; the aggregate gain is not uniform error reduction.
For the GQ row, the paired BN-vs-NB transition count is 709 corrected errors and 492 new errors on the same outer samples.

N0 and N1 had identical ten-state vectors on 59992/60000 saved outer samples; changed-column counts are reported per feature. This does not establish a controlled benefit of N.
On the 60,000 saved outer samples, G was measurable for 38294/60000 (63.82%); Q was measurable for 15230/60000 (25.38%). G/Q state 0 means unmeasurable under the locked extractor. H=0 is a valid no-hole feature proxy value, not missingness and not a human-labeled openness target.

## Manual aggregate diagnostics

The fixed B0 snapshot contains 55 user-labeled train-role samples; its provenance sidecar and safe role-filtered decode validated. Class support is aggregated only. No validation/current/future/locked-final/unknown roles were decoded for fitting.
B0 class support (aggregate): 0:9, 1:4, 2:6, 3:1, 4:5, 5:5, 6:3, 7:11, 8:5, 9:6.
Teacher-only B0 metrics describe the frozen teacher on this historical pool, not a future-user holdout. Teacher+history B0 metrics are training resubstitution because those same B0 samples were fit. No B1–B4 rows exist; no generalization or user-accuracy claim is made.
Current user-labelled unassigned rows available for exploratory prediction: 0; these are never fitted or promoted by this diagnostic.
B0 is the historical first-user pool already present during development, not an independent future-user validation set. Teacher-only did not fit those 55 labels; teacher+history fit exactly those 55 through the role-safe loader, so its B0 scores are resubstitution. The two protocols happened to return the same aggregate metrics here; that does not establish no effect or future benefit.
The two denominators are different: saved teacher development below used 60,000 outer predictions, while each B0 row uses 55 historical user-labeled samples. Do not compare these as a generalization estimate. On B0, legacy BN scored 40/55 (72.73%) while N1+G+Q BN scored 35/55 (63.64%); this small seen-domain result does not support replacing the legacy BN or tuning weights on B0.

| Protocol | Model row | Correct / n | B0 accuracy / macro-F1 |
|---|---|---:|---:|
| teacher-only | P-B | 22 / 55 | 40.00% / 39.31% |
| teacher-only | P-C | 18 / 55 | 32.73% / 32.79% |
| teacher-only | legacy_BN | 40 / 55 | 72.73% / 68.08% |
| teacher-only | N0__NB | 38 / 55 | 69.09% / 64.22% |
| teacher-only | N0__BN | 40 / 55 | 72.73% / 68.08% |
| teacher-only | N1__NB | 38 / 55 | 69.09% / 64.22% |
| teacher-only | N1__BN | 40 / 55 | 72.73% / 68.08% |
| teacher-only | N1+G__NB | 36 / 55 | 65.45% / 59.40% |
| teacher-only | N1+G__BN | 38 / 55 | 69.09% / 65.11% |
| teacher-only | N1+Q__NB | 38 / 55 | 69.09% / 63.27% |
| teacher-only | N1+Q__BN | 38 / 55 | 69.09% / 63.21% |
| teacher-only | N1+G+Q__NB | 34 / 55 | 61.82% / 58.04% |
| teacher-only | N1+G+Q__BN | 35 / 55 | 63.64% / 60.99% |
| teacher+history | P-B | 22 / 55 | 40.00% / 39.31% |
| teacher+history | P-C | 18 / 55 | 32.73% / 32.79% |
| teacher+history | legacy_BN | 40 / 55 | 72.73% / 68.08% |
| teacher+history | N0__NB | 38 / 55 | 69.09% / 64.22% |
| teacher+history | N0__BN | 40 / 55 | 72.73% / 68.08% |
| teacher+history | N1__NB | 38 / 55 | 69.09% / 64.22% |
| teacher+history | N1__BN | 40 / 55 | 72.73% / 68.08% |
| teacher+history | N1+G__NB | 36 / 55 | 65.45% / 59.40% |
| teacher+history | N1+G__BN | 38 / 55 | 69.09% / 65.11% |
| teacher+history | N1+Q__NB | 38 / 55 | 69.09% / 63.27% |
| teacher+history | N1+Q__BN | 38 / 55 | 69.09% / 63.21% |
| teacher+history | N1+G+Q__NB | 34 / 55 | 61.82% / 58.04% |
| teacher+history | N1+G+Q__BN | 35 / 55 | 63.64% / 60.99% |
For B0, G state 0 (unmeasurable) occurred in 21/55 cases; Q state 0 occurred in 44/55. H=0 is a valid no-hole proxy state, not missingness or a human opening annotation.
Selected B0 class details (small supports, especially digit 3): 0: support 9, legacy BN F1 87.5%, GQ BN F1 61.5%, 1: support 4, legacy BN F1 33.3%, GQ BN F1 33.3%, 3: support 1, legacy BN F1 0.0%, GQ BN F1 0.0%, 5: support 5, legacy BN F1 33.3%, GQ BN F1 28.6%, 7: support 11, legacy BN F1 90.0%, GQ BN F1 76.2%. For both legacy BN and GQ BN, the 1→7 and 7→1 counts were 0/0 and 0/0; the 3→5/5→3 counts were 0/4 and 0/4. Each predicted digit 3 eleven times, while only one B0 true label was 3 (F1=0); this pool does not reproduce a 1/7 swap pattern.
The local aggregate JSON contains all fixed-label per-class metrics, G/Q state counts, and confusion matrices; no manual row, label, image, or hash is included.
The UI bug was in load_and_fit_models: it pre-extracted ten features before calling BayesNetClassifier.fit, which itself extracts from raw 784-pixel inputs. The fix passes raw 784-pixel arrays through the safe role fitter into the course classifiers; BN prediction and posterior paths already used raw pixels. A real-class regression covers safe-history fit plus UI prediction/posterior shape; locked V2 algorithms and saved predictions were not changed.

## Measured local runtime

Teacher-only UI bundle initialization over 60,000 official train samples measured 3 cold rounds: p50 31.471s, p95 32.037s (mean 31.605s). This includes train IDX load, legacy model fits, locked V2 restore, and cache/lock checks, but no manual data. One teacher+history initialization took 33.694s, with B0 selected only through the role-safe loader.
Warm inference used 80 stratified official train samples (8 per class; seed 2026) × 3 repeats. This is latency sampling only; every model bundle was fitted on all 60,000 train samples. The direct all-13 path uses the same legacy predict and V2 feature adapter as the UI; the hidden Tk path additionally measures drawing preparation, posterior/factor work, and widget updates. BN predict includes its own ten-feature extraction, so the standalone extraction microbenchmark is not added a second time to the wall-clock total.
Measured hidden Tk recognize/update p50/p95 was 17.64/22.04 ms over 80 train-only inputs. The 80-input all-13 direct scoring path p50/p95 was 6.95/9.23 ms. No course latency threshold is specified; measured timings alone do not justify deleting a feature or model.
Local aggregate artifact: `F:/大学/大三上/人工智能/BME1322-dmy/assignment2/runs/v2/diagnostics-20261013T055606Z/diagnostics.json` (ignored local run output). The recorded command used `python -B -m assignment2.research_v2.reporting.diagnostics` with the development run, saved once-final results, manual directory, 8 samples/class, 3 repeats, and seed 2026.

Recorded PowerShell invocation:

```powershell
& 'C:\Users\21895\miniconda3\python.exe' -B -m assignment2.research_v2.reporting.diagnostics --root 'F:\大学\大三上\人工智能\BME1322-dmy' --development-run 'F:\大学\大三上\人工智能\BME1322-dmy\assignment2\runs\v2\teacher-dev-20261012T195738Z-f5e1a41b\results.json' --final-run 'F:\大学\大三上\人工智能\BME1322-dmy\assignment2\runs\v2\teacher-dev-20261012T195738Z-f5e1a41b\official_test\results.json' --manual-dir 'F:\大学\大三上\人工智能\BME1322-dmy\assignment2\manual' --per-class-benchmark 8 --repeats 3 --seed 2026
```

To regenerate only this Markdown report from the saved aggregate JSON (without fitting or predicting):

```powershell
& 'C:\Users\21895\miniconda3\python.exe' -B -m assignment2.research_v2.reporting.diagnostics --render-saved-json 'F:\大学\大三上\人工智能\BME1322-dmy\assignment2\runs\v2\diagnostics-20261013T055606Z\diagnostics.json'
```

This report was regenerated from the saved aggregate diagnostics JSON only. No model fit, prediction, train/test/manual loader, or benchmark ran during report rendering.

## Previously locked once-only official-final results

These saved results are disclosed descriptively after all choices were locked. They were not rerun, used to select models/features/cuts, or used for optimization.

| Feature row | NB accuracy / macro-F1 | BN accuracy / macro-F1 |
|---|---:|---:|
| N0 | 81.93% / 81.56% | 82.32% / 81.99% |
| N1 | 81.93% / 81.56% | 82.29% / 81.96% |
| N1+G | 81.98% / 81.77% | 82.70% / 82.51% |
| N1+Q | 83.52% / 83.33% | 83.62% / 83.48% |
| N1+G+Q | 83.49% / 83.39% | 83.93% / 83.85% |

## Data handling and limitations

No per-sample manual label, image, image hash, or prediction is written to this report or the diagnostics JSON. Manual image bytes are decoded only inside this local process after role metadata filtering and hash/shape checks; the output contains aggregates only. Diagnostics are written to an ignored `runs/v2/diagnostics-*` directory and are not part of the published repository.

The saved six-fold development analysis is non-nested; the outer winner is a model-selection summary, not an unbiased estimate. Q availability and class-conditioned state counts describe the extractor and do not show that it learned human notions such as curvedness. No new study/validation experiment, threshold search, or optimization was run. Transient fits were used only to measure the actual teacher-only/history UI initialization and B0 protocol behavior; the locked numeric archive and saved predictions were unchanged.
