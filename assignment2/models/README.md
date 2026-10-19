# 模型实现与参数

`fixed12_bn.py` 实现课程入口使用的无门控十二特征网络，由根目录的 `bayes_net.py` 调用。

## 界面模型

`latest12-gated-v1/` is the fixed 12-feature CPT model loaded by the drawing UI. The compressed model archive is about 17 KB; `manifest.json` records its SHA-256, feature schema, source hashes, training-cache hashes, and the declared gate rules. The weights are copied unchanged from the local `assignment2/runs/ui/latest12-gated-v1/` archive.

The model uses the fixed feature order `A, V, L, K, Ru, Rl, H, BU, BL, DU, DL, MX` and the original candidate dependencies `H → Ru` and `BU → BL`. It shares the CPT row for `Ru` when `H=1` (one upper hole), and for `BL` when `BU=3` (the upper concavity opens downward). It was fitted with Laplace alpha 1 on the 60,000 MNIST training rows.

The reported development accuracy in the manifest is 91.1833% from exploratory, train-only six-fold development. It is not an independent test result and does not change the model's Bonus research status or the course-adoption question.

The model weights and manifest are included in the repository. The MNIST training images and labels, feature caches, and research run outputs are not packaged.

Start the UI directly with Python 3.11 or newer from the repository root:

```powershell
python assignment2/ui/main.py
# or
python -m assignment2.ui
```

The UI lives in `assignment2/ui/`. Loading the bundled archive requires no local `runs/` directory or raw MNIST data. Rebuilding is optional; provide the separate local training inputs mentioned above and choose a fresh output directory:

```powershell
python -m assignment2.ui.model --build --root . `
  --data-dir 'F:\大学\大三上\人工智能\hw2\assignment2-data\mnist' `
  --development assignment2/runs/v2/teacher-dev-20261012T195738Z-f5e1a41b `
  --initial assignment2/runs/v3/feature-study-20261013 `
  --output assignment2/runs/ui/latest12-gated-v1-rebuilt
```

`--data-dir` must point to the external MNIST directory containing its manifest and IDX files. If omitted, the builder uses `MNIST_DATA_DIR`; it reports an explicit error when neither is set. Raw data stays outside this repository.

The builder refuses to overwrite existing archives. Loading the bundled model needs only the checked-in archive and the feature/model source files; it does not read the training data, feature caches, manual samples, or test IDX files.

The manifest records a source compatibility review after the course API moved to an ungated fixed-12 classifier. The UI continues to use the same gated archive, version and input transform. The review confirmed bitwise equality of the 60,000×12 training states, reconstructed gated CPT arrays and 60,000×10 joint scores, plus all preprocessing, feature, gate, score and probability outputs for 36 fixed synthetic drawings. Only the two changed source checksums were refreshed after these checks; all source and archive checks remain enforced. The model archive SHA-256 remains `a48880565eb6af371d7b9496be8b39f3767585bb89424e32d73210896e8c39be`.
