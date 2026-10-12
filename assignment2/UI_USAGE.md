# Optional drawing UI

Run the optional UI from any working directory with the course Python:

```powershell
C:\Users\21895\miniconda3\python.exe -B F:\大学\大三上\人工智能\hw2\assignment2\ui.py
```

To use a different MNIST directory, pass its path explicitly:

```powershell
C:\Users\21895\miniconda3\python.exe -B F:\大学\大三上\人工智能\hw2\assignment2\ui.py --data-dir F:\path\to\mnist
```

The directory must contain the course `manifest.json`, `mnist_loader.py`, and
the four original MNIST gzip files. With no `--data-dir`, the UI resolves the
course data directory relative to this project. At startup it reads the
official 60,000-image training split, reconstructs the canonical order from
the seed-2026 fit/validation indices, and fits P-B, P-C, and BN with alpha 1.0
in a background thread. The window remains responsive during loading. The UI
does not load the official test split or write model/cache files. If loading or
fitting fails, the status line shows the error and recognition stays disabled.

Draw with the mouse on the black canvas. White strokes are mirrored into a
Pillow grayscale image as they are drawn; no screen capture or Canvas
PostScript conversion is used. Recognition crops the nonzero bounding box,
preserves its aspect ratio while fitting the longest side to 20 pixels, uses
LANCZOS resizing, and centers the result on a black 28×28 image. The classifier
receives raw uint8 pixels in a `(1, 784)` matrix. Blank drawings are rejected.

Choose P-B (Bernoulli pixels), P-C (four-level categorical pixels), or BN.
For BN, the UI displays the fixed A,V,L,K,Ru,Rl,H,C,E,J feature states with
their meanings. For example, H state 4 means at least two holes; it does not
mean exactly four holes. The listed probabilities are normalized model
posteriors and are not calibrated confidence estimates. This UI is an optional
interactive demonstration and is separate from the frozen validation and
final-test experiment workflow.

Install the pinned Python packages from `requirements.txt`. Tkinter must be
available in the Python installation; it is a system component rather than a
pip dependency.
