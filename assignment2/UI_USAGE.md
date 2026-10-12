# Optional drawing UI

On Windows, double-click `launch_ui.cmd` to start the UI. It changes to its
own directory and uses the verified course interpreter at
`C:\Users\21895\miniconda3\python.exe`; failures remain visible in the command
window and pause with a message. This environment's PATH `python` is Python
3.6.2rc1, which cannot load the UI source, so do not launch it with bare
`python` or `pythonw`.

You can also run it directly from the repository root with the course Python:

```powershell
& 'C:\Users\21895\miniconda3\python.exe' -B .\assignment2\ui.py
```

The launcher remains portable within the checkout after the repository moves.

To use a different MNIST directory, pass its path explicitly:

```powershell
& 'C:\Users\21895\miniconda3\python.exe' -B .\assignment2\ui.py --data-dir 'F:\path\to\mnist'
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
