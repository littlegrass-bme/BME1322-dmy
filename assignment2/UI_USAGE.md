# Optional drawing UI

From the repository root in PowerShell, change to the assignment2 directory
and run its launcher:

    Set-Location .\assignment2
    .\launch_ui.cmd

The launcher selects the verified course Python. Avoid bare python or
pythonw on this machine because PATH resolves to Python 3.6.2rc1, which
cannot load this source. The window is fixed-size and shows P-B, P-C, and BN
predictions and posterior probabilities together.

At startup, the UI loads only the official 60,000-image training split and
fits the three frozen models with alpha 1.0 in a background thread. Any saved
manual samples are appended to those training arrays; official test data is
never loaded. The count line distinguishes official samples, saved manual
samples, and manual samples included in the currently fitted models.

Draw a digit on the black canvas. Recognition normalizes the Pillow-backed
grayscale drawing to raw uint8 shape (1, 784), then predicts with all three
models. The probabilities are normalized model posteriors, not calibrated
confidence. The BN table shows the fixed ten feature states and the local CPT
log-factor contributions for its top class versus the runner-up. These are
model-factor contributions, not causal or global feature importance.

To add a training example, enter its true digit label from 0 to 9 and select
“Save labeled sample.” The UI saves the normalized image and that explicit
label under assignment2/manual/; it never turns a prediction into a label.
New samples do not update fitted models immediately. Select “Retrain with
manual” to fit all three models again, or restart the UI to include saved
samples automatically. Identical image/label pairs are deduplicated; assigning
a different label to an already saved image is rejected.

The manual directory is local and ignored by Git. The UI is optional and
separate from the frozen six-configuration experiment and its published
results. Tkinter is provided by the Python installation; install pinned
packages from assignment2/requirements.txt.
