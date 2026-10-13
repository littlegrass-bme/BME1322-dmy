# Optional drawing UI

From the repository root in PowerShell, launch the UI with the verified course
Python:

    Set-Location .\assignment2
    .\launch_ui.cmd

The window opens before loading starts. It remains fixed-size (1040×700 when
the display permits, with a 900×620 minimum), with P-B, P-C, and BN predictions
alongside the five V2 rows (N0, N1, N1+G, N1+Q, and N1+G+Q). The first tab keeps
the ten V2 NB/BN predictions visible. Legacy class posteriors and the BN local
CPT explanation are in the details tab. Posterior values are not calibrated
confidence; CPT contributions are local model factors, not causal or global
feature importance.

At startup, the selected protocol is teacher-only. The UI reads the official
training IDX files only, loads the numeric models from the reviewed final lock,
and fits the three frozen legacy models in a background worker. It does not
open official test data. Missing or changed lock, cache, source, or model
artifacts are shown as a loading error; the UI does not substitute another
model. A running older window does not hot-reload these changes; launch the UI
again when you want the updated version.

Draw a digit on the black canvas. The existing canvas-to-28×28 conversion is
shared by legacy and V2 predictions and by saved images; V2 applies its frozen
N transform once after that boundary. Enter the digit you actually observed
in the explicit true-label field. The prediction never fills this field.

“Save unassigned” records that true label locally with role `unassigned`.
Saving does not fit or promote a sample. New samples are not added to the
historical B0 snapshot by rescanning the CSV. B0 is the one-time historical
manifest snapshot; its session and prior training history remain unknown.

For a future batch, choose the actual B1–B4 and enter its real session ID. Load
both `teacher-only` and `teacher+history` for that same batch. History fitting
uses the fixed B0 manifest and previously promoted batches only, through the
role-safe loader with a strict training cutoff. Validation, locked-final,
current-batch, future, unassigned, or unknown-role samples are not fit inputs.

Use “Queue batch” to record the sample and explicit user label as pending. Then
“Archive both protocols’ predictions” stores all 20 model predictions without
passing labels to prediction. Review the labels and select “Review labels and
score” to score both protocols. Only after both protocol archives are complete
and scored can B1–B3 be promoted for later history fitting. B4 remains
locked-final and cannot be promoted. Missing batch/session information keeps
the sample unassigned; the UI does not invent it.

All manual images, labels, role manifests, and lifecycle archives stay in the
local ignored `assignment2/manual/` directory. The UI is separate from the
frozen course source and published experiment results. Tkinter and pinned
packages are provided by the course Python environment.
