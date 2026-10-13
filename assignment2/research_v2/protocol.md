# V2 frozen protocol

Implementation protocol locked before any outer-fold or official-test scoring.
Alpha is 1. Labels are 0–9. Seed is 2026. No accuracy gain is presumed.

N uses explicit white-ink polarity (black-ink is an explicit alternative input
contract), uint8 output, Pillow bilinear interpolation and half-up dimension
rounding. The cleaned >64 foreground defines the measurement bbox. The crop
is expanded to include all nonzero grayscale ink when needed: filtering small
components is never permission to delete other image pixels. Longest side is
20, and integer mass-centroid translation targets (13.5,13.5), clamped to keep
the entire resized rectangle on the 28 by 28 canvas. Expansion and clamping
are recorded. No deskew, closing, opening or nonuniform scaling is applied.

G/Q use Zhang skeletonization on the area>=3, eight-connected >64 mask.
Coordinates are (y,x), sorted lexicographically. Eight-neighbor graph diagonals
are suppressed when an orthogonal intermediate pixel exists. Edge lengths
are 1 or sqrt(2). Components are sorted by descending total edge length, then
minimum coordinate. The main path maximizes endpoint-pair shortest distance;
ties use endpoint-pair lexicographic order and lexicographically smallest full
shortest path. Floating distance/PCA orientation tie comparisons use a fixed
1e-12 numerical tolerance. Its smaller (y,x) endpoint is first. This is a static canonical
direction, never evidence of actual pen order.

PCA tangents use nine uniform arc-length samples in a local window. Principal
axes follow the local forward chord; tiny variance (<1e-8), eigenvalue ratio
<2, or ambiguous orientation produces insufficient evidence. Q requires one
component, two endpoints, no branch or cycle, and arc length >=8. Tangents at
t=.2,.5,.8 use half-width .10. Signed angle differences wrap to [-180,180),
with x right/y down so positive means clockwise. abs(angle)<=15 degrees is
weak. Q1: both weak; Q2: only positive strong turns; Q3: only negative strong
turns; Q4: both signs strong; Q0: unreliable, closed or multi-branch.

G uses path t=[0,.25] as cap (9 samples) and [.25,1] as body (25 samples).
Cap ratio is its horizontal extent divided by max(1,clean bbox height).
Arc evidence has priority: cap tangents at .05,.125,.20 with half-width .04,
same-sign turns, at least one magnitude >20 degrees, sum magnitude >=40.
Otherwise G1 requires ratio<cut, cap angle to horizontal strictly between
20 and 70 degrees and body angle to vertical <=20. G2 requires ratio>=cut,
cap angle to horizontal <=20, body angle to vertical >20 and undirected axis
separation >=20. G3 is an arc cap; G4 other/mixed; G0 insufficient evidence.
Only cap ratio cut .20 or .35 is an inner-selection candidate. All other
constants above are locked geometry definitions, not a parameter search.

Each outer training partition uses a deterministic stratified inner holdout
of 10,000 (remaining 40,000 inner train). Select the cap cut by the mean of
categorical NB and fixed BN accuracy on G+Q in this inner holdout; ties select
.20. The same selected cut is shared by G-only and G+Q and both architectures.
There is no outer-score teacher gate and no manual-score gate. Outer scores
are development summaries. For final fitting, select once on the full
60,000 train using its deterministic 50,000/10,000 inner split. Freeze all
five rows and both architectures before one unified official-test evaluation.
N0 is a new-run reference using the frozen ten-feature extractor on the old
raw input path, with the same V2 estimators, prior, alpha and indices.

Required rows: N0, N1, N1+G, N1+Q, N1+G+Q; each has categorical NB and fixed
SmallBN. Optional G->Q and H* are not run in this execution. H* has no approved
tangent tolerance here and no result is implied. No Bernoulli row is selected.

B0 is historical training only, with user-reported no active retraining and
missing training history. Future B1–B3 predict/score before promotion; B4 is
locked final. No absent batch is replaced by a synthetic or randomly split B0
batch. Teacher and manual domains remain separate. The official test was used
historically by frozen v1; V2 final is locked acceptance, not historically
unseen blind data. Internal folds have no writer IDs and are only stratified.
