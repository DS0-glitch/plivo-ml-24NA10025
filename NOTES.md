# NOTES.md

**Signal used.** Purely prosodic, all computed causally from `x[0:pause_start]`:
(1) energy level/slope into the pause, relative to the turn's own median
(loudness-invariant); (2) F0 level and slope over the last voiced run,
z-scored against the speaker's own pitch so far (falling pitch → EOT,
flat/rising → continuation, a classic cue); (3) final-voiced-run duration
vs. the turn's average voiced-run duration (final-syllable lengthening);
(4) turn-so-far context: elapsed time, pause index, and the durations of
*earlier, already-resolved* pauses in the same turn (legitimately past
information — no audio-after-pause_start or label leakage, see
`data_utils.py` docstring); (5) a local voicing-rate feature — voiced-run rate in the final 0.7s before
the pause vs. the turn's running-average rate, added after the initial
submission (RUNLOG.md #8) for a small, real, cross-validated AUC gain.
Built on the hypothesis that speakers slow down right before a true
completion — but worth being honest that the *fitted* coefficient sign
runs the other way (higher local-vs-turn rate → more EOT-leaning), so
whatever it's actually capturing in this data isn't the phrase-final
deceleration story I started with, possibly a burst of short voiced
fragments right at the edge of silence instead. It helps on honest
cross-validation regardless, but I'd want more data before trusting the
mechanism, not just the number.

**A negative result worth keeping.** Tried giving the pooled model an
explicit `is_hindi` flag, on the theory that English and Hindi hold-pauses
have different duration distributions (English: mean 0.62s; Hindi: mean
0.38s) so a shared model needs to know which corpus it's scoring. On honest
GroupKFold-by-turn evaluation this made English's delay *worse* (1396→1420
ms) and Hindi's AUC *worse* (0.639→0.634) versus not having it — reverted,
not shipped. Worth stating plainly: a feature that's theoretically
well-motivated doesn't always survive contact with cross-validation on 100
turns/language, and shipping it anyway because the story sounded good would
have been the wrong call.

**Where it still fails.** AUC sits around 0.60–0.70, well above chance but
far from separable. On Hindi specifically, the model ranks pauses
correctly on average but the eot/hold probability distributions overlap
enough (means ~0.56 vs ~0.49 in one check) that the score.py sweep can't
find any (threshold, delay) pair better than the fixed ~850 ms silence
timeout at the 5% cutoff budget. Digging into why: Hindi's 95th-percentile
hold-pause duration is 0.8s, right where the scorer's chosen delay sits —
meaning a plain silence timer already clears the 5%-cutoff budget for most
of the corpus, and beating it requires correctly suppressing `p_eot`
specifically on the small number of unusually long hold pauses, a much
smaller-sample, harder problem than the aggregate AUC suggests. This is
real, measurable ranking signal (confirmed via cross-validation, and one
added feature — local rate deceleration — gave a small genuine gain
elsewhere) that isn't yet decisive enough on Hindi specifically to change
the deployed policy. Likely
causes: only 100 turns/language is very little training data for 16
features; hesitation-y "um/filler" pauses that sound acoustically like
trail-offs but aren't; and no lexical/ASR signal at all (disallowed by the
rules), which is normally the single strongest EOT cue ("...and that's
it." vs "...and that's uh").

**What I'd do with one more day.** (1) Get more training turns — 100/lang
is the binding constraint, not the feature set. (2) Add a lightweight
"disfluency" detector from the pitch/energy contour (filled pauses tend to
have flat, low-variance F0 and a distinctive short vowel) since it's the
main confusable case among hold pauses. (3) Try per-speaker pitch
normalization from the *first* voiced segment of the turn instead of a
running median, which should stabilize early-turn pauses. (4) Calibrate
probabilities (Platt/isotonic) per language before ensembling, since
score.py's threshold sweep is sensitive to absolute probability scale, not
just rank order.

**Human vs. coding-agent split (for SUMMARY.html).** The causality
contract, the choice of features (prosodic literature: F0 slope, final
lengthening, energy decay, pause-history context), the honest
GroupKFold-by-turn evaluation protocol (vs. the misleadingly good in-sample
number), and the decision to keep the shipped model simple
(logreg/shallow-GBM, not a big net, given ~500 total labeled pauses) were
human calls. The coding agent did the mechanical implementation (framing
math, sklearn plumbing, CSV I/O, the sweep/debug loop) under that
direction — this is exactly the gap the assignment asks us to demonstrate
beyond what the agent reaches unprompted (the starter's weak 3-feature
`train.py`, ~0.55 AUC).
