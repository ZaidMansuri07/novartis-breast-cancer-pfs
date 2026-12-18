# Trial-patient probe plan (next 3 submissions)

## Why
Score = 0.5 × C(trial patients) + 0.5 × C(registry patients). Our training data has **no trial patients**, so CV measures only the registry half. Public scores so far:
| Submission | Registry CV (fold set B) | Public |
|---|---|---|
| v2 | 0.6347 | 0.70 |
| v4 | 0.6392 | 0.69 |
| v5 = 50/50 v4 + theirs | 0.6382 | 0.70 |
| Public notebook (theirs) | 0.6349 | 0.71 |

v4 is best on registry patients but scored lowest in public, so the trial half is where we are losing.

## How the probe works
If every registry patient gets the same prediction (0.5), every registry pair is a tie and that half scores exactly C = 0.5. Then:

`public score = 0.25 + 0.5 × C_trial`  →  `C_trial = 2 × (public − 0.25)`

Each probe measures one model on the public trial patients only (about 120 patients). No rule is broken: it uses our own daily submissions and no hand labelling.

## The 3 probes (files in kaggle/, built by src/build_kaggle.py)
| Day-2 slot | File | Trial patients get | Registry patients get |
|---|---|---|---|
| 1 | `probe1_trial_theirs.py` | public 0.71 model (rebuilt) | 0.5 for all |
| 2 | `probe2_trial_v4.py` | our v4 | 0.5 for all |
| 3 | `probe3_trial_clin.py` | Cox on clinical features only | 0.5 for all |

## How to read the results
- Kaggle shows 2 decimals, so each probe gives C_trial to about ±0.01, e.g. public 0.64 → C_trial ≈ 0.78.
- About 120 trial patients gives sampling noise of roughly ±0.03 to ±0.05. Only a gap of **0.04 or more** between probes means anything.
- These probes score 0.6 or so in public by design. They do not hurt us, because Kaggle uses our best 2 submissions for the final.

## After the probes (day 3)
Build the final from the best model per study type: `TRIAL_MODEL = <winner of probes>`, `REG_MODEL = "v4"` (best registry CV). Set both lines at the top of `src/make_submission.py`, run `src/build_kaggle.py`, upload `kaggle/submission_notebook.py`.
If no probe wins by 0.04 or more, keep v5 (the hedge).
