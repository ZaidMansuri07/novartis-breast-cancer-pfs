# Novartis – Breast Cancer Progression Prediction (Kaggle, 2026)

Code and notes for the [Kaggle competition](https://www.kaggle.com/competitions/novartis-breastcancer). The task is to rank metastatic breast cancer patients by risk of early progression, using data up to Day 99 of Ribociclib-based treatment.

**No competition data is in this repo.** The rules allow the data to be used for the competition only and forbid redistributing it. Download it yourself from Kaggle after you accept the rules.

## Contents
| Path | What it is |
|---|---|
| `docs/JUDGES_AND_ORGANISERS.md` | Who runs the competition, how winners are decided, and every rule that binds us |
| `docs/COMPETITORS.md` | Public notebooks and leaderboard snapshot, a deep read of the top 0.71 notebook, and its weaknesses |
| `src/pfs.py` | Loader, features, metric, models (Cox ridge, XGBoost Cox, extra trees on martingale residuals), CV |
| `src/run_cv.py` | Tests whether trajectory (delta/slope) features help |
| `src/run_core.py` | Compares a compact clinical core feature set with all features, and the blend |
| `src/make_submission.py` | Fits on all training data and writes `submission.csv`, ranking inside each STUDYTYPE |
| `results/*.csv` | CV scores only (no patient rows) |

## Run
```
py -3 -m pip install numpy pandas scipy scikit-learn xgboost
py -3 src/run_core.py "<folder with train.csv>" 5
py -3 src/make_submission.py "<folder with train.csv>" submission.csv
```

## Current best: v2 blend (`src/features_v2.py`, `src/run_v2.py`)
5-fold CV repeated 5 times, registry patients only, same folds for every row:
| Model | CV Harrell's C |
|---|---|
| Cox ridge, core (181 features) | 0.6167 |
| XGBoost Cox, no visit-count features (308) | 0.6207 |
| Extra trees on martingale residuals, core | 0.6122 |
| **Rank blend of the three** | **0.6251** (paired gain over best single +0.0044 ± 0.0007) |

For reference, the top public notebook reports 0.6247 on its own folds.
New clinical features (endocrine-resistance timing, line of therapy, QoL deterioration ≥10 points) changed CV by -0.0002 ± 0.0007, so no gain.

### v3 tried and rejected (`src/run_v3.py`, paired against the v2 blend)
| Change | Paired change in CV C |
|---|---|
| XGBoost averaged over 5 seeds | -0.0001 ± 0.0003 |
| + LightGBM on martingale residuals | -0.0018 ± 0.0004 |
| + XGBoost depth 3 | -0.0009 ± 0.0003 |
| All five members | -0.0025 ± 0.0005 |

More members diluted the blend, so the 3-member v2 blend stays.

## Public vs private leaderboard simulation (`src/sim_private.py`)
The 65% private test labels are hidden from everyone, so we imitate the split on our own patients (500 random 35/65 splits of 574):
| Model | Public 90% range | Private 90% range |
|---|---|---|
| Cox core | 0.584 – 0.674 | 0.599 – 0.650 |
| XGBoost no-schedule | 0.594 – 0.679 | 0.608 – 0.660 |
| Blend | 0.595 – 0.683 | 0.609 – 0.660 |

- The same model can move about 0.09 on the public board from luck alone.
- The public winner was also the private winner in only 35% of splits. The blend won the private part most often (261 of 500).
- So we should choose final submissions by CV, not by public leaderboard rank.

## Crash test on mock data (`src/mock_test.py`)
Builds 920 mock test patients (346 trial-like) **outside the repo** and runs the one-file Kaggle script on them. All 6 checks pass, run time 12 s. Mock outcomes are made up, so this tests the code only, not the score.

## Kaggle submission
`py -3 src/build_kaggle.py` writes `kaggle/submission_notebook.py`, a single file to paste into a Kaggle notebook (internet off, CPU). It reads `/kaggle/input/**/train.csv` and writes `submission.csv`.

## Older results (v1 features, 5 repeats)
| Model | CV Harrell's C |
|---|---|
| Cox ridge, core features | 0.6145 |
| XGBoost Cox, core features | 0.6120 |
| XGBoost Cox, all features | 0.6079 |
| Extra trees on martingale residuals, core | 0.6153 |
| **Rank blend of the three** | **0.6200** (paired gain over best single +0.0047 ± 0.0021) |

What did not work: adding delta and slope features for the Day-0 to Day-99 trajectory (paired change -0.001 for Cox, -0.005 for XGBoost); stronger Cox penalty.

Not yet measured: the public leaderboard score of this pipeline. It has not been submitted. CV covers observational patients only, because the training set has no trial patients.

## Licence
Apache-2.0
