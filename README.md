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

## Results so far (5-fold CV repeated 5 times, observational patients only)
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
