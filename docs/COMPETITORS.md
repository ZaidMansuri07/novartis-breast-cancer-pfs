# Competitors and public notebooks (snapshot 2026-12-18, ~10 hours after start)

Source: the competition's public Code, Leaderboard and Discussion tabs, read without logging in.
Scores are rounded to 2 decimals by Kaggle, so the top ~50 teams all show 0.71 and cannot be told apart.
"Read in full" means I read the code; "listing only" means I only saw the title, score and votes.

## Leaderboard picture (public, ~35% of test)
- 417 teams, 1,078 submissions, 2,515 entrants at the time of the snapshot.
- Ranks 1 to 49 all show 0.71. The public board is a plateau, so small real gains are invisible and the private board (65% of test) will reshuffle it.
- Nobody has a visible gap over the field. Whoever generalises best to trial patients (STUDYTYPE 1) is likely to win.

## Notebooks
| Notebook (author) | Public score | Votes | Read in full? | Method as far as seen |
|---|---|---|---|---|
| Breasts and Hope (prvsiyan) | 0.70 | 36 | listing only | Source of the 0.71 notebook below (that one is a copy-and-edit) |
| Novartis LB 0.71 Clinical Cox + Domain Ranks (Kaliden Aiarys) | 0.71 | 30 | **yes** | Copy of "Breasts and Hope" (+103/-25 lines); see detail below |
| Day 99 - Ranking Breast Cancer Progression (helloromiro) | 0.71 | 19 | listing only | Ranking approach |
| Novartis Full EDA Explained (proamari) | 0.71 | 13 | listing only | EDA plus a submission |
| Breast Cancer Progression: Visual Guide and EDA (asteriospanoras) | 0.69 | 14 | listing only | EDA, starter |
| Novartis Day 100 Risk Set (leoprovorov) | 0.71 | 10 | listing only | Risk-set / landmark framing |
| Novartis ... _WR (waelr1985) | 0.70 | 5 | listing only | Unknown |
| Novartis XGBoost Cox Starter, 5-Fold CV (dansmirnov03) | 0.68 | 8 | listing only | XGBoost Cox |
| Novartis Clinical Cox + Comparable Pairs (hanifnoerrofiq) | 0.71 | 4 | listing only | Copy of Kaliden Aiarys; pairwise model |
| Day 99 Cox Baseline (mariaroseanderson) | 0.68 | 4 | listing only | Plain Cox |
| Novartis V3 Ensamble clinico de supervivencia (fabianabelacevedo) | 0.69 | 3 | listing only | Survival ensemble |
| Novartis fork of the leader (abdallahabdelkerem) | 0.70 | 3 | listing only | Fork of the leading notebook |
| Novartis progression (abdallahabdelkerem) | 0.57 | 8 | listing only | Early attempt, weak |
| The First 99 Days Visual Survival Starter (salyamq) | 0.59 | 3 | listing only | EDA starter |
| Breast Cancer PFS Domain-Robust Cox Ensemble (shiboshreeroyrordev) | 0.66 | 1 | listing only | Cox ensemble |
| Pure EDA notebooks (evgendvorkin, dabansherwani, dansmirnov03, timmass2, usman707) | none | 3-8 | listing only | No submission |

Observation: most of the 0.71 notebooks are copies of one another (Copy and Edit counts: 22 on the Kaliden Aiarys notebook). The field is converging on one pipeline.

## Deep read: "Clinical Cox + Domain Ranks" (the 0.71 notebook)
Licence: Apache 2.0. Runs on CPU in about 7 minutes.

**Validation**
- 5-fold CV, stratified on event and time quartile, repeated 3 times (the notebook says 10 would tighten the error bars).
- Training data is only STUDYTYPE 2 (1,146 observational patients). There are no trial labels, so nothing can measure trial performance directly.
- A hand-made "trial-shift stress test": restrict to patients with vitals/ECOG/ECG/QoL records, set visit counts to a constant, add Poisson noise to AE/history/conmed counts.

**Models and their CV Harrell's C (observational patients only)**
| Model | CV C | Stress C |
|---|---|---|
| Cox ridge (own numpy, L-BFGS) | 0.6145 +- 0.0061 | 0.6240 |
| XGBoost Cox, core + sparse features | 0.6209 +- 0.0045 | 0.6336 |
| Extra trees on martingale residuals | 0.6142 +- 0.0021 | 0.6286 |
| XGBoost Cox with visit-schedule counts | 0.6188 +- 0.0042 | 0.6322 |
| **Rank-average of three** | **0.6247 +- 0.0039** | **0.6383** |

The public leaderboard score of 0.71 is the average of two strata. Honest read: the observational stratum is probably near 0.62, so the trial stratum must be much higher (roughly 0.80 if the average is exact). The data page does not say which. I did not measure it.

**Features:** patient table plus aggregates of the 8 longitudinal tables (first / last / mean / count). Visit-count columns ("schedule") are removed from the final model because trials follow a protocol and counts mean something different there.

## Weaknesses I found (the "loopholes" asked for)
These are weaknesses of method, not rule violations. I found no cheating route and I am not looking for one.

| # | Weakness | Why it matters | What I will try |
|---|---|---|---|
| 1 | Only 3 CV repeats and SE about 0.004; ensemble gain over best single is about 0.004 | Gain is inside noise; "improvements" may be luck | 10+ repeats, paired fold comparison, report paired difference |
| 2 | Model selection and evaluation reuse the same folds (the notebook admits it) | Optimistic CV | Nested CV or a held-out seed for final choice |
| 3 | Stress test is invented (Poisson noise, constant visit counts) | Cannot be validated; may reward the wrong features | Use only features whose meaning is the same in both study types; check feature stability across the simulated shift |
| 4 | 60 study-specific alias columns plus THERAPY5 are all zero in train but active in test STUDYTYPE 1 | Any model that learned a split on a constant column is untouched, but missingness patterns that differ by study can leak the study type into the risk score | Drop or neutralise study-specific columns; rank within STUDYTYPE only |
| 5 | Rank-averaging members changes nothing across strata, but ranks are computed per batch | If the batch rank is not done per STUDYTYPE, trial and registry patients are mixed | Always rank within STUDYTYPE (the metric only cares about within-stratum order) |
| 6 | Everyone is copying one notebook | Private-board ranking will be decided by small generalisation differences, not public score | Diverse, simple, stable models; avoid overfitting the public 35% |
| 7 | One-time 5-fold split ignores that 35% public / 65% private are tiny (~920 patients, ~346 trial) | Trial stratum C has wide error bars | Prefer robust average of many models over a tuned single one |

## Update 2026-12-18 (later): what testing showed
- Their feature builder (read in full, section 4) uses timing of diagnosis and prior therapy, plus Day-0 vs first follow-up values. I rebuilt the same ideas in my own code. My blend now gets CV 0.6251 against their 0.6247, which is a tie.
- Weakness 1 is confirmed. In a 35/65 simulation, a single model's public score swings about 0.09 from luck, and the public winner is the private winner only 35% of the time. The 0.71 plateau on the public board is mostly noise.
- I found **no data leak or scoring trick**. The test set is hidden and swapped in at rerun, IDs are random hex, and the trial-only columns are constant in train. A "loophole" route does not exist, and looking for one would break rules C.8.d and C.16.

## Their final model, rebuilt and measured honestly (src/theirs.py)
Their final submission ("Clinical" variant) is `.78 * old + .22 * small-XGB-on-clinical`, where `old = .65 * (Cox + XGB + ET) + .35 * DomainBlend` and DomainBlend has its own weights (.23/.47/.30, .25/.75, .55/.45) over 4 extra XGBoost models and 1 extra-trees model. That is about 10 models and 9 hand-set weights.

My rebuild matches their published output on the 6 placeholder patients. On our two independent fold sets:
| Model | Fold set A | Fold set B (honest) |
|---|---|---|
| Their final (LB 0.71) | 0.6278 | 0.6349 |
| Our v2 (LB 0.70) | 0.6281 | 0.6347 |
| Our v4 (LB 0.69) | 0.6357 | 0.6392 |
| 50/50 ours v4 + theirs = v5 | 0.6330 | 0.6382 |

### Their mistakes, confirmed by measurement
1. **Weights tuned on the same folds they score on.** Nine hand-set weights, chosen and reported on one fold set. On a fresh fold set their final is no better than our plain 3-model v2 (0.6349 vs 0.6347).
2. **Picking a winner from a +0.002 gain.** They chose "Clinical" over "V1" on a +0.0021 CV gain (11 of 15 folds). That is inside the noise, so the choice proves nothing.
3. **Invented stress test.** The "trial-shift" check uses made-up Poisson noise. It cannot tell you anything about real trial patients, and it was also used for selection.
4. **They found the right idea and under-used it.** Clinical-only features were their best gain. We pushed further: a Cox model on clinical features alone is our best single model (B 0.630 vs their 0.635 for the whole 10-model stack).

### Lesson for us
Our v4 beats them on registry patients (B 0.6392 vs 0.6349), but it scored lower on the public board (0.69 vs 0.71). The trial half is the unknown. v5 keeps their model in a 50/50 mix as a hedge on trial patients and costs only 0.001 on registry CV.

## Discussion highlights (titles only)
- "Negative result: shrinking a Cox model toward published MONALEESA hazard ratios hurt both CV and LB" (Kajita Akane).
- "Clarification regarding LLM-assisted code development" (John Droblyn): worth reading before submitting; I did not read the replies.
- "Survival Ranking & Multi-Table Clinical Prep: Past Winners, Libraries, Datasets & 2026 Papers" (Mohammed Darrige).
- Several team-search threads; official Discord is linked from the pinned post.

## Not yet done
- Only one notebook was read in full. The others should be read before claiming anything about them.
- No submission has been made. Joining the competition and accepting the rules must be done by you on kaggle.com.
