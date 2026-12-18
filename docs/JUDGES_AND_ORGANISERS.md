# Judges, organisers and how winners are decided

Source: the competition Rules, Overview and Discussion pages (read 2026-12-18).

## There is no judging panel
Kaggle competitions like this one have no human judges scoring your work. The rules say so directly:
- "The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules." (General rule C.7.a)
- Ties go to the submission entered first (C.7.b).
- The sponsor may still disqualify a team for rule breaches (C.8.d, C.4.d, B.9) and its determinations are "final and binding" (C.8.f).

## Who is who
| Role | Who | What they do |
|---|---|---|
| Sponsor and rule-maker | Novartis Pharma GmbH, Sophie-Germain-Strasse 10, 90443 Nuremberg, Germany | Provides data, enforces the rules, reviews winners' code, can disqualify |
| Host platform | Kaggle (independent contractor of Novartis) | Runs the leaderboard and scoring; does not pick winners |
| Names credited in the official citation | Christoph Kurz, Justina De Cesare, Paula Andrea, Ferenc Kiss, Ryan Holbrook, Addison Howard, Ashley Oldacre | Competition organisers/authors. The page does not state their exact roles, so I will not guess them |
| Pinned discussion post | Ashley Oldacre | Posted "How to get started + official Discord" |

Nobody listed above is described as a "judge". If someone calls them judges, that is informal.

## How the score is decided
- Metric: Domain-Stratified Harrell's C-index = 0.5 x C(STUDYTYPE 1, trial) + 0.5 x C(STUDYTYPE 2, observational). It matches `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` inside each stratum.
- Public board: about 35% of the hidden test patients. Private board: the other 65%. Both contain both study types.
- Hidden test set: about 920 patients (about 574 observational, about 346 trial). The download contains only 6 placeholder patients.
- Final submissions: you pick up to 2; if you do not pick, Kaggle picks automatically.

## Timeline (all 11:59 PM UTC)
| Date | Event |
|---|---|
| 17 Dec 2026 | Start |
| 11 Mar 2027 | Entry deadline and team-merger deadline |
| 18 Mar 2027 | Final submission deadline |

## Prizes
1st $12,000; 2nd $10,000; 3rd $8,000; 4th to 7th $5,000 each (total $50,000).

## Rules that bind us (read in full)
**Competition-specific**
- Max team size 5. Max 3 submissions per day. Max 2 final submissions.
- Code competition: submit through a Kaggle Notebook; CPU or GPU run time 9 hours or less; **internet off**; output file must be named `submission.csv`.
- Free, public external data and pre-trained models are allowed, but must pass the "Reasonableness Standard" (no expensive proprietary data).
- AutoML tools are allowed if you hold a proper licence.
- Data use is "COMPETITION USE ONLY". You may use it only for the competition and Kaggle forums. **You must not copy, publish or share the data with anyone not in the competition.**
- You must not try to de-anonymise patients, including by linking with other data. If you find identifying information you must tell the sponsor and stop using the data.
- Winners must hand over training and inference code with documentation, and grant the sponsor a non-exclusive licence to use it for any purpose. Winners may be asked for a full written method description and a reproducible repo.
- Winners who are healthcare professionals or government officials face extra compliance checks; some may be ineligible for prizes.

**General**
- One Kaggle account per person. Multiple accounts means disqualification.
- No private code or data sharing outside your team. Sharing is allowed if it is posted publicly on the forums.
- No hand-labelling or human prediction of test data.
- Sanctioned or embargoed regions (Crimea, DNR, LNR, Cuba, Iran, North Korea) cannot enter.
- Governing law: Germany, courts of Nuremberg.

## What this means for the public GitHub repo
- The repo may hold **code, notes and results tables only**. It must **not** contain train.csv, test.csv, any file from the data zip, or row-level predictions or patient IDs. A `.gitignore` enforces this.
- Posting method notes publicly is fine. Code shared publicly is allowed by rule C.5.d, but the safest place is also the Kaggle forum or a public notebook, so every participant sees it.
- Licence: Apache-2.0 (matches your earlier decision).
- Open question for you: the rule about LLM-assisted code was raised in a forum thread ("Clarification regarding LLM-assisted code development"). I have not read the answer. Check it before you submit.
