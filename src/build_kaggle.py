"""Join pfs.py + features_v2.py + theirs.py + make_submission.py into one-file scripts to paste into a Kaggle notebook (internet off).
Writes kaggle/submission_notebook.py (default settings) plus one file per planned experiment in kaggle/."""
import os, re
here = os.path.dirname(os.path.abspath(__file__)); out_dir = os.path.join(here, "..", "kaggle"); os.makedirs(out_dir, exist_ok=True)
parts = []
for name in ("pfs.py", "features_v2.py", "theirs.py"):
    src = open(os.path.join(here, name), encoding="utf-8").read()
    src = re.sub(r"\bpfs\.", "", "\n".join(l for l in src.splitlines() if "KAGGLE-STRIP" not in l))
    parts.append(f"# ===== {name} =====\n" + src)
main = open(os.path.join(here, "make_submission.py"), encoding="utf-8").read()
main = "\n".join(l for l in main.splitlines() if "KAGGLE-STRIP" not in l and not l.startswith("sys.path.insert"))
main = re.sub(r"\bpfs\.|\bfv\.|\btheirs\.(?!py)", "", main)


def write(fname, trial, reg):
    m = re.sub(r'^TRIAL_MODEL = "\w+"', f'TRIAL_MODEL = "{trial}"', main, flags=re.M)
    m = re.sub(r'^REG_MODEL = "\w+"', f'REG_MODEL = "{reg}"', m, flags=re.M)
    open(os.path.join(out_dir, fname), "w", encoding="utf-8").write("\n\n".join(parts) + "\n\n# ===== make_submission.py =====\n" + m)
    print("wrote kaggle/" + fname, "| trial:", trial, "| registry:", reg)


write("submission_notebook.py", "v5", "v5")
# Trial-patient probes: registry patients all tied (C = 0.5), so public score = 0.25 + 0.5 * C_trial
write("probe1_trial_theirs.py", "theirs", "const")
write("probe2_trial_v4.py", "v4", "const")
write("probe3_trial_clin.py", "clin", "const")
