"""Join pfs.py + features_v2.py + make_submission.py into one file to paste into a Kaggle notebook (internet off)."""
import os, re
here = os.path.dirname(os.path.abspath(__file__)); out_dir = os.path.join(here, "..", "kaggle"); os.makedirs(out_dir, exist_ok=True)
parts = []
for name, alias in (("pfs.py", "pfs"), ("features_v2.py", "fv"), ("theirs.py", "theirs")):
    src = open(os.path.join(here, name), encoding="utf-8").read()
    src = re.sub(r"\bpfs\.", "", "\n".join(l for l in src.splitlines() if "KAGGLE-STRIP" not in l))
    parts.append(f"# ===== {name} =====\n" + src)
main = open(os.path.join(here, "make_submission.py"), encoding="utf-8").read()
main = "\n".join(l for l in main.splitlines() if "KAGGLE-STRIP" not in l and not l.startswith("sys.path.insert"))
main = re.sub(r"\bpfs\.|\bfv\.|\btheirs\.", "", main)
code = "\n\n".join(parts) + "\n\n# ===== make_submission.py =====\n" + main
open(os.path.join(out_dir, "submission_notebook.py"), "w", encoding="utf-8").write(code)
print("wrote kaggle/submission_notebook.py")
