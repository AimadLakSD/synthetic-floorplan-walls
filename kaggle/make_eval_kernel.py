"""Write a private Kaggle notebook that runs one of the evaluation scripts in train/ (no training).

    python make_eval_kernel.py NAME SCRIPT --user YOUR_KAGGLE_USER [--args "..."] [--sources user/kernel ...]

Every .py in train/ is carried inside run.py. SCRIPT is e.g. baseline_eval. "--out /kaggle/working" is always added.
"""
import argparse, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = r'''
import os, subprocess, sys
FILES = __FILES__
os.makedirs("/tmp/t", exist_ok=True)
for n, s in FILES.items():
    open("/tmp/t/" + n, "w").write(s)
r = subprocess.run([sys.executable, "/tmp/t/__SCRIPT__.py", "--out", "/kaggle/working"] + __ARGS__)
sys.exit(r.returncode)
'''
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("script"); ap.add_argument("--user", required=True)
ap.add_argument("--args", default=""); ap.add_argument("--sources", nargs="*", default=[])
a = ap.parse_args()
d = HERE / "kernels" / a.user / a.name; d.mkdir(parents=True, exist_ok=True)
files = {p.name: p.read_text() for p in sorted((HERE.parent / "train").glob("*.py"))}
if a.script + ".py" not in files:
    raise SystemExit(f"train/{a.script}.py not found")
(d / "run.py").write_text(f'"""Kaggle notebook made by walls_data/kaggle/make_eval_kernel.py: {a.name} ({a.script}). Do not edit; rebuild."""\n'
                          + RUN.replace("__FILES__", repr(files)).replace("__SCRIPT__", a.script).replace("__ARGS__", repr(a.args.split())))
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": a.sources, "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
print(d, "| files:", sorted(files))
