"""Write the private Kaggle notebook that re-scores the trained wall model (train/rescore.py): official CubiCasa5K
labels, CVC-FP all-pixel scores, predictions saved. No training.

    python make_rescore_kernel.py --user YOUR_KAGGLE_USER [--name walls-rescore-v4]

Source: the output of <user>/walls-train-v4 (walls_final.pt). Runs on a GPU if the session has one, else on CPU.
"""
import argparse, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = r'''
import glob, os, subprocess, sys
os.makedirs("/tmp/t", exist_ok=True)
open("/tmp/t/train_walls.py", "w").write(__TW__)
open("/tmp/t/rescore.py", "w").write(__RS__)
w = sorted(glob.glob("/kaggle/input/**/walls_final.pt", recursive=True))
print("weights found:", w, flush=True)
if not w:
    sys.exit("no walls_final.pt in the inputs: stop")
r = subprocess.run([sys.executable, "/tmp/t/rescore.py", "--weights", w[0], "--out", "/kaggle/working"])
sys.exit(r.returncode)
'''
ap = argparse.ArgumentParser(); ap.add_argument("--user", required=True); ap.add_argument("--name", default="walls-rescore-v4")
a = ap.parse_args()
d = HERE / "kernels" / a.user / a.name; d.mkdir(parents=True, exist_ok=True)
tw, rs = (HERE.parent / "train" / "train_walls.py").read_text(), (HERE.parent / "train" / "rescore.py").read_text()
(d / "run.py").write_text(f'"""Kaggle notebook made by walls_data/kaggle/make_rescore_kernel.py: {a.name}. Do not edit; rebuild."""\n' + RUN.replace("__TW__", repr(tw)).replace("__RS__", repr(rs)))
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{a.user}/walls-train-v4"], "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
print(d)
