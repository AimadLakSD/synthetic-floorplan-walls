"""Write the private Kaggle GPU notebook that trains on the four walls-v4 builds and scores the model once.

    python make_train_kernel.py NAME [--hours 8] --user YOUR_KAGGLE_USER

The notebook carries train/train_walls.py inside run.py. Sources: the outputs of walls-v4-a..d (tars of drawn pages).
It stops at once if there is no GPU. Tars are copied to local disk first when there is room (faster random reads).
"""
import argparse, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = r'''
import glob, os, shutil, subprocess, sys, time
SRC = __SRC__
import torch
if not torch.cuda.is_available():
    open("/kaggle/working/NO_GPU.txt", "w").write("no GPU in this session")
    sys.exit("no GPU: stop")
print(torch.cuda.get_device_name(0), flush=True)
os.makedirs("/tmp/t", exist_ok=True)
open("/tmp/t/train_walls.py", "w").write(SRC)
tars = sorted(glob.glob("/kaggle/input/**/walls_*.tar", recursive=True))
size = sum(os.path.getsize(t) for t in tars)
free = shutil.disk_usage("/tmp").free
print(len(tars), "tars,", round(size / 1e9, 1), "GB; free on /tmp", round(free / 1e9, 1), "GB", flush=True)
data = "/kaggle/input/**/walls_*.tar"
if tars and free > size + 20e9:
    t0 = time.time(); os.makedirs("/tmp/walls", exist_ok=True)
    for t in tars:
        shutil.copy(t, "/tmp/walls/")
    data = "/tmp/walls/walls_*.tar"
    print("copied to local disk in", round(time.time() - t0), "s", flush=True)
r = subprocess.run([sys.executable, "/tmp/t/train_walls.py", "--data", data, "--hours", "__HOURS__", "--out", "/kaggle/working", "--eval", "cubicasa,cvc"])
sys.exit(r.returncode)
'''
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--hours", default="8"); ap.add_argument("--user", required=True)
a = ap.parse_args()
d = HERE / "kernels" / a.user / a.name; d.mkdir(parents=True, exist_ok=True)
src = (HERE.parent / "train" / "train_walls.py").read_text()
(d / "run.py").write_text(f'"""Kaggle notebook made by walls_data/kaggle/make_train_kernel.py: {a.name}. Do not edit; rebuild."""\n' + RUN.replace("__SRC__", repr(src)).replace("__HOURS__", a.hours))
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{a.user}/walls-v4-{x}" for x in "abcd"], "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
print(d)
