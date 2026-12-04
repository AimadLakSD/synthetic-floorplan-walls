"""Write a private Kaggle GPU notebook that runs one or more arms of the controlled experiment (train/arm.py), one
after the other in one session.

    python make_arm_kernel.py NAME --user YOUR_KAGGLE_USER --jobs R:10:1:1.0 R:50:1:1.5 R:200:1:3.0
    python make_arm_kernel.py NAME --user YOUR_KAGGLE_USER --jobs S:0:1:8 --syn               # needs <user>/walls-v4-a..d
    python make_arm_kernel.py NAME --user YOUR_KAGGLE_USER --jobs FT:10:1:1 --init YOUR_KAGGLE_USER/walls-train-v4

A job is ARM:K:SEED:HOURS (K = real CubiCasa train plans, 0 = all or none). Every .py of train/ is carried inside
run.py. Each arm writes to /kaggle/working/<ARM><K>_s<SEED>/. The session budget is 12 h: hours + about 0.8 h of
scoring per arm + about 0.5 h of downloads must fit. Stops at once if there is no GPU.
"""
import argparse, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
RUN = r'''
import glob, os, shutil, subprocess, sys, time
FILES = __FILES__
JOBS = __JOBS__
SYN = __SYN__
INIT = __INIT__
import torch
if not torch.cuda.is_available():
    open("/kaggle/working/NO_GPU.txt", "w").write("no GPU in this session")
    sys.exit("no GPU: stop")
print(torch.cuda.get_device_name(0), "| jobs:", JOBS, flush=True)
os.makedirs("/tmp/t", exist_ok=True)
for n, s in FILES.items():
    open("/tmp/t/" + n, "w").write(s)
syn = ""
if SYN:
    tars = sorted(glob.glob("/kaggle/input/**/walls_*.tar", recursive=True))
    if not tars:
        sys.exit("no synthetic tars in the inputs: stop")
    size = sum(os.path.getsize(t) for t in tars); free = shutil.disk_usage("/tmp").free
    print(len(tars), "tars,", round(size / 1e9, 1), "GB; free on /tmp", round(free / 1e9, 1), "GB", flush=True)
    syn = "/kaggle/input/**/walls_*.tar"
    if free > size + 30e9:
        t0 = time.time(); os.makedirs("/tmp/walls", exist_ok=True)
        for t in tars:
            shutil.copy(t, "/tmp/walls/")
        syn = "/tmp/walls/walls_*.tar"
        print("copied to local disk in", round(time.time() - t0), "s", flush=True)
init = ""
if INIT:
    w = sorted(glob.glob("/kaggle/input/**/walls_final.pt", recursive=True))
    print("start weights found:", w, flush=True)
    if len(w) != 1:
        sys.exit("expected exactly one walls_final.pt in the inputs: stop")
    init = w[0]
bad = 0
for arm, k, seed, hours in JOBS:
    tag = f"{arm}{k or ''}_s{seed}"
    cmd = [sys.executable, "/tmp/t/arm.py", "--arm", arm, "--seed", str(seed), "--hours", str(hours), "--out", "/kaggle/working/" + tag]
    cmd += (["--k", str(k)] if k else []) + (["--syn", syn] if arm in ("S", "M") else []) + (["--init", init] if arm == "FT" else [])
    print("=== start", tag, time.strftime("%H:%M:%S"), flush=True)
    r = subprocess.run(cmd)
    print("=== end", tag, "exit code", r.returncode, time.strftime("%H:%M:%S"), flush=True)
    bad += r.returncode != 0
sys.exit(1 if bad else 0)
'''
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--user", required=True); ap.add_argument("--jobs", nargs="+", required=True)
ap.add_argument("--syn", action="store_true"); ap.add_argument("--init", default="")
a = ap.parse_args()
jobs = []
for j in a.jobs:
    arm, k, seed, hours = j.split(":")
    assert arm in ("S", "R", "M", "FT"), arm
    jobs.append((arm, int(k), int(seed), float(hours)))
need_syn = any(j[0] in ("S", "M") for j in jobs)
if need_syn != a.syn:
    raise SystemExit("--syn must be given exactly when a job is S or M")
if any(j[0] == "FT" for j in jobs) != bool(a.init):
    raise SystemExit("--init USER/KERNEL must be given exactly when a job is FT")
total = sum(j[3] + 0.8 for j in jobs) + 0.5 + (0.6 if any(j[0] == "M" or (j[0] == "R" and j[1] in (0,) ) for j in jobs) else 0)
print(f"jobs {jobs} | rough session length {total:.1f} h (limit 12)")
if total > 11.5:
    raise SystemExit("too long for one session")
d = HERE / "kernels" / a.user / a.name; d.mkdir(parents=True, exist_ok=True)
files = {p.name: p.read_text() for p in sorted((HERE.parent / "train").glob("*.py"))}
(d / "run.py").write_text(f'"""Kaggle notebook made by walls_data/kaggle/make_arm_kernel.py: {a.name}. Do not edit; rebuild."""\n'
                          + RUN.replace("__FILES__", repr(files)).replace("__JOBS__", repr(jobs)).replace("__SYN__", repr(a.syn)).replace("__INIT__", repr(bool(a.init))))
src = ([f"{a.user}/walls-v4-{x}" for x in "abcd"] if a.syn else []) + ([a.init] if a.init else [])
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": src, "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
print(d, "| files:", sorted(files), "| sources:", src)
