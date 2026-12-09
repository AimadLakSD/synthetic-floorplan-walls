"""Write a private Kaggle CPU notebook that builds a shard of the synthetic wall set.

    python make_kernel.py NAME SEED0 N [--chunk 5000] --user YOUR_KAGGLE_USER [--ablate NAME ...] [--dir DIR]

The notebook carries the generator's source (plan, render, clutter, degrade, page, build) inside run.py, builds pages
SEED0 .. SEED0+N-1 in chunks on /tmp, packs each chunk as walls_<seed>.tar (pages/<seed>.jpg, _lab.png, _kind.png)
into /kaggle/working, and writes index.jsonl (one line per page) and summary.json. Only drawn pages: no real drawing and no
benchmark material is in the source or the output.
--ablate (repeatable, page.ABLATIONS) is passed to every build.py call in the notebook. --dir: where the notebook
folder is written (default kaggle/kernels/).
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
FILES = ["plan.py", "building.py", "render.py", "clutter.py", "degrade.py", "page.py", "build.py"]

RUN = r'''
import json, os, subprocess, sys, tarfile, time, shutil
from pathlib import Path
FILES = __FILES__
SEED0, N, CHUNK = __SEED0__, __N__, __CHUNK__
ABLATE = __ABLATE__
src = Path("/tmp/walls_src"); src.mkdir(parents=True, exist_ok=True)
for k, v in FILES.items():
    (src / k).write_text(v)
try:
    import shapely  # noqa
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "shapely"], check=True)
out = Path("/kaggle/working"); t0 = time.time()
ok = bad = 0
with open(out / "index.jsonl", "w") as idx:
    for s0 in range(SEED0, SEED0 + N, CHUNK):
        n = min(CHUNK, SEED0 + N - s0)
        work = Path(f"/tmp/build_{s0}")
        r = subprocess.run([sys.executable, str(src / "build.py"), str(work), "--n", str(n), "--seed0", str(s0), "--workers", str(os.cpu_count() or 4), "--quality", "88", "--no-kind"] + [x for a in ABLATE for x in ("--ablate", a)], capture_output=True, text=True)
        print(r.stdout[-400:], r.stderr[-800:], flush=True)
        for line in open(work / "index.jsonl"):
            m = json.loads(line)
            if "error" in m:
                bad += 1
            else:
                ok += 1
            idx.write(line)
        with tarfile.open(out / f"walls_{s0}.tar", "w") as tf:
            tf.add(work / "pages", arcname="pages")
        shutil.rmtree(work)
        print(f"chunk {s0}: {ok} pages, {bad} failed, {time.time() - t0:.0f} s", flush=True)
json.dump({"seed0": SEED0, "n": N, "ablate": ABLATE, "pages": ok, "failed": bad, "archives": len(list(out.glob("walls_*.tar"))), "seconds": round(time.time() - t0)}, open(out / "summary.json", "w"))
print("done", ok, bad)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("seed0", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--user", required=True)
    ap.add_argument("--ablate", action="append", default=[], choices=["no-clutter", "one-look", "no-damage", "plan-only"])   # = page.ABLATIONS
    ap.add_argument("--dir", default=str(HERE / "kernels"))
    a = ap.parse_args()
    files = {f: (SRC / f).read_text() for f in FILES}
    d = Path(a.dir) / a.name
    d.mkdir(parents=True, exist_ok=True)
    code = RUN.replace("__FILES__", repr(files)).replace("__SEED0__", str(a.seed0)).replace("__N__", str(a.n)).replace("__CHUNK__", str(a.chunk)).replace("__ABLATE__", repr(sorted(set(a.ablate))))
    (d / "run.py").write_text(f'"""Kaggle notebook made by walls_data/kaggle/make_kernel.py: {a.name}. Do not edit; rebuild."""\n' + code)
    meta = {"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(d)


if __name__ == "__main__":
    main()
