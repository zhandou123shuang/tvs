"""Manually download PyTorch wheel + pure-Python deps into ./deps (pip fails in sandbox)."""
import os
import sys
import json
import time
import zipfile
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEPS = os.path.join(ROOT, "deps")
WHEELS = os.path.join(ROOT, "tmp", "wheels")
os.makedirs(DEPS, exist_ok=True)
os.makedirs(WHEELS, exist_ok=True)


def pypi_meta(name):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=20) as r:
        return json.load(r)


def pick_wheel(name):
    meta = pypi_meta(name)
    best = None
    for u in meta["urls"]:
        fn = u["filename"]
        if not fn.endswith(".whl"):
            continue
        if "cp312" in fn and "win_amd64" in fn:
            best = u
            break
        if "none-any" in fn:
            best = u
            break
    if best is None:
        raise RuntimeError("no wheel for " + name)
    return best, meta["info"]["version"]


def download(url, dest, label):
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = 0
        while True:
            chunk = r.read(262144)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
            if total % (4 * 1024 * 1024) < 262144:
                print(f"{label}: {total/1e6:.1f} MB in {time.time()-t0:.0f}s", flush=True)
    print(f"{label}: done {total/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
    return dest


def extract(whl, dest):
    with zipfile.ZipFile(whl) as zf:
        zf.extractall(dest)


# torch first (big)
meta = pypi_meta("torch")
torch_url = None
for u in meta["urls"]:
    if "cp312" in u["filename"] and "win_amd64" in u["filename"]:
        torch_url = u["url"]
        torch_fn = u["filename"]
        break
print("torch", meta["info"]["version"], torch_fn, flush=True)
wp = os.path.join(WHEELS, torch_fn)
if not os.path.exists(wp):
    download(torch_url, wp, "torch")
extract(wp, DEPS)
print("torch extracted", flush=True)

for name in ["filelock", "setuptools", "sympy", "networkx", "jinja2", "fsspec",
             "markupsafe", "mpmath", "typing-extensions"]:
    try:
        u, ver = pick_wheel(name)
        fn = u["filename"]
        wp = os.path.join(WHEELS, fn)
        print("dep", name, ver, fn, flush=True)
        if not os.path.exists(wp):
            download(u["url"], wp, name)
        extract(wp, DEPS)
    except Exception as e:
        print("dep ERR", name, type(e).__name__, e, flush=True)

print("ALL DONE", flush=True)
