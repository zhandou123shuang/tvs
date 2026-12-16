"""Manually fetch wheels for chronos-forecasting + transformers into ./deps."""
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


def meta_for(name, ver=None):
    url = f"https://pypi.org/pypi/{name}/json" if ver is None else f"https://pypi.org/pypi/{name}/{ver}/json"
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def pick(meta):
    urls = meta["urls"]
    # priority: cp312 win_amd64, cp311-abi3 win_amd64, none-any
    for pat in [lambda f: "cp312" in f and "win_amd64" in f,
                lambda f: ("cp311-abi3" in f or "cp312-abi3" in f) and "win_amd64" in f,
                lambda f: "none-any" in f]:
        for u in urls:
            if u["filename"].endswith(".whl") and pat(u["filename"]):
                return u
    raise RuntimeError("no compatible wheel: " + meta["info"]["name"] + " " + meta["info"]["version"])


def download(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(262144)
            if not chunk:
                break
            f.write(chunk)
    print(f"{label}: {os.path.getsize(dest)/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)


specs = [("chronos-forecasting", "2.3.2"), ("transformers", "4.46.3"), ("tokenizers", "0.20.3"),
         ("huggingface-hub", "0.26.2"), ("safetensors", "0.4.5"), ("accelerate", "1.1.1"),
         ("einops", "0.8.2"), ("regex", None), ("pyyaml", None), ("psutil", None),
         ("packaging", None), ("click", None), ("tqdm", None), ("requests", None),
         ("urllib3", None), ("certifi", None), ("idna", None), ("charset-normalizer", None)]

for name, ver in specs:
    try:
        meta = meta_for(name, ver)
        u = pick(meta)
        fn = u["filename"]
        wp = os.path.join(WHEELS, fn)
        print(f"{name} {meta['info']['version']} -> {fn}", flush=True)
        download(u["url"], wp, name)
        with zipfile.ZipFile(wp) as zf:
            zf.extractall(DEPS)
    except Exception as e:
        print("ERR", name, ver, type(e).__name__, e, flush=True)
print("DONE", flush=True)
