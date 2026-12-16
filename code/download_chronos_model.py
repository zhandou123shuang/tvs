"""Download Chronos-T5-Tiny model files (config/generation/model) from HF mirror with range resume."""
import os
import sys
import time
import urllib.request

MODEL = "amazon/chronos-t5-tiny"
BASE = f"https://hf-mirror.com/{MODEL}/resolve/main/"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "models", "chronos-t5-tiny")
os.makedirs(OUT, exist_ok=True)

for fn in ["config.json", "generation_config.json"]:
    dest = os.path.join(OUT, fn)
    if not os.path.exists(dest):
        with urllib.request.urlopen(BASE + fn, timeout=30) as r, open(dest, "wb") as f:
            f.write(r.read())
        print("saved", fn, os.path.getsize(dest))

url = BASE + "model.safetensors"
dest = os.path.join(OUT, "model.safetensors")
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD")
with urllib.request.urlopen(req, timeout=30) as r:
    total = int(r.headers.get("Content-Length"))
print("total", total)
for attempt in range(60):
    cur = os.path.getsize(dest) if os.path.exists(dest) else 0
    if cur >= total:
        print("complete", cur)
        break
    end = min(total - 1, cur + 2 * 1024 * 1024 - 1)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                                   "Range": f"bytes={cur}-{end}"})
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read()
        with open(dest, "ab") as f:
            f.write(data)
        print("chunk", cur, "->", cur + len(data), flush=True)
    except Exception as e:
        print("retry", attempt, type(e).__name__, e, flush=True)
        time.sleep(2)
