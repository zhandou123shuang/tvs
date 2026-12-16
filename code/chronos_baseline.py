"""Zero-shot Chronos foundation-model baseline (local model files, HF mirror downloads)."""
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEPS = os.path.join(ROOT, "deps")
if DEPS not in sys.path:
    sys.path.insert(0, DEPS)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "tmp", "hf"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(ROOT, "tmp", "hf", "transformers"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch

_PIPE = None
_MODEL_DIR = None


def load_chronos(model_dir=None):
    global _PIPE, _MODEL_DIR
    if model_dir is None:
        model_dir = os.path.join(ROOT, "models", "chronos-t5-tiny")
    if _PIPE is None or _MODEL_DIR != model_dir:
        from chronos import ChronosPipeline
        _PIPE = ChronosPipeline.from_pretrained(model_dir, device_map="cpu", torch_dtype=torch.float32)
        _MODEL_DIR = model_dir
    return _PIPE


def chronos_forecast(contexts, prediction_length, model_dir=None, num_samples=10, batch_size=32, agg="median"):
    """Contexts: list of 1D arrays of equal length (or tensor B,L). Returns (B, prediction_length)."""
    pipe = load_chronos(model_dir)
    arrs = [np.asarray(c, dtype=np.float32) for c in contexts]
    out = []
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    for i in range(0, len(arrs), batch_size):
        batch = torch.from_numpy(np.stack(arrs[i:i + batch_size]))
        with torch.no_grad():
            samples = pipe.predict(batch, prediction_length=int(prediction_length), num_samples=int(num_samples))
        if agg == "median":
            pred = torch.quantile(samples, 0.5, dim=1)
        else:
            pred = torch.mean(samples, dim=1)
        out.append(pred.cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, prediction_length))


def build_contexts(y, origins, context_len):
    y = np.asarray(y, dtype=float)
    out = []
    for o in origins:
        start = o - context_len + 1
        if start < 0:
            # pad by edge value (only possible for very early origins; not used in tests)
            c = np.concatenate([np.full(-start, y[o]), y[:o + 1]])
        else:
            c = y[start:o + 1]
        out.append(c)
    return out
