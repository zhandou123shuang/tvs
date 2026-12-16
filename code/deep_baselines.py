"""Compact PyTorch implementations of PatchTST and generic N-BEATS baselines.

Requires torch (installed in ./deps in this workspace).  Models are trained from
scratch on each series using a causal sliding-window protocol, instance
normalization, AdamW and validation-based early stopping.
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEPS = os.path.join(ROOT, "deps")
if DEPS not in sys.path:
    sys.path.insert(0, DEPS)
import torch
import torch.nn as nn

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


class PatchTST(nn.Module):
    def __init__(self, L, H, patch_len=None, stride=None, d_model=32, n_heads=2,
                 n_layers=2, d_ff=64, dropout=0.1):
        super().__init__()
        if patch_len is None:
            patch_len = max(4, min(12, L // 2))
        if stride is None:
            stride = max(1, patch_len // 2)
        while (L - patch_len) // stride + 1 < 2 and patch_len > 2:
            patch_len -= 2
            stride = max(1, patch_len // 2)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.n_patches = (L - self.patch_len) // self.stride + 1
        self.embed = nn.Linear(self.patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
                                           dropout=dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(self.n_patches * d_model, H)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, unbiased=False, keepdim=True) + 1e-5
        xn = (x - mean) / std
        patches = xn.unfold(1, self.patch_len, self.stride)
        h = self.embed(patches) + self.pos[:, :patches.size(1), :]
        h = self.encoder(h)
        out = self.head(h.reshape(x.size(0), -1))
        return out * std + mean


class NBeatsBlock(nn.Module):
    def __init__(self, L, H, hidden=64, depth=3):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(L, hidden)] + [nn.Linear(hidden, hidden) for _ in range(depth - 1)])
        self.back = nn.Linear(hidden, L)
        self.fore = nn.Linear(hidden, H)

    def forward(self, x):
        h = x
        for lin in self.fc:
            h = torch.relu(lin(h))
        return self.back(h), self.fore(h)


class NBeats(nn.Module):
    def __init__(self, L, H, n_blocks=2, hidden=64, depth=3):
        super().__init__()
        self.blocks = nn.ModuleList([NBeatsBlock(L, H, hidden, depth) for _ in range(n_blocks)])

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, unbiased=False, keepdim=True) + 1e-5
        xn = (x - mean) / std
        residual = xn
        forecast = 0.0
        for block in self.blocks:
            back, fore = block(residual)
            residual = residual - back
            forecast = forecast + fore
        return forecast * std + mean


def build_model(name, L, H):
    if name == "PatchTST":
        return PatchTST(L, H)
    if name == "N-BEATS":
        return NBeats(L, H)
    raise ValueError(name)


def choose_lookback(P, train_end, H, min_windows=30):
    L = min(max(3 * int(P), 24), max(8, train_end - H - min_windows))
    return int(max(4, L))


def _make_windows(y, train_end, L, H, stride=1):
    X, Y = [], []
    origins = list(range(L - 1, train_end - H, stride))
    for t in origins:
        w = y[t - L + 1:t + 1]
        tgt = y[t + 1:t + H + 1]
        if len(tgt) < H or not np.all(np.isfinite(w)) or not np.all(np.isfinite(tgt)):
            continue
        X.append(w)
        Y.append(tgt)
    if not X:
        return np.zeros((0, L), dtype=np.float32), np.zeros((0, H), dtype=np.float32)
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def deep_forecasts(y, train_end, H, P, origins, model_name="PatchTST", L=None, seed=0,
                   max_epochs=80, stride=1, batch_size=32, lr=1e-3):
    """Train a compact deep model on y[:train_end] and return causal forecasts.

    Returns (one_step_pred[T], multi[origins, H], info).
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    origins = list(origins)
    if L is None:
        L = choose_lookback(P, train_end, H)
    L = int(L)
    mu = float(np.nanmean(y[:train_end]))
    sd = float(np.nanstd(y[:train_end]))
    if sd < 1e-8:
        sd = 1.0
    yz = (y - mu) / sd
    Xnp, Ynp = _make_windows(yz, train_end, L, H, stride=stride)
    one_step = np.full(T, np.nan)
    multi = np.full((len(origins), H), np.nan)
    if len(Xnp) < 12:
        return one_step, multi, dict(L=L, n_windows=len(Xnp), note="too few windows")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(model_name, L, H)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    X = torch.from_numpy(Xnp)
    Y = torch.from_numpy(Ynp)
    n = len(X)
    n_val = max(2, min(20, int(round(0.1 * n)))) if n >= 20 else 0
    if n_val > 0:
        Xtr, Ytr = X[:-n_val], Y[:-n_val]
        Xva, Yva = X[-n_val:], Y[-n_val:]
    else:
        Xtr, Ytr = X, Y
        Xva, Yva = None, None
    bs = min(batch_size, len(Xtr))
    best_state = None
    best_val = float("inf")
    patience = 10
    bad = 0
    t0 = time.time()
    for epoch in range(int(max_epochs)):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = torch.mean((out - Ytr[idx]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                val = float(torch.mean((model(Xva) - Yva) ** 2))
            if val < best_val - 1e-8:
                best_val = val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def predict_windows(windows):
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), 256):
                xb = torch.from_numpy(np.asarray(windows[i:i + 256], dtype=np.float32))
                out.append(model(xb).numpy())
        return np.vstack(out) if out else np.zeros((0, H))

    # one-step forecasts for targets test_start..T-1 are generated at origins target-1
    target_idx = np.arange(train_end, T)
    origin_idx = target_idx - 1
    valid = origin_idx >= (L - 1)
    if np.any(valid):
        wins = np.stack([yz[o - L + 1:o + 1] for o in origin_idx[valid]]).astype(np.float32)
        preds = predict_windows(wins)
        one_step[target_idx[valid]] = preds[:, 0] * sd + mu
    # multi-step at requested origins
    valid_o = [o for o in origins if o >= L - 1]
    if valid_o:
        wins = np.stack([yz[o - L + 1:o + 1] for o in valid_o]).astype(np.float32)
        preds = predict_windows(wins)
        p = preds * sd + mu
        row_of = {o: j for j, o in enumerate(valid_o)}
        for i, o in enumerate(origins):
            if o in row_of:
                multi[i, :] = p[row_of[o]]
    info = dict(L=L, n_windows=n, n_val=n_val, epochs=epoch + 1, best_val=best_val,
                seconds=float(time.time() - t0))
    return one_step, multi, info
