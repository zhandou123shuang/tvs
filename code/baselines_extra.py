"""Additional baselines and evaluation utilities (pure numpy).

- Additive Holt-Winters / ETS with damped trend and additive seasonality (causal).
- DLinear-style decomposition + linear model, trained in closed form with ridge regression.
- Causal period estimator based on the periodogram of a linearly detrended series.
- Diebold-Mariano test with Newey-West HAC variance and Fisher/Stouffer combination.
"""
import math
import numpy as np
from statistics import NormalDist

from tvs_core import nelder_mead, mse, mae


# ----------------------------- Holt-Winters / ETS -----------------------------

def hw_run(y, P, alpha, beta, gamma, phi):
    """Run additive Holt-Winters with damped trend. Causal one-step predictions.

    State at origin t (after observing y_t) is available in returned paths.
    Predictions pred[t] are made before observing y_t using data up to t-1.
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    pred = np.full(T, np.nan)
    l_path = np.zeros(T)
    b_path = np.zeros(T)
    s_path = np.zeros((T, P))
    if T == 0:
        return pred, l_path, b_path, s_path
    if T < P:
        l = float(np.nanmean(y))
        b = 0.0
        s = np.zeros(P)
    else:
        l = float(np.nanmean(y[:P]))
        if T >= 2 * P:
            nxt = np.nanmean(y[P:2 * P])
            b = float((nxt - l) / P) if np.isfinite(nxt) else 0.0
        else:
            b = 0.0
        s = np.nan_to_num(y[:P] - l)
    l_path[:min(P, T)] = l
    b_path[:min(P, T)] = b
    if T >= P:
        s_path[:P, :] = s
    for t in range(P, T):
        phase = t % P
        yhat = l + phi * b + s[phase]
        pred[t] = yhat
        if not np.isfinite(y[t]):
            l_path[t] = l
            b_path[t] = b
            s_path[t, :] = s
            continue
        yt = y[t]
        l_new = alpha * (yt - s[phase]) + (1.0 - alpha) * (l + phi * b)
        b_new = beta * (l_new - l) + (1.0 - beta) * phi * b
        s[phase] = gamma * (yt - l_new) + (1.0 - gamma) * s[phase]
        l, b = l_new, b_new
        l_path[t] = l
        b_path[t] = b
        s_path[t, :] = s
    return pred, l_path, b_path, s_path


def fit_hw_params(y_train, P, max_iter=80):
    y = np.asarray(y_train, dtype=float)
    if len(y) < 2 * P + 2:
        return np.array([0.2, 0.05, 0.1, 0.95])

    def obj(p):
        a, b, g, phi = p
        if not (0.001 <= a <= 0.999 and 0.0 <= b <= 0.999 and 0.0 <= g <= 0.999 and 0.5 <= phi <= 1.0):
            return 1e18
        pred, _, _, _ = hw_run(y, P, a, b, g, phi)
        m = np.isfinite(y[P:]) & np.isfinite(pred[P:])
        if np.sum(m) < 5:
            return 1e18
        return float(np.sum((y[P:][m] - pred[P:][m]) ** 2))

    starts = [np.array([0.2, 0.05, 0.1, 0.95]), np.array([0.5, 0.05, 0.3, 0.95])]
    best_p, best_f = None, None
    for s in starts:
        p, f = nelder_mead(obj, s, step=0.1, max_iter=max_iter, tol=1e-4)
        if best_f is None or f < best_f:
            best_f, best_p = f, p
    return best_p


def holtwinters_forecasts(y, P, test_start, H, origins, train_end=None, params=None):
    y = np.asarray(y, dtype=float)
    T = len(y)
    if train_end is None:
        train_end = test_start
    if params is None:
        params = fit_hw_params(y[:train_end], P)
    a, b, g, phi = [float(x) for x in params]
    pred, l_path, b_path, s_path = hw_run(y, P, a, b, g, phi)
    origins = list(origins)
    means = np.full((len(origins), H), np.nan)
    for i, t0 in enumerate(origins):
        if t0 < P:
            means[i, :] = np.nan
            continue
        l = l_path[t0]
        bb = b_path[t0]
        s = s_path[t0]
        for h in range(1, H + 1):
            idx = t0 + h
            if idx >= T:
                break
            if phi >= 1.0 - 1e-12:
                phi_sum = float(h)
            else:
                phi_sum = phi * (1.0 - phi ** h) / (1.0 - phi)
            means[i, h - 1] = l + phi_sum * bb + s[idx % P]
    return pred, means, np.array([a, b, g, phi])


# ----------------------------- DLinear-style baseline -----------------------------

def _moving_average(x, k):
    x = np.asarray(x, dtype=float)
    n = len(x)
    k = int(k)
    if k <= 1:
        return x.copy()
    if k % 2 == 0:
        k -= 1
    if k > n:
        k = n if n % 2 == 1 else n - 1
    if k < 3:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones(k) / k
    return np.convolve(xp, ker, mode="valid")[:n]


def _dlinear_features(window, kernel):
    """Normalized lookback window -> features [trend, seasonal, 1], plus (mean, std)."""
    w = np.asarray(window, dtype=float)
    m = float(np.mean(w))
    sd = float(np.std(w))
    if sd < 1e-8:
        sd = 1.0
    xn = (w - m) / sd
    tr = _moving_average(xn, kernel)
    se = xn - tr
    feat = np.concatenate([tr, se, [1.0]])
    return feat, m, sd


def dlinear_forecasts(y, P, test_start, H, origins, lookback=None, ridge=1e-2):
    """DLinear-style model trained by closed-form ridge regression (causal).

    Decomposes each instance-normalized lookback window into moving-average trend
    and residual, then maps both to the next H values.  Training uses only y[:test_start].
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    train_end = test_start
    if lookback is None:
        lookback = min(max(2 * P, 12), max(8, train_end - H - 5))
    L = int(max(4, min(lookback, train_end - H - 4)))
    # keep enough training windows for very short series
    if train_end - H - L < 20:
        L = int(max(4, min(L, train_end - H - 20)))
    kernel = int(min(25, L if L % 2 == 1 else L - 1))
    if kernel < 3:
        kernel = 3

    Xs, Ys = [], []
    for t in range(L - 1, train_end - H):
        window = y[t - L + 1:t + 1]
        target = y[t + 1:t + H + 1]
        if len(target) < H or not np.all(np.isfinite(window)) or not np.all(np.isfinite(target)):
            continue
        feat, m, sd = _dlinear_features(window, kernel)
        Xs.append(feat)
        Ys.append((target - m) / sd)
    pred = np.full(T, np.nan)
    means = np.full((len(list(origins)), H), np.nan)
    if len(Xs) < 5:
        # fallback: seasonal naive / last value
        for t in range(test_start, T):
            pred[t] = y[t - 1] if t > 0 else np.nan
        for i, t0 in enumerate(origins):
            for h in range(1, H + 1):
                if t0 + h < T:
                    means[i, h - 1] = y[t0]
        return pred, means, None
    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    D = X.shape[1]
    XtX = X.T @ X
    reg = ridge * max(1, len(X))
    XtX = XtX + reg * np.eye(D)
    XtX[-1, -1] -= reg  # do not penalize bias much (small effect)
    try:
        W = np.linalg.solve(XtX, X.T @ Y)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(XtX, X.T @ Y, rcond=None)[0]

    def predict_from_origin(t):
        window = y[t - L + 1:t + 1]
        if t < L - 1 or not np.all(np.isfinite(window)):
            return np.full(H, np.nan)
        feat, m, sd = _dlinear_features(window, kernel)
        out = feat @ W
        return m + sd * out

    for t in range(test_start, T):
        # one-step forecast for target t uses origin t-1
        origin = t - 1
        if origin < L - 1:
            pred[t] = y[t - 1] if t > 0 else np.nan
        else:
            f = predict_from_origin(origin)
            pred[t] = f[0]
    origins = list(origins)
    for i, t0 in enumerate(origins):
        f = predict_from_origin(t0)
        for h in range(1, H + 1):
            if t0 + h < T and np.isfinite(f[h - 1]):
                means[i, h - 1] = f[h - 1]
        if not np.isfinite(means[i, 0]):
            means[i, :] = y[t0] if t0 >= 0 else np.nan
    return pred, means, W


# ----------------------------- simple MLP baseline -----------------------------

def _mlp_forward(X, Ws, bs):
    acts = [X]
    h = X
    for i in range(len(Ws) - 1):
        h = h @ Ws[i] + bs[i]
        h = np.maximum(h, 0.0)
        acts.append(h)
    out = h @ Ws[-1] + bs[-1]
    acts.append(out)
    return out, acts


def mlp_forecasts(y, P, test_start, H, origins, lookback=None, hidden=(64, 32),
                  epochs=250, lr=0.003, wd=1e-4, seed=0):
    """One-hidden/two-hidden-layer MLP trained with Adam on standardized windows.

    Returns predictions in the same format as DLinear.  For very small training
    sets (<12 windows) returns NaN predictions (reported as unavailable).
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    train_end = test_start
    if lookback is None:
        lookback = min(max(2 * P, 12), max(8, train_end - H - 5))
    L = int(max(4, min(lookback, train_end - H - 4)))
    if train_end - H - L < 20:
        L = int(max(4, min(L, train_end - H - 20)))
    Xs, Ys = [], []
    for t in range(L - 1, train_end - H):
        window = y[t - L + 1:t + 1]
        target = y[t + 1:t + H + 1]
        if len(target) < H or not np.all(np.isfinite(window)) or not np.all(np.isfinite(target)):
            continue
        m = float(np.mean(window))
        sd = float(np.std(window))
        if sd < 1e-8:
            sd = 1.0
        Xs.append((window - m) / sd)
        Ys.append((target - m) / sd)
    origins = list(origins)
    pred = np.full(T, np.nan)
    means = np.full((len(origins), H), np.nan)
    if len(Xs) < 12:
        return pred, means, None
    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    N, L2 = X.shape
    rng = np.random.default_rng(seed)
    dims = [L2] + list(hidden) + [H]
    Ws, bs = [], []
    for din, dout in zip(dims[:-1], dims[1:]):
        Ws.append(rng.normal(0.0, math.sqrt(2.0 / din), size=(din, dout)))
        bs.append(np.zeros(dout))
    mW = [np.zeros_like(w) for w in Ws]
    vW = [np.zeros_like(w) for w in Ws]
    mb = [np.zeros_like(b) for b in bs]
    vb = [np.zeros_like(b) for b in bs]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for ep in range(1, int(epochs) + 1):
        out, acts = _mlp_forward(X, Ws, bs)
        err = out - Y
        loss = np.mean(err * err)
        g = (2.0 / err.size) * err
        gWs = [None] * len(Ws)
        gbs = [None] * len(bs)
        for i in range(len(Ws) - 1, -1, -1):
            gWs[i] = acts[i].T @ g + wd * Ws[i]
            gbs[i] = np.sum(g, axis=0)
            if i > 0:
                g = (g @ Ws[i].T) * (acts[i] > 0.0)
        for i in range(len(Ws)):
            mW[i] = beta1 * mW[i] + (1 - beta1) * gWs[i]
            vW[i] = beta2 * vW[i] + (1 - beta2) * (gWs[i] ** 2)
            mb[i] = beta1 * mb[i] + (1 - beta1) * gbs[i]
            vb[i] = beta2 * vb[i] + (1 - beta2) * (gbs[i] ** 2)
            mw_hat = mW[i] / (1 - beta1 ** ep)
            vw_hat = vW[i] / (1 - beta2 ** ep)
            mb_hat = mb[i] / (1 - beta1 ** ep)
            vb_hat = vb[i] / (1 - beta2 ** ep)
            Ws[i] = Ws[i] - lr * mw_hat / (np.sqrt(vw_hat) + eps)
            bs[i] = bs[i] - lr * mb_hat / (np.sqrt(vb_hat) + eps)
    def predict_origin(t):
        window = y[t - L + 1:t + 1]
        if t < L - 1 or not np.all(np.isfinite(window)):
            return np.full(H, np.nan)
        m = float(np.mean(window))
        sd = float(np.std(window))
        if sd < 1e-8:
            sd = 1.0
        xn = (window - m) / sd
        out, _ = _mlp_forward(xn.reshape(1, -1), Ws, bs)
        return m + sd * out[0]
    for t in range(test_start, T):
        origin = t - 1
        if origin < L - 1:
            pred[t] = y[t - 1] if t > 0 else np.nan
        else:
            pred[t] = predict_origin(origin)[0]
    for i, t0 in enumerate(origins):
        f = predict_origin(t0)
        for h in range(1, H + 1):
            if t0 + h < T and np.isfinite(f[h - 1]):
                means[i, h - 1] = f[h - 1]
        if not np.isfinite(means[i, 0]):
            means[i, :] = y[t0] if t0 >= 0 else np.nan
    return pred, means, (Ws, bs)


# ----------------------------- period estimation -----------------------------

def estimate_period(y, pmin=2, pmax=None):
    """Estimate a dominant period by periodogram of a linearly detrended series."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    T = len(y)
    if T < 8 or pmin < 2:
        return pmin
    if pmax is None:
        pmax = max(pmin + 1, T // 3)
    pmax = int(max(pmin + 1, min(pmax, T // 3)))
    t = np.arange(T, dtype=float)
    try:
        coef = np.polyfit(t, y, 1)
        x = y - np.polyval(coef, t)
    except Exception:
        x = y - np.mean(y)
    w = np.hanning(T)
    X = np.fft.rfft(x * w)
    freq = np.fft.rfftfreq(T, d=1.0)
    power = np.abs(X) ** 2
    mask = (freq >= 1.0 / pmax) & (freq <= 1.0 / pmin)
    if not np.any(mask):
        return pmin
    f = freq[mask]
    p = power[mask]
    idx = int(np.argmax(p))
    period = 1.0 / f[idx]
    period = int(round(period))
    return max(pmin, period)


# ----------------------------- Diebold-Mariano test -----------------------------

def dm_test(loss_a, loss_b, lag=None):
    """Diebold-Mariano test for equal predictive accuracy (two-sided).

    loss_a, loss_b: arrays of per-time losses (lower is better).
    Returns (DM statistic, p-value).
    """
    a = np.asarray(loss_a, dtype=float)
    b = np.asarray(loss_b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    n = len(d)
    if n < 5:
        return 0.0, 1.0
    dbar = float(np.mean(d))
    dc = d - dbar
    gamma0 = float(np.mean(dc * dc))
    if lag is None:
        lag = min(max(1, int(round(n ** 0.25))), n // 4)
    var = gamma0
    for k in range(1, int(lag) + 1):
        gk = float(np.mean(dc[k:] * dc[:-k]))
        var += 2.0 * (1.0 - k / (int(lag) + 1.0)) * gk
    if var <= 0 or not np.isfinite(var):
        return 0.0, 1.0
    stat = dbar / math.sqrt(var / n)
    p = 2.0 * (1.0 - NormalDist().cdf(abs(stat)))
    return float(stat), float(p)


def combine_pvalues(pvals, signs):
    """Stouffer combination of independent two-sided p-values with signs."""
    zs = []
    for p, s in zip(pvals, signs):
        p = min(max(float(p), 1e-300), 1.0 - 1e-16)
        q = min(max(p / 2.0, 1e-300), 0.5)
        z = abs(NormalDist().inv_cdf(q))
        zs.append(abs(z) * (1.0 if s >= 0 else -1.0))
    if not zs:
        return 0.0, 1.0
    Z = float(np.sum(zs) / math.sqrt(len(zs)))
    p = 2.0 * (1.0 - NormalDist().cdf(abs(Z)))
    return Z, float(p)
