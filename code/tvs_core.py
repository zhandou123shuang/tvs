"""
Core implementation for identifiable time-varying seasonal decomposition.

Model:
    y_t = mu_t + sum_{k=1..K} (a_{k,t} cos(w_k t) + b_{k,t} sin(w_k t)) + eps_t
    mu_t = mu_{t-1} + delta_{t-1} + eta_mu_t
    delta_t = delta_{t-1} + eta_delta_t
    a_{k,t} = a_{k,t-1} + eta_a_t  (random walk; can be switched off for fixed seasonality)

Only numpy is required.
"""
import math
import numpy as np

LOG_2PI = math.log(2.0 * math.pi)


def harmonic_design(T, P, K, t0=0):
    """Return seasonal design matrix S (T, 2K) with cos/sin columns."""
    t = np.arange(t0, t0 + T, dtype=float)
    if K == 0:
        return np.zeros((T, 0))
    cols = []
    for k in range(1, K + 1):
        w = 2.0 * math.pi * k / P
        cols.append(np.cos(w * t))
        # At the Nyquist harmonic (P even, k = P/2) sin(pi t) vanishes;
        # keep only the cosine term so that the basis spans a full period.
        if not (P % 2 == 0 and 2 * k == P):
            cols.append(np.sin(w * t))
    return np.column_stack(cols)


class TVSModel:
    """State-space model with local linear trend and time-varying harmonic seasonality."""

    def __init__(self, P, K, fixed_seasonal=False, damp=1.0):
        self.P = int(P)
        self.K = int(K)
        self.fixed_seasonal = bool(fixed_seasonal)
        self.damp = float(damp)  # optional damping of seasonal coefficients (1 = random walk)
        self.seas_dim = harmonic_design(1, self.P, self.K).shape[1]
        self.d = 2 + self.seas_dim
        self.F = np.eye(self.d)
        self.F[0, 0] = 1.0
        self.F[0, 1] = 1.0
        self.F[1, 1] = 1.0
        for i in range(2, self.d):
            self.F[i, i] = self.damp

    def Q(self, q_mu, q_delta, q_seas):
        Q = np.zeros((self.d, self.d))
        Q[0, 0] = q_mu
        Q[1, 1] = q_delta
        if not self.fixed_seasonal:
            for i in range(2, self.d):
                Q[i, i] = q_seas
        return Q

    def H(self, T, t0=0):
        H = np.zeros((T, self.d))
        H[:, 0] = 1.0
        # column 1 is slope, not observed
        S = harmonic_design(T, self.P, self.K, t0=t0)
        if S.shape[1] > 0:
            H[:, 2:] = S
        return H


def run_filter(y, model, params, robust_c=None, burn=0, return_all=True, prior_var=None):
    """Causal Kalman filter.

    params: dict with q_mu, q_delta, q_seas, r.  Set q_seas=0 for fixed seasonal model.
    robust_c: if not None, Huber/Innovation clipping threshold in std units.
    Returns dict of arrays.
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    d = model.d
    q_mu = float(params["q_mu"])
    q_delta = float(params["q_delta"])
    q_seas = float(params["q_seas"])
    r = float(params["r"])

    F = model.F
    Q = model.Q(q_mu, q_delta, q_seas)
    H = model.H(T)
    Ft = F.T

    # Diffuse prior scale: use only the initial 30 observations (strictly causal).
    # Previously this used the full-series variance; the future-perturbation test
    # exposed that as a subtle look-ahead leak for short/local-level models.
    if prior_var is None:
        k0 = min(30, T)
        v_data = np.nanvar(y[:k0]) if T > 1 else 1.0
    else:
        v_data = float(prior_var)
    if not np.isfinite(v_data) or v_data <= 0:
        v_data = 1.0
    P = np.zeros((d, d))
    P[0, 0] = 100.0 * v_data
    if d > 1:
        P[1, 1] = 10.0 * v_data
    for i in range(2, d):
        P[i, i] = 100.0 * v_data
    x = np.zeros(d)

    x_filt = np.zeros((T, d)) if return_all else None
    P_filt = np.zeros((T, d, d)) if return_all else None
    x_pred_arr = np.zeros((T, d)) if return_all else None
    P_pred_arr = np.zeros((T, d, d)) if return_all else None
    pred_mean = np.zeros(T)
    pred_var = np.zeros(T)
    loglik = np.zeros(T)
    resid = np.zeros(T)
    I = np.eye(d)
    total_ll = 0.0

    for t in range(T):
        x_pred = F @ x
        P_pred = F @ P @ Ft + Q
        h = H[t]
        hp = h @ P_pred              # row vector h^T P_pred
        S0 = float(hp @ h + r)
        if S0 <= 0 or not np.isfinite(S0):
            S0 = 1e-12
        yt = y[t]
        pred_mean[t] = float(h @ x_pred)
        pred_var[t] = S0
        if np.isnan(yt):
            x = x_pred
            P = P_pred
            resid[t] = np.nan
            loglik[t] = 0.0
            if return_all:
                x_filt[t] = x
                P_filt[t] = P
                x_pred_arr[t] = x_pred
                P_pred_arr[t] = P_pred
            continue
        vt = float(yt - pred_mean[t])
        resid[t] = vt
        R_eff = r
        if robust_c is not None:
            z = abs(vt) / math.sqrt(S0)
            if z > robust_c:
                R_eff = r * (z / robust_c) ** 2
        S = float(hp @ h + R_eff)
        if S <= 0 or not np.isfinite(S):
            S = 1e-12
        Pht = hp                      # P_pred @ h as row (symmetric)
        K = Pht / S
        x = x_pred + K * vt
        IKH = I - np.outer(K, h)
        P = IKH @ P_pred @ IKH.T + np.outer(K, K) * R_eff
        P = 0.5 * (P + P.T)
        ll = -0.5 * (LOG_2PI + math.log(S) + vt * vt / S)
        loglik[t] = ll
        if t >= burn:
            total_ll += ll
        if return_all:
            x_filt[t] = x
            P_filt[t] = P
            x_pred_arr[t] = x_pred
            P_pred_arr[t] = P_pred

    out = dict(pred_mean=pred_mean, pred_var=pred_var, loglik=loglik,
               total_loglik=total_ll, resid=resid, burn=burn)
    if return_all:
        out.update(x_filt=x_filt, P_filt=P_filt,
                   x_pred=x_pred_arr, P_pred=P_pred_arr, H=H)
    return out


def smoother(y, model, params, robust_c=None, burn=0):
    """RTS smoother (uses all observations; ex-post, NOT causal)."""
    res = run_filter(y, model, params, robust_c=robust_c, burn=burn, return_all=True)
    T = len(y)
    x_f = res["x_filt"]
    P_f = res["P_filt"]
    x_p = res["x_pred"]
    P_p = res["P_pred"]
    x_s = x_f.copy()
    P_s = P_f.copy()
    F = model.F
    for t in range(T - 2, -1, -1):
        Pp = P_p[t + 1]
        J = P_f[t] @ F.T @ np.linalg.pinv(Pp)
        x_s[t] = x_f[t] + J @ (x_s[t + 1] - x_p[t + 1])
        P_s[t] = P_f[t] + J @ (P_s[t + 1] - Pp) @ J.T
    res["x_smooth"] = x_s
    res["P_smooth"] = P_s
    return res


def components_from_state(x, H):
    """Return mu, seasonal, fitted for state array x (T,d)."""
    mu = x[:, 0]
    if x.shape[1] > 2:
        seas = H[:, 2:] @ x[:, 2:].T if False else np.sum(H[:, 2:] * x[:, 2:], axis=1)
    else:
        seas = np.zeros(len(x))
    return mu, seas, mu + seas


def fit_hyperparams(y_train, P, K, fixed_seasonal=False, burn=None, max_iter=90,
                    verbose=False, starts=None, model=None):
    """Fit (q_mu, q_delta, q_seas, r) by marginal likelihood using Nelder-Mead on log10 scale.

    Parameters are searched as multipliers of var(y_train).  Returns a dict of actual variances.
    """
    y = np.asarray(y_train, dtype=float)
    y = y[~np.isnan(y)]
    v = float(np.var(y)) if np.var(y) > 0 else 1.0
    mu0 = float(np.mean(y))
    sd = math.sqrt(v)
    z = (y - mu0) / sd
    if model is None:
        model = TVSModel(P, K, fixed_seasonal=fixed_seasonal)
    if burn is None:
        burn = min(max(2 * P, 10), max(1, len(z) // 5))

    fixed = fixed_seasonal or K == 0

    def unpack(p):
        q_mu = 10.0 ** p[0]
        q_delta = 10.0 ** p[1]
        r = 10.0 ** p[2] if fixed else 10.0 ** p[3]
        q_seas = 0.0 if fixed else 10.0 ** p[2]
        return dict(q_mu=q_mu, q_delta=q_delta, q_seas=q_seas, r=r)

    def obj(p):
        p = np.asarray(p, dtype=float)
        if np.any(p < -11.0) or np.any(p > 2.0):
            return 1e12
        params = unpack(p)
        try:
            res = run_filter(z, model, params, burn=burn, return_all=False)
            ll = res["total_loglik"]
            if not np.isfinite(ll):
                return 1e12
            return -ll
        except Exception:
            return 1e12

    if starts is None:
        if fixed:
            starts = [np.array([-4.0, -6.0, -1.0]), np.array([-2.0, -4.0, -1.5])]
        else:
            starts = [np.array([-4.0, -6.0, -4.0, -1.0]),
                      np.array([-2.0, -4.0, -2.0, -1.5])]
    best_p = None
    best_f = None
    for p0 in starts:
        p, f = nelder_mead(obj, p0, step=1.0, max_iter=max_iter, tol=1e-3)
        if best_f is None or f < best_f:
            best_f = f
            best_p = p
    params = unpack(best_p)
    if fixed:
        params["q_seas"] = 0.0
    out = {k: float(vv) * v for k, vv in params.items()}
    out["_loglik"] = float(-best_f)
    out["_p"] = [float(x) for x in best_p]
    if verbose:
        print("fit", P, K, fixed_seasonal, out)
    return out


def nelder_mead(f, x0, step=0.6, max_iter=120, tol=1e-4):
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    simplex = [x0.copy()]
    for i in range(n):
        x = x0.copy()
        x[i] += step
        simplex.append(x)
    fvals = [f(x) for x in simplex]
    for it in range(max_iter):
        idx = np.argsort(fvals)
        simplex = [simplex[i] for i in idx]
        fvals = [fvals[i] for i in idx]
        if np.max(np.abs(simplex[-1] - simplex[0])) < tol and abs(fvals[-1] - fvals[0]) < tol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1])
        fr = f(xr)
        if fr < fvals[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe = f(xe)
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            if fr < fvals[-1]:
                xc = centroid + 0.5 * (xr - centroid)
            else:
                xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            if fc < min(fr, fvals[-1]):
                simplex[-1], fvals[-1] = xc, fc
            else:
                for j in range(1, n + 1):
                    simplex[j] = simplex[0] + 0.5 * (simplex[j] - simplex[0])
                    fvals[j] = f(simplex[j])
    idx = int(np.argmin(fvals))
    return simplex[idx], fvals[idx]


# ----------------------------- baselines -----------------------------

def seasonal_naive_forecasts(y, P, test_start):
    y = np.asarray(y, dtype=float)
    T = len(y)
    pred = np.full(T, np.nan)
    for t in range(test_start, T):
        if t - P >= 0:
            pred[t] = y[t - P]
        else:
            pred[t] = y[t - 1]
    return pred


def dhr_sliding_forecasts(y, P, K, test_start, window):
    """Sliding-window dynamic harmonic regression: y_t = b0 + b1 t + harmonics.

    For every t in [test_start, T), fit OLS using observations in [max(0,t-window), t)
    and forecast y_t.  Strictly causal.
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    pred = np.full(T, np.nan)
    S_all = harmonic_design(T, P, K, t0=0)
    tt = np.arange(T, dtype=float)
    for t in range(test_start, T):
        s = max(0, t - window)
        if t - s < 2 + 2 * K + 2:
            pred[t] = y[t - 1] if t > 0 else 0.0
            continue
        X = np.column_stack([np.ones(t - s), tt[s:t], S_all[s:t]])
        yv = y[s:t]
        mask = ~np.isnan(yv)
        if np.sum(mask) < X.shape[1] + 1:
            pred[t] = np.nanmean(yv) if np.any(mask) else y[t - 1]
            continue
        Xm = X[mask]
        yvm = yv[mask]
        coef, *_ = np.linalg.lstsq(Xm, yvm, rcond=None)
        xt = np.concatenate([[1.0, float(t)], S_all[t]])
        pred[t] = float(xt @ coef)
    return pred


def mse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean((y_true[m] - y_pred[m]) ** 2))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.mean(np.abs(y_true[m] - y_pred[m])))


def rmse(y_true, y_pred):
    return math.sqrt(mse(y_true, y_pred))


def multistep_kf_forecasts(y, model, params, origins, H, robust_c=None, burn=0):
    """Causal multi-step forecasts from filtered states at each origin.

    Returns means and variances with shape (len(origins), H).
    """
    res = run_filter(y, model, params, robust_c=robust_c, burn=burn, return_all=True)
    x_f = res["x_filt"]
    P_f = res["P_filt"]
    Hmat = model.H(len(y))
    F = model.F
    Q = model.Q(params["q_mu"], params["q_delta"], params["q_seas"])
    r = float(params["r"])
    origins = list(origins)
    means = np.full((len(origins), H), np.nan)
    vars_ = np.full((len(origins), H), np.nan)
    for i, t0 in enumerate(origins):
        x = x_f[t0].copy()
        P = P_f[t0].copy()
        for h in range(1, H + 1):
            idx = t0 + h
            if idx >= len(y):
                break
            x = F @ x
            P = F @ P @ F.T + Q
            hh = Hmat[idx]
            means[i, h - 1] = float(hh @ x)
            vars_[i, h - 1] = float(hh @ P @ hh + r)
    return means, vars_


def dhr_multistep_forecasts(y, P, K, origins, H, window):
    """Sliding-window dynamic harmonic regression multi-step forecasts."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    S_all = harmonic_design(T, P, K, t0=0)
    tt = np.arange(T, dtype=float)
    origins = list(origins)
    means = np.full((len(origins), H), np.nan)
    for i, t0 in enumerate(origins):
        s = max(0, t0 + 1 - window)
        t = t0 + 1
        if t - s < 2 + 2 * K + 2:
            base = y[t0]
            coef = None
        else:
            X = np.column_stack([np.ones(t - s), tt[s:t], S_all[s:t]])
            yv = y[s:t]
            mask = ~np.isnan(yv)
            if np.sum(mask) < X.shape[1] + 1:
                base = np.nanmean(yv) if np.any(mask) else y[t0]
                coef = None
            else:
                coef, *_ = np.linalg.lstsq(X[mask], yv[mask], rcond=None)
                base = None
        for h in range(1, H + 1):
            idx = t0 + h
            if idx >= T:
                break
            if coef is None:
                means[i, h - 1] = base
            else:
                xt = np.concatenate([[1.0, float(idx)], S_all[idx]])
                means[i, h - 1] = float(xt @ coef)
    return means


def crps_gaussian(y, mu, var):
    """Average CRPS for Gaussian predictive distributions."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    var = np.asarray(var, dtype=float)
    m = np.isfinite(y) & np.isfinite(mu) & np.isfinite(var) & (var > 0)
    y = y[m]
    mu = mu[m]
    sigma = np.sqrt(var[m])
    z = (y - mu) / sigma
    Phi = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    phi = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    out = sigma * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))
    return float(np.mean(out))
