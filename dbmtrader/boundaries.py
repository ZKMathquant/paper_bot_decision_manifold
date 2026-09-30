"""The decision boundaries. Everything here is causal: every function that takes a
history uses only rows <= the last row passed in.

B1 VolFlipBoundary   -- RBF-SVM boundary between 'calm' and 'about-to-be-stress' in
                        realized-vol-surface-proxy space (notebook Part 1 / 1.5).
B2 ManifoldMonitor   -- bottleneck autoencoder trained on NORMAL windows only; distance
                        from the learned manifold = anomaly score (notebook Part 2).
B3 ContainmentBoundary -- block-bootstrap survival boundary: the largest book multiplier
                        m* s.t. P(21d max-drawdown >= blow-up fraction) <= eps under a
                        ladder of correlation-break stresses (notebook Part 3).
B4 StatArbBoundary   -- cointegration/OU gates + regime-dependent z entry/exit/stop.
B5 HedgeBoundary     -- min tail-risk (CVaR) hedge over long-only hedge instruments.
"""
import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------- B1
FLIP_FEATURES = ["rv_s", "rv_l", "term", "skew_s", "skew_l", "curv_s", "curv_l", "shock"]

def flip_features_raw(r, rv_s=5, rv_l=63):
    """Realized-vol proxies of the vol-surface diagnostics (notebook Part 1.5), all backward-looking.
    Vol-like columns are in daily-sigma units; they are divided by a causal calm-sigma later."""
    r = pd.Series(r)
    s, l = r.rolling(rv_s).std(), r.rolling(rv_l).std()
    return pd.DataFrame({
        "rv_s": s, "rv_l": l, "term": (l - s) / np.sqrt(rv_l / 252.0),
        "skew_s": -r.rolling(21).skew(), "skew_l": -r.rolling(rv_l).skew(),
        "curv_s": r.rolling(21).kurt() * 0.01, "curv_l": r.rolling(rv_l).kurt() * 0.01,
        "shock": r.rolling(rv_s).sum()}, index=r.index)

_VOL_COLS = ["rv_s", "rv_l", "term", "shock"]

def normalize_flip(F, calm_sigma):
    G = F.copy()
    G[_VOL_COLS] = G[_VOL_COLS] / calm_sigma
    return G[FLIP_FEATURES]

def calm_sigma_of(r, min_obs=250):
    """Causal 'calm' daily sigma: std of returns on days whose trailing 21d vol is below the median."""
    r = pd.Series(r).dropna()
    rv = r.rolling(21).std().shift(1)
    calm = r[(rv <= rv.median()) & rv.notna()]
    return float(calm.std()) if len(calm) >= min_obs else float(r.std())

def simulate_regime_returns(cfg, rng):
    f = cfg["flip"]
    n = f["sim_len"]
    reg = np.zeros(n, dtype=int)
    u = rng.random(n)
    for t in range(1, n):
        reg[t] = int(u[t] < f["sim_p_c2s"]) if reg[t - 1] == 0 else int(u[t] >= f["sim_p_s2c"])
    vol = np.where(reg == 1, f["sim_vol"][1], f["sim_vol"][0])
    jp = np.where(reg == 1, f["sim_jump_p"][1], f["sim_jump_p"][0])
    jsd = np.where(reg == 1, f["sim_jump_sd"][1], f["sim_jump_sd"][0])
    drift = np.where(reg == 1, f["sim_drift"][1], f["sim_drift"][0])
    ret = rng.normal(drift, vol) + (rng.random(n) < jp) * rng.normal(-0.5 * jsd, jsd)
    return ret, reg

class VolFlipBoundary:
    """P(stress within `horizon` days | vol-surface-proxy features). Trained ONCE on simulated
    regime-switching paths in calm-sigma units, so it is scale-free and re-usable across
    walk-forward refits; the only data-dependent piece is calm_sigma (fit causally)."""
    def __init__(self, cfg):
        self.cfg, self.model, self.scaler, self.sim_auc = cfg, None, None, None

    def train(self, seed=None):
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import roc_auc_score
        cfg = self.cfg; f = cfg["flip"]; rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
        Xs, ys = [], []
        for _ in range(f["n_sim_paths"]):
            r, reg = simulate_regime_returns(cfg, rng)
            F = normalize_flip(flip_features_raw(r, f["rv_short"], f["rv_long"]), f["sim_vol"][0])
            h = f["horizon_days"]
            y = pd.Series(reg).rolling(h + 1).max().shift(-h).values     # stress in [t, t+h]
            ok = F.notna().all(axis=1).values & ~np.isnan(y)
            Xs.append(F.values[ok]); ys.append(y[ok])
        X, y = np.vstack(Xs), np.concatenate(ys).astype(int)
        # random subsample keeps the SVM tractable (class ratio preserved in expectation)
        idx = rng.permutation(len(y))[: f["max_train"] * 2]
        X, y = X[idx], y[idx]
        cut = int(len(y) * 0.8)
        self.scaler = StandardScaler().fit(X[:cut])
        m = SVC(kernel="rbf", C=f["svm_C"], gamma=f["svm_gamma"], probability=True,
                random_state=cfg["seed"]).fit(self.scaler.transform(X[:cut][: f["max_train"]]), y[:cut][: f["max_train"]])
        p = m.predict_proba(self.scaler.transform(X[cut:]))[:, 1]
        self.sim_auc = float(roc_auc_score(y[cut:], p)) if len(set(y[cut:])) == 2 else float("nan")
        self.model = m
        return self

    def prob(self, F_norm):
        """Row-wise P(flip). NaN rows -> NaN."""
        out = pd.Series(np.nan, index=F_norm.index)
        ok = F_norm.notna().all(axis=1)
        if ok.any():
            out[ok] = self.model.predict_proba(self.scaler.transform(F_norm[ok].values))[:, 1]
        return out

    def margin(self, F_norm):
        """Signed distance to the decision boundary (SVM decision function; >0 = stress side)."""
        out = pd.Series(np.nan, index=F_norm.index)
        ok = F_norm.notna().all(axis=1)
        if ok.any():
            out[ok] = self.model.decision_function(self.scaler.transform(F_norm[ok].values))
        return out

# ----------------------------------------------------------------------------- B2
def manifold_inputs(R, ref_vol_span=21):
    """Vol-normalised return vectors: z_t = R_t / sigma_ref(t-1), sigma_ref = EWMA vol of the
    equal-weight book. Dividing out vol removes the level, leaving the GEOMETRY (correlation /
    dispersion structure) for the autoencoder, so B2 is not just a second vol detector."""
    ew = R.mean(axis=1)
    sig = ew.ewm(span=ref_vol_span, min_periods=ref_vol_span).std().shift(1)
    return R.div(sig, axis=0).clip(-8, 8)

def windows(Z, W):
    """Stacked (T-W+1, W*N) windows; row i uses days i..i+W-1 and is stamped with the LAST day."""
    v = Z.values
    n, k = v.shape
    if n < W:
        return np.empty((0, W * k)), Z.index[:0]
    idx = np.arange(W)[None, :] + np.arange(n - W + 1)[:, None]
    return v[idx].reshape(n - W + 1, W * k), Z.index[W - 1:]

class ManifoldMonitor:
    def __init__(self, cfg):
        self.cfg, self.cols, self.scaler, self.ae = cfg, None, None, None
        self.q_lo = self.q_hi = None
        self.train_latent_bg = None   # cached 2D projection of the training windows, for plotting only

    def fit(self, R, vol_ref):
        """R: DataFrame of core-asset daily returns (<= fit date). vol_ref: SPY trailing 63d vol
        used ONLY to define 'normal' windows (the calmest normal_quantile of them)."""
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        c = self.cfg["manifold"]; W = c["window"]
        R = R.dropna(axis=1, how="any") if R.dropna(how="all").isna().any().any() else R
        self.cols = list(R.columns)
        Z = manifold_inputs(R)
        X, idx = windows(Z.dropna(), W)
        if len(X) < 300:
            self.ae = None; return self
        vr = vol_ref.reindex(idx)
        normal = (vr <= vr.quantile(c["normal_quantile"])).values
        Xn = X[normal]
        cut = int(len(Xn) * 0.75)                       # last 25% of normal windows: honest calibration set
        self.scaler = StandardScaler().fit(Xn[:cut])
        ae = MLPRegressor(hidden_layer_sizes=(c["hidden"], c["latent"], c["hidden"]), activation="tanh",
                          alpha=c["l2"], max_iter=c["epochs"], random_state=self.cfg["seed"], tol=1e-6)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ae.fit(self.scaler.transform(Xn[:cut]), self.scaler.transform(Xn[:cut]))
        self.ae = ae
        try:
            self.train_latent_bg = self.latent(Xn[:cut])[:, :2]
        except Exception:
            self.train_latent_bg = None
        e_cal = self._err(Xn[cut:])
        self.q_lo = float(np.quantile(np.log(e_cal + 1e-12), c["err_pctile_lo"]))
        self.q_hi = float(np.quantile(np.log(e_cal + 1e-12), c["err_pctile_hi"]))
        if self.q_hi - self.q_lo < 0.2:
            self.q_hi = self.q_lo + 0.2
        return self

    def _err(self, X):
        Xs = self.scaler.transform(X)
        return ((self.ae.predict(Xs) - Xs) ** 2).mean(axis=1)

    def latent(self, X):
        """Encoder activations at the bottleneck (layer 2 of 3 hidden)."""
        a = self.scaler.transform(X)
        for i in range(2):
            a = np.tanh(a @ self.ae.coefs_[i] + self.ae.intercepts_[i])
        return a

    def score(self, R):
        """Per-day off-manifold score in [0,1] (NaN until enough history / if untrained)."""
        c = self.cfg["manifold"]
        out = pd.Series(np.nan, index=R.index, name="manifold")
        if self.ae is None:
            return out
        Z = manifold_inputs(R[self.cols])
        X, idx = windows(Z.dropna(), c["window"])
        if len(X) == 0:
            return out
        e = np.log(self._err(X) + 1e-12)
        s = np.clip((e - self.q_lo) / (self.q_hi - self.q_lo), 0.0, 1.0)
        out.loc[idx] = s
        return out

# ----------------------------------------------------------------------------- B3
class ContainmentBoundary:
    """Survival manifold of the *current book*. For a book with weights w (fractions of capital),
    a bootstrapped H-day path has cumulative P&L  C_t = sum_{s<=t} w.r_s  (additive, same as the
    notebook's cum_pnl). The book multiplier m blows up on that path iff  m * (-min_t C_t) >= f,
    so the path's CRITICAL multiplier is  m_i = f / (-min_t C_t)  and
        P(blow-up at m) = P(m_i <= m)   =>   m*(eps) = eps-quantile of {m_i}   (closed form, no grid).
    Blocks are drawn with kernel weights on |log(rv_block/rv_now)| so the bootstrap is
    conditional on the current vol regime; correlation-break stress c in [0,1] pulls each risk
    asset's standardised return toward the cross-sectional mean."""
    def __init__(self, cfg):
        self.cfg = cfg["contain"]; self.seed = cfg["seed"]

    def _paths(self, R, vol_proxy, vol_now, c, no_break, rng):
        k = self.cfg; H, b = k["horizon_days"], k["block"]
        R = R.iloc[-k["lookback_days"]:]
        v = R.values.copy()
        if c > 0:
            sd = np.nanstd(v, axis=0) + 1e-12
            z = v / sd
            mask = np.array([not nb for nb in no_break])
            zbar = np.nanmean(z[:, mask], axis=1, keepdims=True)
            zbar = zbar / (np.nanstd(zbar) + 1e-12)          # unit variance: else 'corr->1' would SHRINK risk
            z2 = z.copy(); z2[:, mask] = (1 - c) * z[:, mask] + c * zbar
            v = z2 * sd
        n = len(v) - b
        vp = vol_proxy.reindex(R.index).values
        starts = np.arange(n)
        w = np.exp(-np.abs(np.log((vp[starts] + 1e-9) / (vol_now + 1e-9))) / 0.5)
        w = np.where(np.isfinite(w), w, 0.0)
        w = w / w.sum() if w.sum() > 0 else np.ones(n) / n
        nb = int(np.ceil(H / b))
        st = rng.choice(n, size=(k["n_paths"], nb), p=w)
        idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(k["n_paths"], nb * b)[:, :H]
        return v[idx]                                         # (paths, H, N)

    def critical_multipliers(self, R, w, vol_proxy, vol_now, c, no_break, seed_off=0):
        rng = np.random.default_rng(self.seed + seed_off)
        P = self._paths(R, vol_proxy, vol_now, c, no_break, rng)
        cum = np.cumsum(np.nan_to_num(P) @ w, axis=1)
        worst = np.maximum(-cum.min(axis=1), 1e-9)
        return self.cfg["blowup_frac"] / worst, cum

    def boundary(self, R, w, vol_proxy, vol_now, no_break, capital=None):
        """Returns dict(m_star, by_c={c: m*_c}, binding_c, cvar95_at_1, margin_cap)."""
        k = self.cfg
        w = np.asarray(w, dtype=float)
        if not np.any(np.abs(w) > 1e-12):
            return dict(m_star=np.inf, by_c={}, binding_c=None, cvar95=0.0, margin_cap=self._margin_cap(capital))
        by_c = {}
        for j, c in enumerate(k["corr_break_grid"]):
            eps_c = k["eps"] * (1 + 2 * c)                   # tolerance ladder: extreme scenarios tolerated less strictly
            m, cum = self.critical_multipliers(R, w, vol_proxy, vol_now, c, no_break, seed_off=j)
            by_c[c] = float(np.quantile(m, eps_c))
        binding = min(by_c, key=by_c.get)
        term = cum[:, -1]
        cvar95 = float(-np.mean(np.sort(term)[: max(1, int(0.05 * len(term)))]))
        return dict(m_star=by_c[binding], by_c=by_c, binding_c=binding, cvar95=cvar95,
                    margin_cap=self._margin_cap(capital))

    def _margin_cap(self, capital):
        """Max gross as a multiple of capital. Reg-T initial margin 50% -> 2x. Below the $25k PDT
        line this bot's OWN policy is no margin (1x) -- conservative choice, not a FINRA rule."""
        k = self.cfg
        if capital is not None and capital < k["pdt_capital"]:
            return 1.0
        return min(k["g_max"], 1.0 / k["reg_t_initial"])

    def surface(self, R, w, vol_proxy, vol_now, no_break):
        """P(blow-up) over (multiplier g, correlation-break c): the survival manifold as a DataFrame."""
        rows = {}
        for j, c in enumerate(self.cfg["corr_break_grid"]):
            m, _ = self.critical_multipliers(R, np.asarray(w, float), vol_proxy, vol_now, c, no_break, seed_off=j)
            rows[c] = [float(np.mean(m <= g)) for g in self.cfg["grid_g"]]
        return pd.DataFrame(rows, index=list(self.cfg["grid_g"])).rename_axis("multiplier").rename_axis("corr_break", axis=1)

# ----------------------------------------------------------------------------- B4
def fit_pair(la, lb, cfg_arb):
    """OLS hedge ratio on log prices + ADF + OU half-life. la, lb: aligned trailing log-prices."""
    from statsmodels.tsa.stattools import adfuller
    x = np.column_stack([np.ones(len(lb)), lb.values])
    coef, *_ = np.linalg.lstsq(x, la.values, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    s = la.values - alpha - beta * lb.values
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = float(adfuller(s, maxlag=1, regression="c", autolag=None)[1])
    except Exception:
        adf_p = 1.0
    ds, sl = np.diff(s), s[:-1] - s[:-1].mean()
    phi = float(np.dot(sl, s[1:] - s[1:].mean()) / max(np.dot(sl, sl), 1e-12))
    hl = float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else np.inf
    ok = (adf_p <= cfg_arb["adf_p_max"]) and (cfg_arb["hl_min"] <= hl <= cfg_arb["hl_max"]) and beta > 0
    return dict(alpha=alpha, beta=beta, mu=float(s.mean()), sd=float(s.std() + 1e-12),
                adf_p=adf_p, half_life=hl, ok=bool(ok))

def pair_step(z, pos, mult, cfg_arb, locked=False):
    """Boundary state machine on the z-score. pos in {-1 (short spread),0,+1 (long spread)}.
    Entry boundary widens with regime (mult); |z|>=z_stop is a structural-break stop."""
    ze, zx, zs = cfg_arb["z_entry"] * mult, cfg_arb["z_exit"], cfg_arb["z_stop"]
    if abs(z) >= zs:
        return 0, True                                        # stop + lockout until refit passes again
    if pos == 0:
        if locked:
            return 0, True
        if z <= -ze:
            return +1, False
        if z >= ze:
            return -1, False
        return 0, False
    if abs(z) <= zx or (pos == +1 and z >= zx) or (pos == -1 and z <= -zx):
        return 0, False                                       # mean-reversion complete
    return pos, False

def pair_weights(a, b, pos, beta, gross, allow_short):
    """Spread return = r_a - beta*r_b. pos=+1 long a / short b. If shorting is off, express
    only the long leg at half size (an honest half-arb that keeps market beta)."""
    if pos == 0:
        return {}
    g = gross / (1.0 + beta)
    if allow_short:
        return {a: pos * g, b: -pos * beta * g}
    return {a: g * 0.5} if pos == +1 else {b: beta * g * 0.5}

# ----------------------------------------------------------------------------- B5
def _cvar_loss(r, q):
    k = max(1, int(np.floor(q * len(r))))
    return float(-np.sort(r)[:k].mean())

class HedgeBoundary:
    """h* = argmin_h  CVaR_q(r_core + sum_k h_k r_k) - lam*mean(...)  s.t. h>=0, sum h <= cap,
    over long-only hedge instruments, by coordinate descent on a grid (2 sweeps). The hedge
    *intensity* multiplier from the regime score is applied by the caller."""
    def __init__(self, cfg):
        self.c = cfg["hedge"]

    def solve(self, r_core, H, lam=0.5):
        c = self.c
        n = min(len(r_core), c["lookback"])
        rc, Hm = np.asarray(r_core)[-n:], np.asarray(H)[-n:]
        h = np.zeros(Hm.shape[1])
        def obj(hh):
            p = rc + Hm @ hh
            return _cvar_loss(p, c["tail_q"]) - lam * p.mean()
        best = obj(h)
        for _ in range(2):
            for k in range(Hm.shape[1]):
                for g in c["grid"]:
                    g = g * c["max_hedge"]
                    t = h.copy(); t[k] = g
                    if t.sum() > c["max_hedge"] + 1e-12:
                        continue
                    o = obj(t)
                    if o < best - 1e-12:
                        best, h = o, t
        return h, best

    def intensity(self, score):
        c = self.c
        return float(np.clip((score - c["on_score"]) / (c["full_score"] - c["on_score"]), 0, 1))
