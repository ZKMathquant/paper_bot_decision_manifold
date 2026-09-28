"""DBMStrategy: turns the boundaries into target portfolio weights.

Pipeline per decision day i (close), using ONLY data with index <= i:
  scores   : P_flip (B1), manifold anomaly (B2), VIX term/level (real implied-vol tell)
  composite: s = weighted mean of available scores            -> regime state via hysteresis machine
  sleeves  : core (vol-targeted momentum) x risk_scale[state]
             arb  (cointegrated pairs; z-boundaries widen with state) x arb_scale[state]
             hedge(min-CVaR long-only hedge; intensity ramps with s)
  contain  : B3 scales the WHOLE book by min(1, m*) so P(21d drawdown>=f) <= eps under corr-break ladder
"""
import numpy as np
import pandas as pd
from .config import UNIVERSE, CANDIDATE_PAIRS, tickers
from .boundaries import (VolFlipBoundary, ManifoldMonitor, ContainmentBoundary, HedgeBoundary,
                         flip_features_raw, normalize_flip, calm_sigma_of, fit_pair, pair_step, pair_weights)

STATES = ("CALM", "WATCH", "STRESS", "CRISIS")

class RegimeMachine:
    """Asymmetric: jumps UP immediately to the highest boundary crossed; steps DOWN one level at
    a time only after the score is `hysteresis` below that level's boundary and min_dwell passed."""
    def __init__(self, cfg):
        self.c, self.state, self.dwell = cfg["regime"], 0, 99

    def update(self, s):
        th, hy = self.c["theta"], self.c["hysteresis"]
        up = sum(s >= t for t in th)
        self.dwell += 1
        if up > self.state:
            self.state, self.dwell = up, 0
        elif self.state > 0 and s < th[self.state - 1] - hy and self.dwell >= self.c["min_dwell_days"]:
            self.state -= 1; self.dwell = 0
        return self.state

def vix_score(vix_row):
    """Real implied-vol tell: term-structure inversion (VIX/VIX3M -> 1) and level. Priors, not fitted."""
    if vix_row is None or vix_row.isna().any():
        return np.nan
    v, v3 = float(vix_row.iloc[0]), float(vix_row.iloc[1])
    inv = np.clip((v / v3 - 0.92) / (1.08 - 0.92), 0, 1)
    lvl = np.clip((v - 18.0) / (35.0 - 18.0), 0, 1)
    return 0.5 * inv + 0.5 * lvl

class DBMStrategy:
    def __init__(self, cfg, ablate=(), b1=None):
        self.cfg, self.ablate = cfg, set(ablate)
        self.core = tickers("core"); self.hedges = tickers("hedge")
        self.b1 = b1 or VolFlipBoundary(cfg).train()
        self.b2 = ManifoldMonitor(cfg); self.cb = ContainmentBoundary(cfg); self.hb = HedgeBoundary(cfg)
        self.machine = RegimeMachine(cfg)
        self.pair_fit, self.pair_pos, self.pair_lock, self.h_star, self.last_diag = {}, {}, {}, None, {}
        self.calm_sigma = None

    # ------------------------------------------------------------------ binding / fitting
    def bind(self, px, vix=None):
        self.px = px; self.lp = np.log(px); self.ret = px.pct_change(); self.vix = vix
        self.spy = self.ret["SPY"]
        return self

    def refit(self, i):
        """Refit the data-dependent boundaries on rows <= i (walk-forward)."""
        spy = self.spy.iloc[: i + 1].dropna()
        self.calm_sigma = calm_sigma_of(spy)
        R = self.ret[self.core].iloc[1: i + 1]
        vr = self.spy.rolling(63).std().reindex(R.index)
        self.b2.fit(R, vr)
        self.fit_index = i

    def compute_scores(self, i0, i1):
        """Daily component scores for rows i0..i1 (each row causal). Uses fitted models."""
        idx = self.px.index[i0: i1 + 1]
        c = self.cfg["regime"]
        F = normalize_flip(flip_features_raw(self.spy.iloc[: i1 + 1].dropna(), self.cfg["flip"]["rv_short"],
                                             self.cfg["flip"]["rv_long"]), self.calm_sigma)
        flip = self.b1.prob(F).reindex(idx)
        man = self.b2.score(self.ret[self.core].iloc[1: i1 + 1]).reindex(idx)
        if self.vix is not None:
            vs = self.vix.reindex(idx).apply(vix_score, axis=1)
        else:
            vs = pd.Series(np.nan, index=idx)
        w = pd.DataFrame({"flip": c["w_flip"], "manifold": c["w_manifold"], "vix": c["w_vix"]}, index=idx)
        for a in self.ablate:
            if a in w.columns:
                w[a] = 0.0
        S = pd.DataFrame({"flip": flip, "manifold": man, "vix": vs})
        w = w.where(S.notna(), 0.0)                       # missing component -> weight redistributed
        score = (S.fillna(0) * w).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)
        S["score"] = score
        return S

    # ------------------------------------------------------------------ sleeves
    def _avail(self, cols, i, n):
        win = self.ret[cols].iloc[max(1, i - n + 1): i + 1]
        return [c for c in cols if win[c].notna().all() and len(win) >= n - 1]

    def core_weights(self, i):
        k = self.cfg["core"]
        cols = self._avail(self.core, i, k["mom_lookback"] + k["mom_skip"])
        if len(cols) < 2:
            return {}
        R = self.ret[cols]
        mw = R.iloc[i - k["mom_skip"] - k["mom_lookback"] + 1: i - k["mom_skip"] + 1]
        vol = R.iloc[i - k["vol_lookback"] + 1: i + 1].std()
        t = mw.mean() / (mw.std() + 1e-12) * np.sqrt(len(mw))           # time-series momentum t-stat
        raw = (1.0 / (vol + 1e-9)) * np.clip(t, 0, 2.0)
        if raw.sum() <= 0:
            return {}
        w = raw / raw.sum()
        for _ in range(10):                                              # cap & redistribute
            over = w > k["max_weight"]
            if not over.any():
                break
            ex = (w[over] - k["max_weight"]).sum(); w[over] = k["max_weight"]
            room = ~over & (w < k["max_weight"]); w[room] += ex * w[room] / max(w[room].sum(), 1e-12)
        npos = int((t > 0).sum())
        if npos < k["breadth_floor"]:
            w = w * npos / k["breadth_floor"]
        cov = R.iloc[i - k["vol_lookback"] + 1: i + 1].cov() * 252
        pv = float(np.sqrt(w.values @ cov.values @ w.values))
        scale = min(1.0, k["target_vol"] / max(pv, 1e-9))
        return (w * scale).to_dict()

    def _refit_pairs(self, i):
        a = self.cfg["arb"]; n = a["coint_lookback"]
        self.pair_fit = {}
        for x, y, story in CANDIDATE_PAIRS:
            lx, ly = self.lp[x].iloc[i - n + 1: i + 1], self.lp[y].iloc[i - n + 1: i + 1]
            if lx.isna().any() or ly.isna().any() or i < n:
                continue
            f = fit_pair(lx, ly, a); f["story"] = story; self.pair_fit[(x, y)] = f

    def arb_weights(self, i, state, refit):
        a = self.cfg["arb"]
        if refit or not self.pair_fit and i >= a["coint_lookback"]:
            self._refit_pairs(i)
        mult = self.cfg["regime"]["z_entry_mult"][state]
        out, meta = {}, {}
        for (x, y), f in self.pair_fit.items():
            key = (x, y)
            z = (self.lp[x].iloc[i] - f["alpha"] - f["beta"] * self.lp[y].iloc[i] - f["mu"]) / f["sd"]
            pos, lock = self.pair_pos.get(key, 0), self.pair_lock.get(key, False)
            if not f["ok"]:
                if pos != 0:
                    lock = True                                          # structural-break exit
                pos, lock = 0, lock
            else:
                pos, lock2 = pair_step(z, pos, mult, a, locked=lock)
                lock = lock2 if abs(z) >= a["z_stop"] else (lock and abs(z) > a["z_exit"])
            self.pair_pos[key], self.pair_lock[key] = pos, lock
            meta[key] = dict(z=round(float(z), 2), pos=pos, ok=f["ok"], adf_p=round(f["adf_p"], 3),
                             half_life=round(f["half_life"], 1))
            for t, w in pair_weights(x, y, pos, f["beta"], a["pair_gross"], a["allow_short"]).items():
                out[t] = out.get(t, 0.0) + w
        return out, meta

    def hedge_weights(self, i, w_core, score, refresh):
        h = self.cfg["hedge"]
        if not w_core or "hedge" in self.ablate:
            return {}, 0.0
        inten = self.hb.intensity(score)
        if inten <= 0:
            return {}, 0.0
        hs = self._avail(self.hedges, i, 250)
        hs = [t for t in hs if t != "BIL"]
        if not hs:
            return {}, inten
        if refresh or self.h_star is None or list(self.h_star.keys()) != hs:
            n = min(h["lookback"], i)
            cols = list(w_core)
            wc = np.array([w_core[c] for c in cols])
            rc = self.ret[cols].iloc[i - n + 1: i + 1].fillna(0).values @ wc
            hv, _ = self.hb.solve(rc, self.ret[hs].iloc[i - n + 1: i + 1].fillna(0).values)
            self.h_star = dict(zip(hs, hv))
        return {t: v * inten for t, v in self.h_star.items() if v > 1e-6}, inten

    # ------------------------------------------------------------------ one decision
    def step(self, i, scores_row, capital=None, refresh=True, advance=True, score_floor=None):
        """advance=False evaluates on a COPY of the regime machine (intraday re-scans must not count as
        days for hysteresis). score_floor lets the live intraday-shock breaker raise the score."""
        import copy
        cfg = self.cfg; rg = cfg["regime"]
        s = scores_row["score"]
        s = 0.0 if not np.isfinite(s) else float(s)
        if score_floor is not None:
            s = max(s, float(score_floor))
        machine = self.machine if advance else copy.deepcopy(self.machine)
        state = machine.update(s) if "regime" not in self.ablate else 0
        rs = 1.0 if "regime" in self.ablate else rg["risk_scale"][state]
        as_ = 1.0 if "regime" in self.ablate else rg["arb_scale"][state]
        w_core_raw = self.core_weights(i)
        w_core = {t: v * rs for t, v in w_core_raw.items()}
        w_arb, pair_meta = ({}, {}) if "arb" in self.ablate else self.arb_weights(i, state, refresh)
        w_arb = {t: v * as_ for t, v in w_arb.items()}
        # hedge is sized against the UNSCALED core book (h*), then scaled by what is actually held (rs)
        # and by the regime intensity; nothing to hedge when the risk sleeve is off (CRISIS -> cash)
        w_h, inten = self.hedge_weights(i, w_core_raw if w_core else {}, s, refresh)
        w_h = {t: v * rs for t, v in w_h.items()}
        book = {}
        for d in (w_core, w_arb, w_h):
            for t, v in d.items():
                book[t] = book.get(t, 0.0) + v
        gross = sum(abs(v) for v in book.values())
        cap = cfg["port"]["max_gross"]
        if gross > cap:                                     # shrink risk sleeves first, hedge untouched
            room = max(cap - sum(w_h.values()), 0.0)
            risky = {t: v for t, v in book.items() if t not in w_h or abs(v - w_h[t]) > 1e-12}
            rg_gross = sum(abs(v) for v in risky.values())
            f = room / rg_gross if rg_gross > 0 else 0.0
            book = {t: (v * f if t not in w_h else v) for t, v in book.items()}
        m_star, binding, f_c = np.inf, None, 1.0
        if book and "contain" not in self.ablate:
            cols = [t for t in self.px.columns if self.ret[t].iloc[max(1, i - cfg["contain"]["lookback_days"] + 1): i + 1].notna().all()]
            R = self.ret[cols].iloc[max(1, i - cfg["contain"]["lookback_days"] + 1): i + 1]
            w = np.array([book.get(t, 0.0) for t in cols])
            nb = [t in ("SH", "BIL") for t in cols]
            out = self.cb.boundary(R, w, R["SPY"].rolling(21).std().bfill(), float(R["SPY"].iloc[-21:].std()), nb, capital)
            m_star, binding = out["m_star"], out["binding_c"]
            f_c = float(min(1.0, m_star, out["margin_cap"] / max(sum(abs(v) for v in book.values()), 1e-9)))
            book = {t: v * f_c for t, v in book.items()}
        book = {t: v for t, v in book.items() if abs(v) > 1e-6}
        self.last_diag = dict(date=str(self.px.index[i].date()), state=STATES[state], score=round(s, 3),
                              flip=scores_row.get("flip"), manifold=scores_row.get("manifold"), vix=scores_row.get("vix"),
                              risk_scale=rs, arb_scale=as_, hedge_intensity=round(inten, 2),
                              m_star=None if not np.isfinite(m_star) else round(float(m_star), 2),
                              contain_binding_c=binding, contain_scale=round(f_c, 3),
                              gross=round(sum(abs(v) for v in book.values()), 3), pairs=pair_meta)
        return book, self.last_diag
