"""LiveEngine: the SAME strategy code as the backtest, replayed to today.
prepare(): history -> refit boundaries on rows <= last completed bar -> replay ~60 days so the regime
           machine and pair states are seeded (warm start; only hysteresis/pair state, not P&L, is
           affected by using today's fit on that short window).
scan():    fresh prices -> intraday-shock breaker -> target weights (machine copy, not advanced)."""
import numpy as np, pandas as pd
from .config import get_config, tickers, UNIVERSE
from .strategy import DBMStrategy, STATES
from .boundaries import VolFlipBoundary

def live_latent_point(strategy, i, cfg, extra_row=None):
    """Free-function core of the live-diagnostic latent point: 2D B2 projection of the window
    ending at daily bar `i`, optionally with one synthetic extra row appended. Used by LiveEngine
    (prices from the broker) and by historical.py's intraday replay (prices from historical hourly
    bars) so both paths move identically. None if B2 did not fit or there is not enough history."""
    b2 = strategy.b2
    if b2.ae is None:
        return None
    from .boundaries import manifold_inputs, windows
    W, ref_span = cfg["manifold"]["window"], 21
    need = W + ref_span + 5
    R = strategy.ret[b2.cols].iloc[max(1, i - need + 1): i + 1]
    if extra_row is not None:
        R = pd.concat([R, pd.DataFrame([extra_row], index=[R.index[-1] + pd.Timedelta(hours=1)])])
    Z = manifold_inputs(R).dropna()
    X, idx = windows(Z, W)
    if len(X) == 0:
        return None
    z = b2.latent(X[-1:])[0, :2]
    return (float(z[0]), float(z[1]))


def live_diagnostic(strategy, i, cfg, prices):
    """(live_latent, live_flip) given a {ticker: price} snapshot treated as "right now", i.e. the
    live analog of today's not-yet-closed bar, vs the close at bar `i` (the last COMPLETED bar).
    DIAGNOSTIC ONLY -- never feeds into `target` weights; those stay EOD/causal (see strategy.py)."""
    from .boundaries import flip_features_raw, normalize_flip
    prev = strategy.px.iloc[i]
    extra = {t: prices[t] / prev[t] - 1.0 for t in strategy.core if prices.get(t) and prev.get(t)}
    if not extra:
        return None, None
    lat = live_latent_point(strategy, i, cfg, extra_row={t: extra.get(t, np.nan) for t in strategy.core})
    spy0, spy1 = prev.get("SPY"), prices.get("SPY")
    flip = None
    if spy0 and spy1 and strategy.calm_sigma:
        r = pd.concat([strategy.spy.iloc[: i + 1].dropna(),
                       pd.Series([spy1 / spy0 - 1.0], index=[strategy.spy.index[i] + pd.Timedelta(hours=1)])])
        F = normalize_flip(flip_features_raw(r, cfg["flip"]["rv_short"], cfg["flip"]["rv_long"]), strategy.calm_sigma)
        flip = float(strategy.b1.prob(F.iloc[-1:]).iloc[0])
    return lat, flip


class LiveEngine:
    def __init__(self, cfg=None, px=None, vix=None, log=print, warm_days=60, b1=None):
        self.cfg = cfg or get_config(); self.log = log; self.warm = warm_days
        self._px, self._vix, self.b1 = px, vix, b1
        self.strategy = None; self.i = None; self.S = None

    def prepare(self, market_open=False):
        from .data import load_prices
        if self._px is not None:
            px, vix = self._px, self._vix
        else:
            try:
                px, vix = load_prices(list(UNIVERSE), years=9)
                if "SPY" not in px or len(px.dropna(subset=["SPY"])) < self.cfg["min_history_days"] + 5:
                    raise RuntimeError("yfinance returned too little history")
            except Exception as e:
                import os
                from .data import load_prices_alpaca
                self.log(f"  ! yfinance failed ({e}); falling back to Alpaca daily bars (no VIX)")
                px, vix = load_prices_alpaca(list(UNIVERSE), 9, os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
        px = px.dropna(subset=["SPY"])
        if market_open and px.index[-1].date() >= pd.Timestamp.now(tz="America/New_York").date():
            px = px.iloc[:-1]                                     # today's bar is partial while the session is open
            vix = vix.iloc[: len(px)] if vix is not None else None
        n = len(px)
        if n < self.cfg["min_history_days"] + 5:
            raise RuntimeError(f"only {n} daily bars; need >= {self.cfg['min_history_days']}")
        self.strategy = DBMStrategy(self.cfg, b1=self.b1).bind(px, vix)
        self.b1 = self.strategy.b1
        i = n - 1; self.i = i
        self.strategy.refit(i)
        i0 = i - self.warm
        self.S = self.strategy.compute_scores(i0, i)
        for j in range(i0, i):
            self.strategy.step(j, self.S.loc[px.index[j]].to_dict(), refresh=(j == i0), advance=True)
        self.last_bar = px.index[i]
        self.log(f"  engine ready: last completed bar {self.last_bar.date()} | boundary models fit on {n} bars | "
                 f"B1 sim AUC {self.b1.sim_auc:.2f} | manifold {'ok' if self.strategy.b2.ae is not None else 'off'}")
        return self

    def intraday_floor(self, prices):
        """Downside SPY shock vs prior close in units of calm sigma -> floor on the composite score."""
        k = self.cfg["live"]["intraday_shock_sigma"]; th = self.cfg["regime"]["theta"]
        spy_now = prices.get("SPY"); prev = float(self.strategy.px["SPY"].iloc[self.i])
        if not spy_now or not prev: return None, 0.0
        z = (spy_now / prev - 1.0) / self.strategy.calm_sigma
        if z <= -1.5 * k: return th[2] + 0.01, z
        if z <= -k: return th[1] + 0.01, z
        return None, z

    def scan(self, prices, capital=None):
        floor, z = self.intraday_floor(prices)
        row = self.S.loc[self.strategy.px.index[self.i]].to_dict()
        target, diag = self.strategy.step(self.i, row, capital=capital, refresh=False, advance=False, score_floor=floor)
        diag["intraday_spy_z"] = round(float(z), 2); diag["intraday_floor"] = floor
        diag["latent"] = self.latent_point()                              # frozen: today's COMPLETED-bar window
        diag["live_latent"], diag["live_flip"] = self.live_diagnostic(prices)
        return target, diag

    def latent_point(self, extra_row=None):
        return live_latent_point(self.strategy, self.i, self.cfg, extra_row=extra_row)

    def live_diagnostic(self, prices):
        return live_diagnostic(self.strategy, self.i, self.cfg, prices)
