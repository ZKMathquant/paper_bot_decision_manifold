"""Data access. Real: yfinance daily adjusted closes (cached). Offline/test: a causal
synthetic multi-asset generator with regime-switching vol, jumps, a flight-to-quality
sign flip in stress, and genuinely cointegrated pairs. Synthetic data is ONLY for
plumbing/no-lookahead tests; it says nothing about real performance."""
import os, pickle, hashlib
import numpy as np
import pandas as pd
from .config import UNIVERSE, CANDIDATE_PAIRS, VIX_TICKERS

def load_prices(tickers, years=15, cache_dir=".dbm_cache", refresh=False):
    """Adjusted closes for tickers + optional VIX/VIX3M. Returns (prices, vix_df|None)."""
    import yfinance as yf
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5((",".join(sorted(tickers)) + str(years) + pd.Timestamp.today().strftime("%Y%m%d")).encode()).hexdigest()
    path = os.path.join(cache_dir, f"px_{key}.pkl")
    if os.path.exists(path) and not refresh:
        return pickle.load(open(path, "rb"))
    start = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
    raw = yf.download(list(tickers) + list(VIX_TICKERS), start=start, auto_adjust=True,
                      progress=False, threads=True)["Close"]
    px = raw[[t for t in tickers if t in raw.columns]].copy()
    # short-history ETFs (e.g. UUP/HYG early years) are kept NaN; strategy handles per-asset availability
    px = px.dropna(how="all").ffill(limit=3)
    vix = raw[[c for c in VIX_TICKERS if c in raw.columns]].reindex(px.index).ffill(limit=3)
    vix = vix if vix.shape[1] == 2 and vix.notna().mean().min() > 0.5 else None
    out = (px, vix)
    pickle.dump(out, open(path, "wb"))
    return out

def make_synthetic(n_days=2600, seed=0, with_vix=True):
    """Regime-switching factor model. Returns (prices, vix_df, regime_series)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    reg = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        p = 0.006 if reg[t - 1] == 0 else 0.07
        reg[t] = (rng.random() < p) if reg[t - 1] == 0 else (rng.random() > p)
    vol_m = np.where(reg == 1, 0.022, 0.0075)
    jump = (rng.random(n_days) < np.where(reg == 1, 0.05, 0.004)) * rng.normal(-0.01, 0.02, n_days)
    mkt = rng.normal(np.where(reg == 1, -0.0012, 0.0006), vol_m) + jump
    names = list(UNIVERSE)
    beta = dict(SPY=1.0, QQQ=1.2, IWM=1.15, EFA=0.9, EEM=0.95, XLE=0.8, XLU=0.45, HYG=0.35,
                IEF=-0.05, GLD=0.05, SH=-1.0, TLT=-0.10, UUP=-0.15, BIL=0.0)
    idio = dict(SPY=0.002, QQQ=0.005, IWM=0.006, EFA=0.006, EEM=0.008, XLE=0.011, XLU=0.007, HYG=0.002,
                IEF=0.003, GLD=0.008, SH=0.0005, TLT=0.006, UUP=0.003, BIL=0.00002)
    R = {}
    for n in names:
        b = beta[n]
        if n in ("IEF", "TLT"):
            b = np.where(reg == 1, -0.35, 0.02)          # flight-to-quality in stress
        R[n] = b * mkt + rng.normal(0, idio[n], n_days) + (0.00012 if n == "BIL" else 0.0)
    R = pd.DataFrame(R, index=idx)
    # inject cointegration: pull the log-price spread of each pair back to zero (OU), regimes
    # weaken the pull -> pairs "break" in stress, as they do in reality
    lp = R.cumsum()
    for a, b, _ in CANDIDATE_PAIRS[:4]:
        s_prev = 0.0
        adj = np.zeros(n_days)
        for t in range(1, n_days):
            kappa = 0.03 if reg[t] == 0 else 0.004
            s_prev = (lp[a].iloc[t - 1] + adj[:t].sum()) - (lp[b].iloc[t - 1])
            adj[t] = -kappa * s_prev
        R[a] = R[a] + adj
    px = 100 * np.exp(R.cumsum())
    vix = None
    if with_vix:
        base = pd.Series(np.where(reg == 1, 32, 15) + rng.normal(0, 1.5, n_days), index=idx).ewm(span=3).mean()
        v3 = pd.Series(np.where(reg == 1, 28, 17) + rng.normal(0, 1.0, n_days), index=idx).ewm(span=6).mean()
        vix = pd.DataFrame({"^VIX": base.clip(9), "^VIX3M": v3.clip(10)})
    return px, vix, pd.Series(reg, index=idx, name="regime")

def load_prices_alpaca(tickers, years, api_key, api_secret):
    """Fallback history source when yfinance is blocked/rate-limited (common on shared CI IPs).
    Adjusted daily bars from Alpaca's free IEX feed. No VIX -> the vix component is dropped and its
    weight is redistributed (handled in DBMStrategy.compute_scores)."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import Adjustment, DataFeed
    c = StockHistoricalDataClient(api_key, api_secret)
    start = pd.Timestamp.today(tz="UTC") - pd.DateOffset(years=years)
    bars = c.get_stock_bars(StockBarsRequest(symbol_or_symbols=list(tickers), timeframe=TimeFrame.Day,
                                             start=start.to_pydatetime(), adjustment=Adjustment.ALL,
                                             feed=DataFeed.IEX)).df
    px = bars["close"].unstack(0)
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    return px.sort_index().ffill(limit=3), None

def load_intraday_window(tickers, start, end, interval="60m", cache_dir=".dbm_cache"):
    """Hourly (or other sub-daily) bars for a historical date range, for the historical intraday
    replay. yfinance only keeps `interval='60m'` for the last ~730 days -- the replay's start/end
    must fall inside that window. Returns {trading_day (date): {timestamp: {ticker: close}}},
    market-hours bars only (naive UTC->exchange handling left to yfinance's own index tz)."""
    import yfinance as yf
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5((",".join(sorted(tickers)) + str(start) + str(end) + interval).encode()).hexdigest()
    path = os.path.join(cache_dir, f"intraday_{key}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    raw = yf.download(list(tickers), start=start, end=end, interval=interval, auto_adjust=True,
                      progress=False, threads=True)["Close"]
    raw = raw.dropna(how="all")
    out = {}
    for ts, row in raw.iterrows():
        day = ts.date()
        out.setdefault(day, {})[ts] = {t: float(v) for t, v in row.items() if pd.notna(v)}
    pickle.dump(out, open(path, "wb"))
    return out


def make_synthetic_intraday(day_dates, prev_close, tickers, bars_per_day=7, seed=0):
    """Offline/test stand-in for load_intraday_window: a mean-reverting random walk from each day's
    `prev_close[ticker]` across `bars_per_day` hourly bars. For plumbing tests and for running the
    historical-intraday demo when yfinance/market data is unavailable -- NOT for real evaluation."""
    rng = np.random.default_rng(seed)
    out = {}
    for day in day_dates:
        times = [pd.Timestamp(day) + pd.Timedelta(hours=9.5 + k) for k in range(bars_per_day)]
        bars = {}
        level = {t: prev_close.get(t, 100.0) for t in tickers}
        for ts in times:
            level = {t: level[t] * (1 + rng.normal(0, 0.003)) for t in tickers}
            bars[ts] = dict(level)
        out[day] = bars
    return out
