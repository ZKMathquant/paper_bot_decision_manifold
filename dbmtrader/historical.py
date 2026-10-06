"""Historical replay runs: the SAME strategy and boundaries, run on a historical slice that the
walk-forward refit has not yet seen at the time it is used (ordinary backtest causality -- see
backtest.py's no-lookahead design, tested in tests/test_core.py). Journaled exactly like a live
run (see journal.py) so historical and live sessions are directly comparable later.

Two granularities:
  daily    -- one scan per trading day, over N trading days (weeks/months). Wraps run_backtest.
  intraday -- hourly bars within market hours, over N hours (so "a day's data" rather than tick
              data, which is hard to get for a 14-asset universe and out of scope here). Decisions
              stay end-of-day (the strategy IS a daily-frequency model); what moves hour to hour is
              the same live-diagnostic (live_latent / live_flip) mechanism used for real live runs,
              driven by historical hourly closes instead of a live broker feed.

"Outside the training data": B1 is trained only on simulated paths (never touches real market data,
see boundaries.py), and B2 / the arb fits are refit walk-forward with data strictly before the day
being traded (enforced by backtest.py / strategy.refit and tested by test_no_lookahead_truncation_
invariance). That causality already holds for ANY historical slice, so no separate train/test split
of the price history is needed -- picking *which* slice to replay is about getting varied, non-
overlapping coverage over time (see `next_slice`), not about preventing leakage.
"""
import os, json
import numpy as np
import pandas as pd
from types import SimpleNamespace

from .config import get_config, UNIVERSE, tickers
from .strategy import DBMStrategy
from .backtest import run_backtest
from .journal import RunJournal, migrate_legacy_runs
from .live import live_diagnostic
from .boundaries import VolFlipBoundary
from .analysis import build_analysis


INTRADAY_LOOKBACK_DAYS = 700   # < yfinance's 730-day cap on 60m data, with margin


def _cursor_path(runs_dir, mode):
    return os.path.join(runs_dir, "historical", mode, "_cursor.json")


def next_slice(runs_dir, mode, n_index, step, min_start=0):
    """Sequential, non-overlapping cursor over `range(min_start, n_index)`: each call returns the
    (start, end) this run should replay and persists where the NEXT call should pick up, so repeated
    Action runs march forward through history instead of replaying the same days every time. Wraps
    back to `min_start` only once the available range is exhausted (the final slice before wrapping
    may be shorter than `step`)."""
    p = _cursor_path(runs_dir, mode)
    start = min_start
    if os.path.exists(p):
        try:
            start = json.load(open(p))["next_i"]
        except Exception:
            start = min_start
    start = max(min_start, start)
    end_avail = n_index - 2                                    # need a next-day return at the last day
    if start >= end_avail:
        start = min_start
    end = min(start + step, end_avail)
    nxt = min_start if end >= end_avail else end
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump({"next_i": nxt}, open(p, "w"))
    return start, end


def run_id(prefix):
    return f"run-{prefix}-{pd.Timestamp.now('UTC'):%Y%m%d-%H%M%S}"


# ----------------------------------------------------------------------------- daily mode
def run_daily_replay(px, vix, cfg=None, start_i=None, n_days=21, runs_dir="runs", b1=None, capital=100_000.0, log=print):
    cfg = cfg or get_config()
    migrate_legacy_runs(runs_dir)
    n = len(px)
    if start_i is None:
        start_i, _ = next_slice(runs_dir, "daily", n, n_days, min_start=cfg["min_history_days"])
    end_i = min(start_i + n_days, n - 2)
    rid = run_id("hist-daily")
    j = RunJournal(runs_dir, rid, dict(run_id=rid, started_at=str(pd.Timestamp.now('UTC')), dry_run=True,
                   on_end="n/a", window_hours=None, start_equity=capital,
                   historical_start=str(px.index[start_i].date()), historical_end=str(px.index[end_i].date()),
                   mode="daily", n_days=end_i - start_i), category="historical/daily")
    b1 = b1 or VolFlipBoundary(cfg).train()
    res = run_backtest(px, vix, cfg, start=start_i, end=end_i, b1=b1, journal=j, capital=capital)
    final_equity = capital * float((1 + res["daily"]["ret"]).prod())
    out = j.finalize(dict(ended_at=str(pd.Timestamp.now('UTC')), final_equity=final_equity,
                          pnl=final_equity - capital, pnl_pct=(final_equity / capital - 1) * 100, liquidated_kind=None))
    out["analysis_files"] = build_analysis(runs_dir)
    log(f"  historical DAILY replay {rid}: {px.index[start_i].date()} -> {px.index[end_i].date()} "
       f"({end_i - start_i} days) | final equity ${final_equity:,.2f} | files under {j.dir}/")
    return j, out, res


# ----------------------------------------------------------------------------- intraday mode
def run_intraday_replay(px, vix, cfg=None, start_i=None, n_hours=6, runs_dir="runs", b1=None, capital=100_000.0,
                        intraday_loader=None, log=print):
    """intraday_loader(tickers, start_date, end_date) -> {day: {ts: {ticker: price}}}; defaults to
    yfinance (data.load_intraday_window). Pass make_synthetic_intraday-backed loader for offline runs."""
    cfg = cfg or get_config()
    migrate_legacy_runs(runs_dir)
    n = len(px)
    bars_per_day, hours_per_day = 7, 6.5
    n_days = max(1, int(np.ceil(n_hours / hours_per_day)))
    # yfinance serves 60m bars only for the last ~730 days, so an intraday slice must start inside that
    # window (the daily-history cursor would otherwise walk through 2014 etc. and every download fails).
    recent_cut = pd.Timestamp.now().normalize() - pd.Timedelta(days=INTRADAY_LOOKBACK_DAYS)
    first_recent = int(px.index.searchsorted(recent_cut.tz_localize(px.index.tz) if px.index.tz else recent_cut))
    intraday_min_start = max(cfg["min_history_days"], first_recent)
    if start_i is None:
        start_i, _ = next_slice(runs_dir, "intraday", n, n_days, min_start=intraday_min_start)
    end_i = min(start_i + n_days, n - 2)
    days = list(range(start_i, end_i))
    rid = run_id("hist-intraday")
    j = RunJournal(runs_dir, rid, dict(run_id=rid, started_at=str(pd.Timestamp.now('UTC')), dry_run=True,
                   on_end="n/a", window_hours=n_hours, start_equity=capital,
                   historical_start=str(px.index[start_i].date()), historical_end=str(px.index[end_i].date()),
                   mode="intraday", n_hours=n_hours), category="historical/intraday")
    b1 = b1 or VolFlipBoundary(cfg).train()
    st = DBMStrategy(cfg, b1=b1).bind(px, vix)
    st.refit(start_i - 1)
    S = st.compute_scores(start_i, end_i)
    j.set_background(st.b2.train_latent_bg)

    if intraday_loader is None:
        from .data import load_intraday_window
        intraday_loader = load_intraday_window
    core = tickers("core")
    hourly = intraday_loader(sorted(set(UNIVERSE)), str(px.index[start_i].date()), str(px.index[end_i].date()))

    if not hourly:
        log(f"  WARNING: no hourly bars returned for {px.index[start_i].date()} -> {px.index[end_i].date()}; "
            f"this run will have 0 scans (yfinance 60m data only covers ~{INTRADAY_LOOKBACK_DAYS} days).")
    equity, w_prev = capital, {}
    for i in days:
        row = S.loc[px.index[i]].to_dict()
        target, diag = st.step(i, row, advance=True, refresh=True)
        day_bars = hourly.get(px.index[i].date(), {})
        if not day_bars:
            continue
        ts_sorted = sorted(day_bars)
        first_px = day_bars[ts_sorted[0]]
        fills = []
        for t in sorted(set(w_prev) | set(target)):
            dw = target.get(t, 0.0) - w_prev.get(t, 0.0)
            if abs(dw) * equity < 1.0 or t not in first_px:
                continue
            qty = abs(dw) * equity / first_px[t]
            fills.append(SimpleNamespace(id=f"{px.index[i].date()}-{t}", symbol=t, side="buy" if dw > 0 else "sell",
                                         filled_qty=qty, filled_avg_price=first_px[t],
                                         filled_at=str(ts_sorted[0]), updated_at=str(ts_sorted[0])))
        j.record_fills(fills)
        prev_close = px.iloc[i]
        for ts in ts_sorted:
            bar = day_bars[ts]
            lat, flip = live_diagnostic(st, i, cfg, bar)
            mtm = sum(w * (bar.get(t, prev_close.get(t, np.nan)) / prev_close.get(t, np.nan) - 1.0)
                     for t, w in target.items() if t in prev_close.index and pd.notna(prev_close.get(t)))
            e_now = equity * (1 + (mtm if np.isfinite(mtm) else 0.0))
            d2 = {**diag, "live_latent": lat, "live_flip": flip}
            j.record_scan(str(ts), d2, target, e_now, e_now - capital, (e_now / capital - 1) * 100)
        day_ret = sum(target.get(t, 0.0) * st.ret[t].iloc[i + 1] for t in target if t in st.ret and pd.notna(st.ret[t].iloc[i + 1]))
        equity *= (1 + day_ret)
        w_prev = target

    out = j.finalize(dict(ended_at=str(pd.Timestamp.now('UTC')), final_equity=equity, pnl=equity - capital,
                          pnl_pct=(equity / capital - 1) * 100, liquidated_kind=None))
    out["analysis_files"] = build_analysis(runs_dir)
    log(f"  historical INTRADAY replay {rid}: {px.index[start_i].date()} -> {px.index[end_i].date()} "
       f"({n_hours}h requested, {len(days)} trading day(s)) | final equity ${equity:,.2f} | files under {j.dir}/")
    return j, out, st
