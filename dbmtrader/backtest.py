"""Walk-forward backtest. Decision at close of day i uses rows <= i; the resulting weights earn
the return of day i+1 (no same-bar execution). Costs: cost_bps per unit turnover. Boundary models
are refit every retrain_every_days on data <= refit day; component scores for the next block are
computed in one shot but every score row is itself causal."""
import numpy as np
import pandas as pd
from .strategy import DBMStrategy, STATES
from .portfolio import apply_band, turnover
from .boundaries import VolFlipBoundary

def run_backtest(px, vix=None, cfg=None, ablate=(), start=None, end=None, b1=None, verbose=False,
                 capital=100_000.0, journal=None):
    """journal: an optional RunJournal (see journal.py). When given, every day's decision is ALSO
    recorded as one journal scan + one synthetic fill-set (priced at that day's close), so a
    historical replay slice shows up in runs/ exactly like a live run -- same files, same plots,
    directly comparable in the cross-run analysis. This does not change the backtest's own return
    series in any way; it is a side-channel recording of the same walk-forward loop."""
    from .config import get_config
    cfg = cfg or get_config()
    st = DBMStrategy(cfg, ablate=ablate, b1=b1).bind(px, vix)
    n = len(px); start = start or cfg["min_history_days"]; end = (n - 1) if end is None else min(end, n - 1)
    j_equity = capital
    rt = cfg["retrain_every_days"]; band = cfg["port"]["no_trade_band"]; cost = cfg["port"]["cost_bps"] / 1e4
    ret = px.pct_change().fillna(0.0)
    bil = ret["BIL"] if "BIL" in ret else pd.Series(0.0, index=ret.index)
    w_prev, rows, diags, wlog = {}, [], [], {}
    S = None; last_state = 0
    for i in range(start, end):
        if (i - start) % rt == 0:
            st.refit(i)
            S = st.compute_scores(i, min(i + rt - 1, n - 2))
            if journal is not None:
                journal.set_background(st.b2.train_latent_bg)
        row = S.loc[px.index[i]]
        refresh = ((i - start) % 5 == 0)
        target, d = st.step(i, row.to_dict(), capital=capital, refresh=refresh)
        state_now = STATES.index(d["state"])
        w = apply_band(w_prev, target, band, force=(state_now > last_state))
        last_state = state_now
        tv = turnover(w_prev, w)
        nxt = px.index[i + 1]
        gross_ret = sum(v * ret[t].iloc[i + 1] for t, v in w.items() if t in ret)
        cash_w = max(0.0, 1.0 - sum(v for v in w.values() if v > 0))
        r = gross_ret + cash_w * bil.iloc[i + 1] - cost * tv
        rows.append((nxt, r, tv, sum(abs(v) for v in w.values()), state_now, d["score"], d["contain_scale"], d["hedge_intensity"]))
        diags.append(d); wlog[nxt] = w
        if journal is not None:
            from .live import live_latent_point
            d = {**d, "latent": live_latent_point(st, i, cfg)}   # daily-mode "motion": a new point each day
            j_equity *= (1 + r)
            j_pnl = j_equity - capital
            journal.record_scan(str(nxt), d, w, j_equity, j_pnl, j_pnl / capital * 100)
            if tv > 1e-9:
                from types import SimpleNamespace
                fills = []
                for t in sorted(set(w_prev) | set(w)):
                    dw = w.get(t, 0.0) - w_prev.get(t, 0.0)
                    if abs(dw) * j_equity < 1.0:
                        continue
                    px_t = float(px[t].iloc[i + 1]) if t in px and pd.notna(px[t].iloc[i + 1]) else None
                    if px_t is None:
                        continue
                    qty = abs(dw) * j_equity / px_t
                    fills.append(SimpleNamespace(id=f"{nxt.date()}-{t}", symbol=t, side="buy" if dw > 0 else "sell",
                                                 filled_qty=qty, filled_avg_price=px_t,
                                                 filled_at=str(nxt), updated_at=str(nxt)))
                journal.record_fills(fills)
        w_prev = w
        if verbose and (i - start) % 250 == 0:
            print(f"  {px.index[i].date()} state={d['state']} score={d['score']} gross={d['gross']}")
    df = pd.DataFrame(rows, columns=["date", "ret", "turnover", "gross", "state", "score", "contain_scale", "hedge_int"]).set_index("date")
    return dict(daily=df, diags=diags, weights=pd.DataFrame(wlog).T.fillna(0.0), strategy=st)

def perf(r, rf=0.0):
    r = pd.Series(r).dropna()
    if len(r) < 20:
        return {}
    ann = r.mean() * 252; vol = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod(); dd = cum / cum.cummax() - 1
    cagr = cum.iloc[-1] ** (252 / len(r)) - 1
    return {"CAGR": cagr, "AnnVol": vol, "Sharpe": ann / vol if vol > 0 else np.nan,
            "MaxDD": dd.min(), "Calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
            "Worst21d": (1 + r).rolling(21).apply(np.prod, raw=True).min() - 1}

def benchmarks(px, index):
    ret = px.pct_change().reindex(index).fillna(0.0)
    out = {"SPY buy&hold": ret["SPY"]}
    if "IEF" in ret:
        out["60/40 SPY/IEF"] = 0.6 * ret["SPY"] + 0.4 * ret["IEF"]
    return out

def bootstrap_sharpe_diff(r1, r2, n_boot=2000, block=10, seed=0):
    """Paired circular block bootstrap of Sharpe(r1)-Sharpe(r2). Blocks preserve autocorrelation."""
    rng = np.random.default_rng(seed)
    a, b = r1.values, r2.reindex(r1.index).values
    n = len(a); nb = int(np.ceil(n / block))
    st = rng.integers(0, n, size=(n_boot, nb))
    idx = ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    A, B = a[idx], b[idx]
    def sh(x):
        sd = x.std(axis=1)
        return np.where(sd > 0, x.mean(axis=1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)
    d = sh(A) - sh(B)
    return float(d.mean()), tuple(np.percentile(d, [2.5, 97.5]))

def diagnostics(result, px, reg=None):
    """Did the boundaries do their JOB? AUC of the score vs realised forward SPY drawdown (real-data-safe)."""
    from sklearn.metrics import roc_auc_score
    d = result["daily"]
    spy = px["SPY"].pct_change().reindex(d.index)
    fwd = (1 + spy).rolling(21).apply(np.prod, raw=True).shift(-21) - 1          # forward 21d return
    y = (fwd < fwd.quantile(0.10)).astype(int)
    ok = fwd.notna()
    out = {}
    if ok.sum() > 100 and y[ok].nunique() == 2:
        out["AUC(score -> worst-decile fwd 21d SPY)"] = roc_auc_score(y[ok], d["score"][ok])
        out["AUC(naive 10d realized vol -> same)"] = roc_auc_score(y[ok], spy.rolling(10).std()[ok].fillna(0))
    out["state occupancy"] = {STATES[k]: float((d["state"] == k).mean()) for k in range(4)}
    out["containment binding days"] = float((d["contain_scale"] < 0.999).mean())
    out["avg gross"] = float(d["gross"].mean()); out["avg daily turnover"] = float(d["turnover"].mean())
    return out
