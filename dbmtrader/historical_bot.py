"""Cloud entry point for historical replay runs (see historical.py). Reads NO Alpaca credentials
and sends NO live/paper orders -- it only replays history -- so it is safe to run with markets
closed or without any broker account at all."""
import os
from .config import get_config, UNIVERSE
from .data import load_prices
from .notify import WebhookSink, LogStream
from .boundaries import VolFlipBoundary
from . import historical as H


def run_from_env():
    cfg = get_config()
    mode = (os.getenv("MODE") or "daily").strip().lower()
    if mode not in ("daily", "intraday"):
        raise SystemExit(f"MODE must be 'daily' or 'intraday', got {mode!r}")
    window = float(os.getenv("WINDOW") or (21 if mode == "daily" else 6))
    main = WebhookSink(os.getenv("DISCORD_WEBHOOK_URL"), "discord")
    log_sink = WebhookSink(os.getenv("DISCORD_LOG_WEBHOOK_URL"), "discord")
    streams = [LogStream(log_sink)] if log_sink.enabled else []
    for s in streams:
        s.start()
    try:
        print(f"DBM historical replay | mode={mode} window={window} | runs_dir={os.getenv('RUNS_DIR', 'runs')}")
        px, vix = load_prices(list(UNIVERSE), years=cfg["history_years"])
        b1 = VolFlipBoundary(cfg).train()
        runs_dir = os.getenv("RUNS_DIR", "runs")
        if mode == "daily":
            j, out, _ = H.run_daily_replay(px, vix, cfg, n_days=int(window), runs_dir=runs_dir, b1=b1)
        else:
            j, out, _ = H.run_intraday_replay(px, vix, cfg, n_hours=window, runs_dir=runs_dir, b1=b1)
        last = j.scans[-1] if j.scans else {}
        he, ae = last.get("hedge_effN"), last.get("arb_effN")
        div = f"hedge effN {he:.2f} | arb effN {ae:.2f}" if he is not None else "n/a (no hedge/arb positions this slice)"
        m = j.meta
        main.post(f"\U0001F4DC **Historical {mode} replay** `{j.run_id}` | {m.get('historical_start')} -> {m.get('historical_end')}\n"
                 f"final equity ${m.get('final_equity', 0):,.2f} | PnL {m.get('pnl_pct', 0):+.2f}% | {len(j.scans)} scans | div: {div}\n"
                 f"saved to `{j.dir}/` (category overlay + cross-run `runs/analysis/` updated).")
    except Exception as e:
        main.post(f"\U0001F6A8 historical replay failed: {e}")
        raise
    finally:
        for s in reversed(streams):
            s.stop()
