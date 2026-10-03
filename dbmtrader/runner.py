import os, sys, time, signal
from datetime import datetime, timezone
from .config import get_config, UNIVERSE
from .notify import WebhookSink, LogStream, LiquidationControl
from .broker import AlpacaBroker
from .live import LiveEngine
from .journal import RunJournal, migrate_legacy_runs
from .analysis import build_analysis

def _now(): return datetime.now(timezone.utc).strftime("%H:%M:%S")
def _ts(): return datetime.now(timezone.utc).isoformat(timespec="seconds")

class CloudRunner:
    LABEL = {"loss": "too much loss - cutting it", "profit": "decent profit - locking it in",
             "auto_loss": f"AUTO stop: run loss limit hit", "auto_profit": "AUTO: take-profit target hit"}

    def __init__(self, broker, engine, main, control, cfg, dry_run=False, clock=time.time, sleep=time.sleep,
                runs_dir="runs"):
        self.b, self.e, self.main, self.control, self.cfg = broker, engine, main, control, cfg
        self.live = cfg["live"]; self.dry = dry_run; self.clock, self.sleep = clock, sleep
        self.start_equity = 0.0; self.liquidated = None; self.last_diag = {}; self.paused = False
        self.runs_dir = runs_dir; self.journal = None; self.run_id = None

    # ------------------------------------------------------------------ reporting
    def snapshot(self):
        try:
            eq = self.b.equity(); pos = self.b.positions()
        except Exception as e:
            print(f"  ! account fetch failed: {e}"); return None
        pnl = eq - self.start_equity
        return dict(equity=eq, pnl=pnl, pnl_pct=(pnl / self.start_equity * 100) if self.start_equity else 0.0,
                    lines=[f"{s}: {p['qty']:.2f} @ ${p['price']:.2f} (uPnL ${p['upl']:+.2f})" for s, p in pos.items()])

    def _div_line(self, target):
        if not self.journal:
            return ""
        d = self.journal.diversification_summary(target or {})
        def fmt(share, effN, names):
            top = sorted(share.items(), key=lambda x: -x[1])[:2]
            top = ", ".join(f"{t} {s:.0%}" for t, s in top if s > 0) or "none held"
            return f"effN {effN:.2f} ({top})"
        return f"div: hedge {fmt(d['hedge'], d['hedge_effN'], None)} | arb {fmt(d['arb'], d['arb_effN'], None)}\n"

    def panel_text(self, snap, status="LIVE", target=None):
        d = self.last_diag
        arrow = "\U0001F4C8" if snap["pnl"] >= 0 else "\U0001F4C9"
        t = (f"\U0001F39B\uFE0F **DBM run control - {status}**{' (DRY RUN)' if self.dry else ''}\n"
             f"{arrow} **Run PnL: ${snap['pnl']:+,.2f} ({snap['pnl_pct']:+.2f}%)** | equity ${snap['equity']:,.2f}\n"
             f"Regime **{d.get('state', '?')}** score {d.get('score', '?')} | hedge x{d.get('hedge_intensity', '?')} | "
             f"containment scale {d.get('contain_scale', '?')} | gross {d.get('gross', '?')}\n" + self._div_line(target) +
             f"Positions ({len(snap['lines'])}): " + (" | ".join(snap["lines"][:6]) or "flat") +
             f"\n_updated {_now()} UTC, reactions polled every {self.live['poll_seconds']}s_")
        if status == "LIVE":
            t += (f"\n\nReact: {LiquidationControl.LOSS} liquidate (loss) | {LiquidationControl.PROFIT} liquidate (profit) "
                  f"| {LiquidationControl.PAUSE} pause new orders while present")
        return t

    def report(self, label, target=None):
        s = self.snapshot()
        if not s: return None
        d = self.last_diag
        print(f"  [{label}] equity ${s['equity']:,.2f} | run PnL ${s['pnl']:+,.2f} ({s['pnl_pct']:+.2f}%) | "
              f"regime {d.get('state')} score {d.get('score')} gross {d.get('gross')}")
        self.main.post(f"**{label}** | equity ${s['equity']:,.2f} | PnL ${s['pnl']:+,.2f} ({s['pnl_pct']:+.2f}%)\n"
                       f"regime **{d.get('state')}** (score {d.get('score')}, flip {d.get('flip')}, manifold {d.get('manifold')}, "
                       f"vix {d.get('vix')}) | hedge x{d.get('hedge_intensity')} | containment m*={d.get('m_star')} "
                       f"scale {d.get('contain_scale')}\n" + self._div_line(target) + ("\n".join(s["lines"]) or "(flat)"))
        return s

    # ------------------------------------------------------------------ actions
    def liquidate(self, kind, user):
        why = self.LABEL.get(kind, kind)
        s = self.snapshot(); txt = f"${s['pnl']:+,.2f} ({s['pnl_pct']:+.2f}%)" if s else "n/a"
        print(f"  [CONTROL] liquidation by {user}: {why} | run PnL {txt}")
        try:
            self.b.close_all()
        except Exception as e:
            print(f"  x liquidation FAILED ({e}) - retry next poll; check Alpaca manually")
            self.main.post(f"\U0001F6A8 **Liquidation requested but FAILED**: {e}"); return False
        self.liquidated = dict(kind=kind, user=user, at=_now())
        self.main.post(f"\U0001F9EF **LIQUIDATED** at run PnL {txt} - {why} (by {user}). Trading halted for this run.")
        return True

    def scan_and_trade(self):
        E = self.b.equity()
        syms = sorted(set(UNIVERSE))
        prices = self.b.last_prices(syms)
        target, diag = self.e.scan(prices, capital=E)
        prev_state = self.last_diag.get("state")
        self.last_diag = diag; self.last_target = target
        if self.journal:
            pnl = E - self.start_equity
            self.journal.record_scan(_ts(), diag, target, E, pnl, (pnl / self.start_equity * 100) if self.start_equity else 0.0)
        force = prev_state is not None and diag["state"] != prev_state and diag["state"] in ("STRESS", "CRISIS")
        print(f"  target ({diag['state']}, score {diag['score']}, m*={diag['m_star']}, scale {diag['contain_scale']}, "
              f"spy_z {diag.get('intraday_spy_z')}): " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(target.items(), key=lambda x: -x[1])))
        for k, m in diag.get("pairs", {}).items():
            if m["pos"] != 0 or abs(m["z"]) > 1.5:
                print(f"    pair {k[0]}/{k[1]}: z={m['z']} pos={m['pos']} ok={m['ok']} adf_p={m['adf_p']} hl={m['half_life']}")
        if self.paused:
            print("  || paused via Discord reaction: no orders this scan"); return
        p = self.cfg["port"]
        orders = self.b.rebalance(target, band=p["no_trade_band"], min_order_usd=p["min_order_usd"],
                                  force=force, max_gross=p["max_gross"])
        if orders:
            self.main.post("\U0001F9FE orders: " + ", ".join(f"{o['side']} {o['symbol']} ${o['notional']:,.0f}" for o in orders))

    def control_tick(self):
        fills = self.b.new_fills(universe=set(UNIVERSE))
        if self.journal:
            self.journal.record_fills(fills)
        for o in fills:
            self.main.post(f"\u2705 filled {o.side} {o.symbol} qty {o.filled_qty} @ {o.filled_avg_price}")
        s = self.snapshot()
        if s and self.control.message_id:
            self.control.update_panel(self.panel_text(s, target=getattr(self, "last_target", None)))
        if s:
            ml, tp = self.live.get("max_run_loss_pct"), self.live.get("take_profit_pct")
            if ml and s["pnl_pct"] <= -abs(ml): return dict(kind="auto_loss", user="auto")
            if tp and s["pnl_pct"] >= abs(tp): return dict(kind="auto_profit", user="auto")
        req = self.control.check()
        self.paused = bool(req and req["kind"] == "pause")
        return None if (req and req["kind"] == "pause") else req

    # ------------------------------------------------------------------ main loop
    def run(self, hours=None):
        L = self.live; hours = hours or L["window_hours"]
        self.run_id = f"run-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
        if hasattr(self.b, "tag"):
            self.b.tag = f"dbm-{self.run_id}"
        self.start_equity = self.b.equity()
        clk = self.b.clock(); is_open = bool(clk.is_open)
        self.main.post(f"\U0001F680 **DBM window started** | {self.run_id} | {hours:.2f}h | scan {L['scan_minutes']}m | on_end={L['on_end']} | "
                       f"auto-stop loss {L['max_run_loss_pct']}% / TP {L['take_profit_pct']}% | equity ${self.start_equity:,.2f}"
                       + (" | DRY RUN" if self.dry else ""))
        if not is_open:
            print(f"  i market closed now; next open {getattr(clk, 'next_open', '?')}. Bot will wait inside the window.")
        self.e.prepare(market_open=is_open)
        migrate_legacy_runs(self.runs_dir)
        self.journal = RunJournal(self.runs_dir, self.run_id, dict(
            run_id=self.run_id, started_at=_now(), dry_run=self.dry, on_end=L["on_end"],
            window_hours=hours, start_equity=self.start_equity), category="live")
        self.journal.set_background(getattr(self.e.strategy.b2, "train_latent_bg", None))
        if self.control.enabled:
            s = self.snapshot()
            if s: self.control.open_panel(self.panel_text(s))
        else:
            print("  i DISCORD_CONTROL_WEBHOOK_URL not set - no reaction panel this run (auto-stops still active)")
        end, next_scan = self.clock() + hours * 3600, 0.0
        try:
            while self.clock() < end:
                if self.clock() >= next_scan:
                    t0 = self.clock()
                    if self.b.is_open():
                        try: self.scan_and_trade()
                        except Exception as e: print(f"  [SCAN FAILED] {type(e).__name__}: {e} - continuing")
                    else:
                        print(f"  {_now()} market closed - no orders")
                    self.report(f"Scan {_now()}")
                    next_scan = t0 + L["scan_minutes"] * 60
                req = self.control_tick()
                if req and req["kind"] in ("loss", "profit", "auto_loss", "auto_profit") and self.liquidate(req["kind"], req["user"]):
                    break
                remaining = end - self.clock()
                if remaining <= 0: break
                self.sleep(max(0.5, min(L["poll_seconds"], remaining, next_scan - self.clock())))
        finally:
            if self.liquidated:
                print("Window ending early (liquidated).")
            elif L["on_end"] == "flatten":
                print("Window ending. Flattening portfolio...")
                try: self.b.close_all(); print("Portfolio flattened.")
                except Exception as e: print(f"  [FLATTEN FAILED] {e} - check Alpaca manually")
            else:
                print("Window ending. on_end=hold: positions kept (next run resumes from actual holdings).")
            final = self.report("Final", target=getattr(self, "last_target", None))
            if final and self.control.message_id:
                how = (f"liquidated at {self.liquidated['at']} UTC by {self.liquidated['user']} ({self.LABEL.get(self.liquidated['kind'])})"
                       if self.liquidated else ("window ended, flattened" if L["on_end"] == "flatten" else "window ended, positions held"))
                self.control.update_panel(self.panel_text(final, status=f"ENDED - {how}", target=getattr(self, "last_target", None)))
            self.main.post("\U0001F6D1 **DBM window ended** - " + ("liquidated early." if self.liquidated else
                           ("flattened." if L["on_end"] == "flatten" else "positions held.")))
            if self.journal:
                end_meta = dict(ended_at=_now(), final_equity=final["equity"] if final else None,
                                pnl=final["pnl"] if final else None, pnl_pct=final["pnl_pct"] if final else None,
                                liquidated_kind=self.liquidated["kind"] if self.liquidated else None)
                try:
                    paths = self.journal.finalize(end_meta)
                    paths["analysis_files"] = build_analysis(self.runs_dir)
                    print(f"  journal written: {len(paths['run_files'])} run files + {len(paths['overlay_files'])} overlay files "
                         f"+ {len(paths['analysis_files'])} cross-run analysis files under {self.journal.dir}/")
                    self.main.post(f"\U0001F4C8 diversification & manifold-trajectory plots for **{self.run_id}** saved to `{self.journal.dir}/` "
                                   f"(overlay updated in `{self.journal.category_dir}/_overlay/`, cross-run analysis in `{self.runs_dir}/analysis/`).")
                except Exception as e:
                    print(f"  ! journal write failed: {e}")

def run_from_env(client=None, cfg=None):
    """Entry point for cloud_bot.py: every knob comes from env vars (GitHub Actions secrets/inputs)."""
    cfg = cfg or get_config()
    L = cfg["live"]
    def f(name, cur, cast=float):
        v = os.getenv(name); return cast(v) if v not in (None, "") else cur
    L["window_hours"] = min(f("WINDOW_HOURS", L["window_hours"]), 5.9)   # GH Actions kills jobs at ~6h
    L["scan_minutes"] = f("SCAN_MINUTES", L["scan_minutes"])
    L["on_end"] = os.getenv("ON_END") or L["on_end"]
    L["max_run_loss_pct"] = f("MAX_LOSS_PCT", L["max_run_loss_pct"])
    tp = os.getenv("TAKE_PROFIT_PCT"); L["take_profit_pct"] = float(tp) if tp not in (None, "") else L["take_profit_pct"]
    dry = os.getenv("DRY_RUN", "0") in ("1", "true", "True")
    if client is None:
        key, sec = (os.getenv("ALPACA_API_KEY") or "").strip(), (os.getenv("ALPACA_SECRET_KEY") or "").strip()
        if not key or not sec:
            msg = ("ALPACA_API_KEY / ALPACA_SECRET_KEY are empty in this run. Add them (your PAPER keys) under repo "
                   "Settings > Secrets and variables > Actions > *Repository secrets* (not Variables; Environment secrets "
                   "only work if the job declares that environment). Names must match exactly. Then start a NEW run "
                   "with 'Run workflow' - 're-run' reuses the old inputs but does pick up new secrets.")
            print("FATAL: " + msg)
            WebhookSink(os.getenv("DISCORD_WEBHOOK_URL"), "discord").post("\U0001F6A8 **DBM cannot start**: " + msg)
            raise SystemExit(2)
        from alpaca.trading.client import TradingClient
        client = TradingClient(key, sec, paper=True)   # paper ONLY
    main = WebhookSink(os.getenv("DISCORD_WEBHOOK_URL"), "discord")
    log = WebhookSink(os.getenv("DISCORD_LOG_WEBHOOK_URL"), "discord")
    slack = WebhookSink(os.getenv("SLACK_WEBHOOK_URL"), "slack")
    control = LiquidationControl(WebhookSink(os.getenv("DISCORD_CONTROL_WEBHOOK_URL"), "discord"),
                                 os.getenv("DISCORD_BOT_TOKEN"), os.getenv("DISCORD_ALLOWED_USER_IDS"))
    class Fan:                                                   # main channel + optional Slack mirror
        enabled = True
        def post(self, t, wait=False):
            slack.post(t); return main.post(t, wait)
    streams = [LogStream(log)] + ([LogStream(slack)] if slack.enabled else [])
    def _term(signum, frame): raise KeyboardInterrupt()
    try: signal.signal(signal.SIGTERM, _term)
    except Exception: pass
    for s in streams: s.start()
    try:
        print(f"DBM cloud window {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC | dry_run={dry}")
        broker = AlpacaBroker(client, os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"), dry_run=dry)
        CloudRunner(broker, LiveEngine(cfg), Fan(), control, cfg, dry_run=dry,
                   runs_dir=os.getenv("RUNS_DIR", "runs")).run(L["window_hours"])
    finally:
        for s in reversed(streams): s.stop()
