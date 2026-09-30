"""Alpaca paper broker adapter. Stateless: every rebalance starts from the account's ACTUAL holdings,
so restarting the bot (new GitHub Actions run) resumes cleanly. Long-only unless allow_short."""
import math
from .portfolio import apply_band

def _num(x, d=0.0):
    try: return float(x)
    except Exception: return d

class AlpacaBroker:
    def __init__(self, client, api_key=None, api_secret=None, price_fn=None, dry_run=False, log=print, tag=None):
        self.client, self.dry_run, self.log = client, dry_run, log
        self._price_fn, self._data = price_fn, None
        self._seen = set()
        # every order this run submits is tagged client_order_id=<tag>-<n>, so fills/positions from
        # OTHER activity on a shared paper account (other bots, manual tests) never leak into our
        # journal or Discord feed. tag=None (e.g. dry-run/backtest use) disables tagging, not filtering.
        self.tag = tag; self._n = 0
        if price_fn is None and api_key and api_secret:
            try:
                from alpaca.data.historical import StockHistoricalDataClient
                self._data = StockHistoricalDataClient(api_key, api_secret)
            except Exception as e:
                self.log(f"  ! data client unavailable ({e}); falling back to position prices")

    # -------------------------------------------------------------- state
    def equity(self): return _num(self.client.get_account().portfolio_value)
    def cash(self): return _num(self.client.get_account().cash)
    def is_open(self): return bool(self.client.get_clock().is_open)
    def clock(self): return self.client.get_clock()

    def positions(self):
        out = {}
        for p in self.client.get_all_positions():
            out[p.symbol] = dict(qty=_num(p.qty), mv=_num(p.market_value), price=_num(p.current_price),
                                 upl=_num(p.unrealized_pl))
        return out

    def last_prices(self, symbols):
        symbols = list(symbols)
        if self._price_fn:
            return self._price_fn(symbols)
        out = {}
        if self._data is not None:
            try:
                from alpaca.data.requests import StockLatestTradeRequest
                r = self._data.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbols))
                out = {s: float(t.price) for s, t in r.items()}
            except Exception as e:
                self.log(f"  ! latest-trade fetch failed ({e})")
        for s, p in self.positions().items():
            out.setdefault(s, p["price"])
        return out

    # -------------------------------------------------------------- orders
    def _coid(self):
        self._n += 1
        return f"{self.tag}-{self._n}" if self.tag else None

    def _submit(self, sym, side, notional=None, qty=None):
        if self.dry_run:
            self.log(f"  [DRY] {side} {sym} notional={notional} qty={qty}"); return {"id": None, "symbol": sym}
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        s = OrderSide.BUY if side == "buy" else OrderSide.SELL
        try:
            o = self.client.submit_order(MarketOrderRequest(symbol=sym, side=s, time_in_force=TimeInForce.DAY,
                                                            client_order_id=self._coid(),
                                                            **({"notional": round(notional, 2)} if notional else {"qty": qty})))
            return {"id": str(o.id), "symbol": sym}
        except Exception as e:
            if notional and "fraction" in str(e).lower():          # not fractionable -> whole shares
                px = self.last_prices([sym]).get(sym)
                if px:
                    q = math.floor(notional / px)
                    if q >= 1:
                        return self._submit(sym, side, qty=q)
            self.log(f"  x order {side} {sym} failed: {e}")
            return None

    def rebalance(self, target, band=0.015, min_order_usd=25.0, force=False, allow_short=False, max_gross=1.0):
        """Move actual holdings toward target weights (fractions of equity). Returns list of executed orders."""
        E = self.equity()
        pos = self.positions()
        cur = {s: p["mv"] / E for s, p in pos.items() if E > 0}
        tgt = {s: w for s, w in target.items() if allow_short or w > 0}
        g = sum(abs(w) for w in tgt.values())
        if g > max_gross:                                         # hard gross cap, last line of defence
            tgt = {s: w * max_gross / g for s, w in tgt.items()}
        new = apply_band(cur, tgt, band, force=force)
        orders = []
        sells = [(s, cur.get(s, 0.0) - new.get(s, 0.0)) for s in cur if cur.get(s, 0.0) - new.get(s, 0.0) > 1e-9]
        buys = [(s, new.get(s, 0.0) - cur.get(s, 0.0)) for s in new if new.get(s, 0.0) - cur.get(s, 0.0) > 1e-9]
        for s, dw in sells:
            if s not in new or new[s] < 1e-9:                     # full exit
                if self.dry_run: self.log(f"  [DRY] close {s}")
                else:
                    try: self.client.close_position(s); orders.append(dict(side="sell", symbol=s, notional=pos[s]["mv"]))
                    except Exception as e: self.log(f"  x close {s} failed: {e}")
                continue
            usd = dw * E
            if usd >= min_order_usd:
                o = self._submit(s, "sell", notional=usd)
                if o: orders.append({**o, "side": "sell", "symbol": s, "notional": usd})
        budget = max(0.0, min(self.cash() + sum(dw * E for _, dw in sells) * 0.98, max_gross * E))
        for s, dw in sorted(buys, key=lambda x: -x[1]):
            usd = min(dw * E, budget)
            if usd >= min_order_usd:
                o = self._submit(s, "buy", notional=usd)
                if o: orders.append({**o, "side": "buy", "symbol": s, "notional": usd}); budget -= usd
        return orders

    def close_all(self):
        if self.dry_run:
            self.log("  [DRY] close_all_positions(cancel_orders=True)"); return True
        self.client.close_all_positions(cancel_orders=True); return True

    def new_fills(self, since=None, universe=None):
        """Filled orders not yet reported, restricted to THIS run: by client_order_id tag when we
        tagged our own orders, and always by `universe` (belt-and-braces against a shared paper
        account that has other bots / manual trades / crypto orders on it)."""
        if self.dry_run: return []
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            orders = self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=100, after=since))
        except Exception as e:
            self.log(f"  ! fills poll failed: {e}"); return []
        out = []
        for o in orders:
            if not str(o.status).lower().endswith("filled") or str(o.id) in self._seen:
                continue
            if universe is not None and o.symbol not in universe:
                continue
            coid = getattr(o, "client_order_id", None) or ""
            if self.tag and not coid.startswith(self.tag):
                continue
            self._seen.add(str(o.id)); out.append(o)
        return out
