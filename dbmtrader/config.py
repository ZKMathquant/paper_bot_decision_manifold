"""Single source of truth: universe, roles, boundaries. Backtest, live bot and cloud
deploy all read this exact dict (same pattern as v6's STRATEGY_CONFIG)."""
from copy import deepcopy

# role: core  = risk-asset sleeve (long-biased, vol-targeted)
#       hedge = candidates for the min-CVaR hedge sleeve (never held for alpha)
UNIVERSE = {
    # ticker: (role, asset_class, causal story)
    "SPY": ("core", "us_equity", "broad US beta; also the market factor used everywhere"),
    "QQQ": ("core", "us_equity", "growth/duration-sensitive equity"),
    "IWM": ("core", "us_equity", "small caps: credit-sensitive, first to break in stress"),
    "EFA": ("core", "intl_equity", "developed ex-US equity"),
    "EEM": ("core", "em_equity", "EM equity, USD-liquidity sensitive"),
    "XLE": ("core", "sector", "energy: inflation/commodity regime diversifier"),
    "XLU": ("core", "sector", "utilities: defensive equity, rates sensitive"),
    "HYG": ("core", "credit", "high-yield credit: equity-like tail, early stress tell"),
    "IEF": ("core", "rates", "7-10y treasuries: flight-to-quality in deflationary stress"),
    "GLD": ("core", "commodity", "gold: real-rate / debasement hedge"),
    "SH":  ("hedge", "inverse_equity", "-1x SPY; long-only way to be short equity beta"),
    "TLT": ("hedge", "rates", "long duration treasuries: convex flight-to-quality"),
    "UUP": ("hedge", "fx", "long USD: wins in dollar-liquidity squeezes"),
    "BIL": ("hedge", "cash", "T-bill proxy: parking bucket, zero-risk residual"),
}
CANDIDATE_PAIRS = [
    ("QQQ", "SPY", "growth vs broad: relative-value mean reversion"),
    ("IWM", "SPY", "size spread: credit-cycle driven"),
    ("GLD", "IEF", "real-rate complex: both duration-linked"),
    ("HYG", "IEF", "credit spread proxy: cointegrated via default-free rate"),
    ("EFA", "SPY", "developed-ex-US vs US equity"),
    ("EEM", "EFA", "EM vs DM: dollar cycle"),
    ("XLE", "SPY", "energy vs market: commodity beta spread"),
]
VIX_TICKERS = ("^VIX", "^VIX3M")   # optional implied-vol inputs (yfinance)

CONFIG = dict(
    seed=7,
    history_years=15, min_history_days=756,
    retrain_every_days=63,
    # B1: vol-surface flipping boundary. Trained on SIMULATED regime-switching paths,
    # features are the realized-vol proxies of notebook Part 1.5 (same functions live).
    flip=dict(horizon_days=5, n_sim_paths=40, sim_len=1500, svm_C=2.0, svm_gamma="scale",
              max_train=5000, rv_short=5, rv_long=63,
              sim_vol=(0.0075, 0.022), sim_jump_p=(0.004, 0.05), sim_jump_sd=(0.012, 0.03),
              sim_p_c2s=0.006, sim_p_s2c=0.07, sim_drift=(0.0005, -0.0015)),
    # B2: latent manifold trained on "normal" windows only (Part 2)
    manifold=dict(window=10, latent=4, hidden=32, epochs=200, normal_quantile=0.6,
                  err_pctile_lo=0.90, err_pctile_hi=0.995, l2=1e-3),
    # B3: containment / survival boundary (Part 3)
    contain=dict(horizon_days=21, n_paths=1500, block=5, blowup_frac=0.10, eps=0.05,
                 corr_break_grid=(0.0, 0.5, 1.0), lookback_days=1260,
                 g_max=1.5, grid_g=(0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5),
                 pdt_capital=25_000.0, pdt_bp_mult=2.0, full_bp_mult=4.0, reg_t_initial=0.5),
    # regime state machine over the composite boundary score
    regime=dict(w_flip=0.45, w_manifold=0.35, w_vix=0.20,
                theta=(0.30, 0.55, 0.80), hysteresis=0.06, min_dwell_days=2,
                risk_scale=(1.0, 0.70, 0.35, 0.0),
                arb_scale=(1.0, 0.8, 0.4, 0.0),
                z_entry_mult=(1.0, 1.25, 1.6, 9.9)),
    core=dict(target_vol=0.10, mom_lookback=126, mom_skip=5, vol_lookback=42,
              max_weight=0.30, breadth_floor=2),
    arb=dict(coint_lookback=252, adf_p_max=0.10, hl_min=2.0, hl_max=45.0, z_entry=2.0,
             z_exit=0.5, z_stop=3.6, pair_gross=0.06, allow_short=False),
    hedge=dict(tail_q=0.10, lookback=504, max_hedge=0.60, on_score=0.30, full_score=0.80,
               grid=tuple(i / 20 for i in range(0, 21))),
    port=dict(max_gross=1.0, cost_bps=2.0, no_trade_band=0.015, min_order_usd=25.0),
    live=dict(max_run_loss_pct=3.0, take_profit_pct=None, intraday_shock_sigma=3.0,
              scan_minutes=30, poll_seconds=60, window_hours=5.5, on_end="flatten"),
)

def get_config(**overrides):
    cfg = deepcopy(CONFIG)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg

def tickers(role=None):
    return [t for t, (r, *_) in UNIVERSE.items() if role is None or r == role]

def arb_tickers():
    """Every ticker that appears as a leg of a candidate stat-arb pair."""
    out = []
    for a, b, _ in CANDIDATE_PAIRS:
        for t in (a, b):
            if t not in out:
                out.append(t)
    return out
