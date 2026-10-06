"""Per-run trading journal: records every scan and fill of a live window, then writes plots,
an orders+PnL log and a diversification workbook under runs/<run_id>/, and rebuilds the
cross-run overlays under runs/_overlay/ by reading every sibling run directory on disk (the
GitHub Actions checkout already has the full history locally -- no API calls needed here).

Honesty note: this bot's boundary scores are refit once per calendar day (see strategy.py), so
within ONE run the (flip, manifold) sub-scores are close to a single point; what genuinely moves
intraday is the composite `score` after the shock floor (live.py intraday_floor) and, obviously,
positions/PnL as fills happen. The trajectory plot shows both: a time series of composite score
+ state (the real intraday motion) and the (flip, manifold) point in context of many other runs
(the cross-run overlay is where a "manifold of sessions" pattern, if any, would show up).
"""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import UNIVERSE, tickers, arb_tickers

HEDGE = tickers("hedge")
ARB = arb_tickers()


def _share_and_effN(weights, names):
    """weights: {ticker: signed weight}. Returns (share dict over `names`, effective-N)."""
    w = np.array([abs(weights.get(t, 0.0)) for t in names], dtype=float)
    tot = w.sum()
    if tot <= 1e-12:
        return {t: 0.0 for t in names}, 0.0
    share = w / tot
    hhi = float((share ** 2).sum())
    return dict(zip(names, share)), (1.0 / hhi if hhi > 0 else 0.0)


def migrate_legacy_runs(runs_dir="runs"):
    """One-time, idempotent: the first version of this bot wrote runs/run-*/ and runs/_overlay/ at
    the top level. Move them under runs/live/ so old and new runs end up in the same place. Safe to
    call every run (no-ops once migrated)."""
    import shutil
    legacy = [d for d in glob.glob(os.path.join(runs_dir, "run-*")) if os.path.isdir(d)]
    if not legacy and not os.path.exists(os.path.join(runs_dir, "index.csv")):
        return []
    dest = os.path.join(runs_dir, "live")
    os.makedirs(dest, exist_ok=True)
    moved = []
    for d in legacy:
        t = os.path.join(dest, os.path.basename(d))
        if not os.path.exists(t):
            shutil.move(d, t); moved.append(t)
    for extra in ("_overlay", "index.csv"):
        src = os.path.join(runs_dir, extra)
        if os.path.exists(src) and not os.path.exists(os.path.join(dest, extra)):
            shutil.move(src, os.path.join(dest, extra)); moved.append(os.path.join(dest, extra))
    return moved


def read_points_csv(path):
    """Tolerant reader: a run that recorded zero scans leaves a ~1-byte manifold_points.csv, which
    makes pd.read_csv raise EmptyDataError and would take down every later analysis/overlay build."""
    try:
        if os.path.getsize(path) <= 1:
            return pd.DataFrame()
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()


class RunJournal:
    def __init__(self, runs_dir, run_id, meta, category="live"):
        """category: 'live' | 'historical/intraday' | 'historical/daily' -- each gets its own
        subtree (runs/<category>/run-id and runs/<category>/_overlay), so live and historical
        replay runs never mix in the per-category overlays. A separate cross-category analysis
        (see analysis.py) scans every category together."""
        self.category_dir = os.path.join(runs_dir, *category.split("/"))
        self.dir = os.path.join(self.category_dir, run_id)
        self.runs_dir, self.category, self.run_id, self.meta = runs_dir, category, run_id, dict(meta)
        os.makedirs(self.dir, exist_ok=True)
        self.scans = []       # list of dict rows (one per scan_and_trade)
        self.fills = []       # list of dict rows (one per filled order)
        self.train_bg = None  # cached (N,2) B2 training-manifold background, set once

    # ------------------------------------------------------------------ recording (called live)
    def set_background(self, latent_bg):
        if latent_bg is not None and self.train_bg is None:
            self.train_bg = np.asarray(latent_bg)

    def record_scan(self, ts, diag, target, equity, pnl, pnl_pct):
        # lat0/lat1 (plotted) prefer the LIVE intraday-updated point -- the one that actually moves
        # scan-to-scan as prices tick -- and fall back to the frozen end-of-day point when there is
        # no live price feed (historical daily-mode replay: there each row IS a new day, so the
        # frozen point already moves day-to-day; see historical.py).
        lat = diag.get("live_latent") or diag.get("latent")
        dlat = diag.get("latent")
        row = dict(t=ts, state=diag.get("state"), score=diag.get("score"), flip=diag.get("flip"),
                   manifold=diag.get("manifold"), vix=diag.get("vix"), spy_z=diag.get("intraday_spy_z"),
                   live_flip=diag.get("live_flip"), m_star=diag.get("m_star"), contain_scale=diag.get("contain_scale"),
                   hedge_intensity=diag.get("hedge_intensity"), gross=diag.get("gross"),
                   equity=equity, pnl=pnl, pnl_pct=pnl_pct,
                   lat0=None if lat is None else lat[0], lat1=None if lat is None else lat[1],
                   daily_lat0=None if dlat is None else dlat[0], daily_lat1=None if dlat is None else dlat[1])
        hs, he = _share_and_effN(target, HEDGE)
        as_, ae = _share_and_effN(target, ARB)
        for t in HEDGE:
            row[f"hedge_w_{t}"] = hs[t]
        row["hedge_effN"] = he
        for t in ARB:
            row[f"arb_w_{t}"] = as_[t]
        row["arb_effN"] = ae
        self.scans.append(row)

    def record_fills(self, fills):
        for o in fills:
            self.fills.append(dict(t=str(getattr(o, "filled_at", "") or getattr(o, "updated_at", "")),
                                    order_id=str(o.id), symbol=o.symbol, side=str(o.side).rsplit(".", 1)[-1].lower(),
                                    qty=float(o.filled_qty), price=float(o.filled_avg_price or 0.0),
                                    notional=float(o.filled_qty) * float(o.filled_avg_price or 0.0)))

    # ------------------------------------------------------------------ diversification snapshot
    def diversification_summary(self, target):
        """Latest-scan (asset share, effective-N) for hedge and arb sleeves -- for the Discord line."""
        hs, he = _share_and_effN(target, HEDGE)
        as_, ae = _share_and_effN(target, ARB)
        return dict(hedge=hs, hedge_effN=he, arb=as_, arb_effN=ae)

    # ------------------------------------------------------------------ finalize (called once at run end)
    def finalize(self, end_meta):
        self.meta.update(end_meta)
        S = pd.DataFrame(self.scans)
        F = pd.DataFrame(self.fills, columns=["t", "order_id", "symbol", "side", "qty", "price", "notional"])
        S.to_csv(os.path.join(self.dir, "manifold_points.csv"), index=False)
        F.to_csv(os.path.join(self.dir, "orders_filled.csv"), index=False)
        json.dump(self.meta, open(os.path.join(self.dir, "meta.json"), "w"), indent=2, default=str)
        self._write_diversification_xlsx(S)
        self._plot_trajectory(S, os.path.join(self.dir, "manifold_trajectory.png"))
        self._plot_diversification(S, os.path.join(self.dir, "diversification.png"))
        self._append_index_row()
        overlay_paths = self.build_overlays()
        files = [os.path.join(self.dir, f) for f in
                 ("manifold_points.csv", "orders_filled.csv", "meta.json", "diversification.xlsx",
                  "manifold_trajectory.png", "diversification.png")]
        return dict(run_files=files, index_csv=os.path.join(self.category_dir, "index.csv"), overlay_files=overlay_paths)

    def _write_diversification_xlsx(self, S):
        path = os.path.join(self.dir, "diversification.xlsx")
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            for label, names, effcol in (("hedge", HEDGE, "hedge_effN"), ("arb", ARB, "arb_effN")):
                cols = ["t"] + [f"{label}_w_{t}" for t in names] + [effcol]
                sheet = S[cols].rename(columns={f"{label}_w_{t}": t for t in names}, errors="ignore") if len(S) else pd.DataFrame(columns=cols)
                sheet = sheet.rename(columns={effcol: "effective_N"})
                sheet.to_excel(xl, sheet_name=label, index=False)
                summ = pd.DataFrame({"asset": names,
                                     "mean_share": [S.get(f"{label}_w_{t}", pd.Series(dtype=float)).mean() for t in names],
                                     "max_share": [S.get(f"{label}_w_{t}", pd.Series(dtype=float)).max() for t in names]})
                summ.to_excel(xl, sheet_name=f"{label}_summary", index=False)
        return path

    def _plot_trajectory(self, S, path):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        if len(S):
            t = pd.to_datetime(S["t"])
            colors = S["state"].map({"CALM": "tab:green", "WATCH": "tab:orange", "STRESS": "tab:red", "CRISIS": "black"}).fillna("gray")
            ax[0].plot(t, S["score"], color="steelblue", lw=1.2, zorder=1)
            ax[0].scatter(t, S["score"], c=colors, s=18, zorder=2)
            ax[0].set_title("composite score & regime over the run (the real intraday motion)")
            ax[0].set_ylabel("score"); ax[0].tick_params(axis="x", rotation=30)
        if self.train_bg is not None:
            ax[1].scatter(self.train_bg[:, 0], self.train_bg[:, 1], s=4, alpha=.25, color="gray", label="B2 training manifold")
        if len(S) and S["lat0"].notna().any():
            ax[1].plot(S["lat0"], S["lat1"], "-o", color="crimson", ms=4, lw=1, label=self.run_id)
            ax[1].scatter(S["lat0"].iloc[-1:], S["lat1"].iloc[-1:], color="crimson", s=80, marker="*", zorder=5)
        ax[1].set_title("this run on the B2 latent manifold"); ax[1].legend(fontsize=7)
        fig.suptitle(f"DBM run {self.run_id}"); fig.tight_layout()
        fig.savefig(path, dpi=110); plt.close(fig)

    def _plot_diversification(self, S, path):
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
        for a, names, effcol, label in ((ax[0], HEDGE, "hedge_effN", "hedge"), (ax[1], ARB, "arb_effN", "arb")):
            if len(S):
                t = pd.to_datetime(S["t"])
                cols = [f"{label}_w_{n}" for n in names if f"{label}_w_{n}" in S]
                a.stackplot(t, *[S[c] for c in cols], labels=names, alpha=.85)
                a2 = a.twinx(); a2.plot(t, S[effcol], color="black", lw=1.3, label="effective N")
                a2.set_ylabel("effective N"); a.tick_params(axis="x", rotation=30)
            a.set_title(f"{label} sleeve diversification over the run"); a.set_ylabel("weight share")
            if a.get_legend_handles_labels()[0]:
                a.legend(loc="upper left", fontsize=7)
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

    def _append_index_row(self):
        path = os.path.join(self.category_dir, "index.csv")
        row = {**{k: self.meta.get(k) for k in
                  ("run_id", "started_at", "ended_at", "dry_run", "on_end", "window_hours",
                   "start_equity", "final_equity", "pnl", "pnl_pct", "liquidated_kind")},
               "n_scans": len(self.scans), "n_fills": len(self.fills)}
        df = pd.DataFrame([row])
        df.to_csv(path, mode="a", index=False, header=not os.path.exists(path))

    # ------------------------------------------------------------------ cross-run overlays (reads disk)
    def build_overlays(self):
        out_dir = os.path.join(self.category_dir, "_overlay")
        os.makedirs(out_dir, exist_ok=True)
        run_dirs = sorted(d for d in glob.glob(os.path.join(self.category_dir, "run-*")) if os.path.isdir(d))
        fig, ax = plt.subplots(figsize=(7, 6))
        if self.train_bg is not None:
            ax.scatter(self.train_bg[:, 0], self.train_bg[:, 1], s=4, alpha=.2, color="gray", label="B2 training manifold")
        cmap = plt.get_cmap("viridis")
        for i, rd in enumerate(run_dirs):
            f = os.path.join(rd, "manifold_points.csv")
            if not os.path.exists(f):
                continue
            s = read_points_csv(f)
            if s.empty or "lat0" not in s or s["lat0"].isna().all():
                continue
            c = cmap(i / max(1, len(run_dirs) - 1))
            ax.plot(s["lat0"], s["lat1"], "-", color=c, alpha=.6, lw=1)
            ax.scatter(s["lat0"].iloc[-1:], s["lat1"].iloc[-1:], color=c, s=30)
        ax.set_title(f"manifold overlay [{self.category}]: {len(run_dirs)} runs so far (lighter=earlier, darker=later)")
        fig.tight_layout(); p1 = os.path.join(out_dir, "manifold_overlay.png"); fig.savefig(p1, dpi=110); plt.close(fig)

        rows = []
        for rd in run_dirs:
            f = os.path.join(rd, "manifold_points.csv")
            if not os.path.exists(f):
                continue
            s = read_points_csv(f)
            if s.empty:
                continue
            rows.append(dict(run_id=os.path.basename(rd), hedge_effN=s["hedge_effN"].mean() if "hedge_effN" in s else np.nan,
                             arb_effN=s["arb_effN"].mean() if "arb_effN" in s else np.nan))
        fig, ax = plt.subplots(figsize=(9, 4))
        if rows:
            d = pd.DataFrame(rows)
            ax.plot(d["run_id"], d["hedge_effN"], "-o", label="hedge effective N")
            ax.plot(d["run_id"], d["arb_effN"], "-o", label="arb effective N")
        ax.set_title(f"diversification [{self.category}]: mean effective N per run")
        ax.tick_params(axis="x", rotation=60, labelsize=7); ax.legend()
        fig.tight_layout(); p2 = os.path.join(out_dir, "diversification_overlay.png"); fig.savefig(p2, dpi=110); plt.close(fig)
        return [p1, p2]
