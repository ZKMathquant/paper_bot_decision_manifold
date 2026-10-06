"""Cross-category meta-analysis: after every run (live OR historical, daily OR intraday), rebuild
runs/analysis/ from every run directory on disk -- one combined table + plots tracking how sessions
evolve over time, across categories. This is the "evolution of the evolution" view, and the future
do's/don'ts learner's natural starting dataset (one row per run with everything it needs)."""
import os, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_points_csv(path):
    """Tolerant reader: zero-scan runs leave a ~1-byte CSV that makes pd.read_csv raise EmptyDataError."""
    try:
        if os.path.getsize(path) <= 1:
            return pd.DataFrame()
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()

CATEGORIES = [("live", "live"), ("historical/daily", "hist-daily"), ("historical/intraday", "hist-intraday")]


def _run_dirs(runs_dir):
    out = []
    for cat, label in CATEGORIES:
        for d in sorted(glob.glob(os.path.join(runs_dir, *cat.split("/"), "run-*"))):
            if os.path.isdir(d):
                out.append((label, d))
    return out


def _summarize_run(label, d):
    meta = {}
    mp = os.path.join(d, "meta.json")
    if os.path.exists(mp):
        try:
            meta = json.load(open(mp))
        except Exception:
            meta = {}
    pts_p = os.path.join(d, "manifold_points.csv")
    row = dict(category=label, run_id=os.path.basename(d),
              started_at=meta.get("started_at"), ended_at=meta.get("ended_at"),
              start_equity=meta.get("start_equity"), final_equity=meta.get("final_equity"),
              pnl=meta.get("pnl"), pnl_pct=meta.get("pnl_pct"), liquidated_kind=meta.get("liquidated_kind"),
              n_scans=np.nan, mean_score=np.nan, mean_abs_lat0=np.nan, mean_abs_lat1=np.nan,
              hedge_effN=np.nan, arb_effN=np.nan, pct_calm=np.nan, pct_stress_plus=np.nan)
    if os.path.exists(pts_p):
        s = read_points_csv(pts_p)
        row["n_scans"] = len(s)
        if len(s):
            row["mean_score"] = s["score"].mean() if "score" in s else np.nan
            row["mean_abs_lat0"] = s["lat0"].abs().mean() if "lat0" in s else np.nan
            row["mean_abs_lat1"] = s["lat1"].abs().mean() if "lat1" in s else np.nan
            row["hedge_effN"] = s["hedge_effN"].mean() if "hedge_effN" in s else np.nan
            row["arb_effN"] = s["arb_effN"].mean() if "arb_effN" in s else np.nan
            if "state" in s:
                row["pct_calm"] = (s["state"] == "CALM").mean()
                row["pct_stress_plus"] = s["state"].isin(["STRESS", "CRISIS"]).mean()
    return row


def build_analysis(runs_dir="runs"):
    out_dir = os.path.join(runs_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    rows = [_summarize_run(label, d) for label, d in _run_dirs(runs_dir)]
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "summary.csv")
    df.to_csv(csv_path, index=False)
    xlsx_path = os.path.join(out_dir, "summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xl:
        df.to_excel(xl, sheet_name="all_runs", index=False)
        if len(df):
            df.groupby("category")[["pnl_pct", "hedge_effN", "arb_effN", "pct_calm", "pct_stress_plus"]] \
              .agg(["mean", "std", "count"]).to_excel(xl, sheet_name="by_category")

    files = [csv_path, xlsx_path]
    if len(df):
        order = pd.to_datetime(df["started_at"], format="mixed", errors="coerce", utc=True).ffill()
        idx = order.argsort()
        d2 = df.iloc[idx].reset_index(drop=True)
        x = np.arange(len(d2))

        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        for cat in d2["category"].unique():
            m = d2["category"] == cat
            ax[0].plot(x[m], d2.loc[m, "hedge_effN"], "o-", label=f"{cat} hedge")
            ax[1].plot(x[m], d2.loc[m, "arb_effN"], "o-", label=f"{cat} arb")
        ax[0].set_title("diversification evolution across ALL runs (hedge sleeve)"); ax[0].set_ylabel("effective N"); ax[0].legend(fontsize=7)
        ax[1].set_title("diversification evolution across ALL runs (arb sleeve)"); ax[1].set_ylabel("effective N"); ax[1].legend(fontsize=7)
        ax[1].set_xlabel("run sequence (chronological, all categories)")
        fig.tight_layout(); p1 = os.path.join(out_dir, "diversification_evolution.png"); fig.savefig(p1, dpi=110); plt.close(fig)

        fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        for cat in d2["category"].unique():
            m = d2["category"] == cat
            ax[0].plot(x[m], d2.loc[m, "pnl_pct"], "o-", label=cat)
            ax[1].plot(x[m], d2.loc[m, "pct_stress_plus"] * 100, "o-", label=cat)
        ax[0].axhline(0, color="gray", lw=.7); ax[0].set_title("run PnL % across ALL runs"); ax[0].legend(fontsize=7)
        ax[1].set_title("% of scans in STRESS/CRISIS, across ALL runs"); ax[1].set_ylabel("%"); ax[1].legend(fontsize=7)
        ax[1].set_xlabel("run sequence (chronological, all categories)")
        fig.tight_layout(); p2 = os.path.join(out_dir, "pnl_regime_evolution.png"); fig.savefig(p2, dpi=110); plt.close(fig)
        files += [p1, p2]
    return files
