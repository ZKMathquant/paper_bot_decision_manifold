import numpy as np

def apply_band(prev, target, band, force=False):
    """No-trade region: keep prev weight for an asset unless |target-prev| >= band, the target is
    flat (always close out), or `force` (regime change / risk reduction bypasses the band)."""
    out = {}
    for t in set(prev) | set(target):
        p, w = prev.get(t, 0.0), target.get(t, 0.0)
        out[t] = w if (force or abs(w - p) >= band or abs(w) < 1e-9) else p
    return {t: v for t, v in out.items() if abs(v) > 1e-9}

def turnover(prev, new):
    return sum(abs(new.get(t, 0.0) - prev.get(t, 0.0)) for t in set(prev) | set(new))
