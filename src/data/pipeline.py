from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly


@dataclass
class QualityFlags:
    saturated: bool = False
    flatline: bool = False
    dropout: bool = False
    notes: dict = field(default_factory=dict)


def resample_to(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float64)
    g = np.gcd(fs_in, fs_out)
    return resample_poly(x.astype(np.float64), fs_out // g, fs_in // g)


def bandpass(x: np.ndarray, fs: float, low: float = 1.0, high: float = 45.0,
             order: int = 2) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x)


def robust_scale(x: np.ndarray, mad_scale: float = 1.4826, clip: float = 5.0,
                 fixed_stats: dict | None = None):
    if fixed_stats is not None:
        med = float(fixed_stats["median"])
        mad = max(float(fixed_stats["mad"]), 1e-8)
    else:
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        mad = max(mad, 1e-8)
    scaled = np.clip((x - med) / (mad * mad_scale), -clip, clip)
    return scaled, {"median": med, "mad": mad,
                    "source": "fixed_train" if fixed_stats is not None else "record"}


def minmax_scale(x: np.ndarray, eps: float = 1e-8):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / max(hi - lo, eps), {"min": lo, "max": hi}


def flag_artifacts(x: np.ndarray, fs: float, cfg: dict) -> QualityFlags:
    q = QualityFlags()
    n = len(x)
    peak = np.max(np.abs(x))
    q.saturated = bool(peak > 0 and np.mean(np.abs(x) >= 0.98 * peak) > 0.01)
    win = max(1, int(cfg.get("flatline_len_s", 0.5) * fs))
    if n >= win:
        step = max(1, win // 2)
        ranges = np.array([np.ptp(x[i:i + win]) for i in range(0, n - win + 1, step)])
        q.flatline = bool(np.any(ranges < 1e-6))
    if n >= win:
        zeros = np.array([np.all(np.abs(x[i:i + win]) < 1e-8) for i in range(0, n - win + 1, win)])
        q.dropout = bool(np.any(zeros))
    q.notes = {"n_samples": n, "fs": fs}
    return q


def preprocess_record(x: np.ndarray, fs_in: int, fs_out: int, cfg: dict):
    x = resample_to(x, fs_in, fs_out)
    x = bandpass(x, fs_out, *cfg["bandpass"], order=cfg.get("bandpass_order", 2))
    if cfg.get("scaling", "robust") == "robust":
        robust_cfg = dict(cfg.get("robust", {}))
        stats_source = robust_cfg.pop("stats_source", "record")
        fixed_stats = robust_cfg.pop("fixed_stats", None) \
            if stats_source == "fixed_train" else None
        if stats_source == "fixed_train" and not fixed_stats:
            raise ValueError("stats_source=fixed_train requires preprocess.robust.fixed_stats"
                             " (generate it with scripts/compute_fixed_stats.py first)")
        x, stats = robust_scale(x, fixed_stats=fixed_stats, **robust_cfg)
    else:
        x, stats = minmax_scale(x)
    flags = flag_artifacts(x, fs_out, cfg)
    return {"x": x, "fs": fs_out, "scale_stats": stats, "flags": flags}
