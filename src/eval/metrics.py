from __future__ import annotations

import numpy as np

FS = 360



def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def prd(pred: np.ndarray, target: np.ndarray) -> float:
    num = np.sum((target - pred) ** 2)
    den = np.sum(target ** 2) + 1e-12
    return float(100.0 * np.sqrt(num / den))


def snr_db(clean: np.ndarray, residual_noise: np.ndarray) -> float:
    """SNR = 10 log10( P_clean / P_noise )。"""
    pc = np.mean(clean ** 2) + 1e-12
    pn = np.mean(residual_noise ** 2) + 1e-12
    return float(10.0 * np.log10(pc / pn))


def snr_improvement(noisy: np.ndarray, denoised: np.ndarray, clean: np.ndarray) -> float:
    """SNR_imp = SNR(denoised) - SNR(noisy), dB。"""
    return snr_db(clean, denoised - clean) - snr_db(clean, noisy - clean)


def pearson_corr(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred - pred.mean()
    t = target - target.mean()
    den = np.linalg.norm(p) * np.linalg.norm(t) + 1e-12
    return float((p * t).sum() / den)



def qrs_slope_error(pred: np.ndarray, target: np.ndarray,
                    qrs_mask: np.ndarray | None = None) -> float:
    if qrs_mask is None:
        qrs_mask = np.abs(target) > np.median(np.abs(target))
    dp = np.abs(np.diff(pred))
    dt = np.abs(np.diff(target))
    m = qrs_mask[:-1] | qrs_mask[1:]
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(dp[m] - dt[m])))


def derivative_corr(pred: np.ndarray, target: np.ndarray) -> float:
    return pearson_corr(np.diff(pred), np.diff(target))


def stft_distance(pred: np.ndarray, target: np.ndarray,
                  nperseg: int = 256) -> float:
    from scipy.signal import stft
    _, _, zp = stft(pred, fs=FS, nperseg=nperseg)
    _, _, zt = stft(target, fs=FS, nperseg=nperseg)
    lp = np.log1p(np.abs(zp))
    lt = np.log1p(np.abs(zt))
    return float(np.mean(np.abs(lp - lt)))



def pointwise_f1(pred_mask: np.ndarray, true_mask: np.ndarray,
                 thr: float = 0.5) -> dict:
    p = (pred_mask > thr).astype(bool)
    t = true_mask.astype(bool)
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def _mask_to_events(mask: np.ndarray, min_len: int = 10) -> list[tuple[int, int]]:
    m = mask.astype(bool)
    edges = np.diff(m.astype(np.int8), prepend=0, append=0)
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_len]


def event_level_f1(pred_mask: np.ndarray, true_mask: np.ndarray,
                   tol: int = 36, thr: float = 0.5) -> dict:
    pe = _mask_to_events((pred_mask > thr).astype(np.int8))
    te = _mask_to_events(true_mask.astype(np.int8))
    used = set()
    tp = 0
    for ps, pe_ in pe:
        best, best_d = -1, tol + 1
        for i, (ts, te_) in enumerate(te):
            if i in used:
                continue
            d = max(abs(ps - ts), abs(pe_ - te_))
            if d <= tol and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used.add(best)
            tp += 1
    fp = len(pe) - tp
    fn = len(te) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": prec, "recall": rec, "f1": f1,
            "n_pred_events": len(pe), "n_true_events": len(te)}


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> float:
    probs = np.asarray(probs).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs > lo) & (probs <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(probs)) * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def multiclass_macro_f1(logits: np.ndarray, labels: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    f1s = []
    for c in range(logits.shape[1]):
        p = pred == c
        t = labels == c
        tp = int((p & t).sum())
        prec = tp / max(int(p.sum()), 1)
        rec = tp / max(int(t.sum()), 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-12))
    return float(np.mean(f1s))


def present_class_macro_f1(labels: np.ndarray, predictions: np.ndarray,
                           n_classes: int = 3) -> float:
    true = np.asarray(labels, dtype=int).reshape(-1)
    pred = np.asarray(predictions, dtype=int).reshape(-1)
    if len(true) != len(pred) or not len(true):
        return float("nan")
    scores = []
    for category in range(n_classes):
        actual = true == category
        estimated = pred == category
        if not actual.any() and not estimated.any():
            continue
        tp = int((actual & estimated).sum())
        fp = int((~actual & estimated).sum())
        fn = int((actual & ~estimated).sum())
        scores.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(scores)) if scores else float("nan")


def multilabel_auroc(logits: np.ndarray, labels: np.ndarray) -> dict:
    n_types = labels.shape[1]
    per_type, valid = {}, []
    for k in range(n_types):
        y = labels[:, k].astype(bool)
        s = logits[:, k]
        pos, neg = s[y], s[~y]
        if len(pos) == 0 or len(neg) == 0:
            per_type[k] = float("nan")
            continue
        # P(s_pos > s_neg) + 0.5 P(equal)
        diff = pos[:, None] - neg[None, :]
        auc = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
        per_type[k] = auc
        valid.append(auc)
    per_type["macro"] = float(np.mean(valid)) if valid else float("nan")
    return per_type



def detect_r_peaks(signal: np.ndarray, fs: int = FS) -> np.ndarray:
    try:
        import neurokit2 as nk
        _, info = nk.ecg_peaks(signal, sampling_rate=fs)
        peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
        peaks = peaks[np.isfinite(peaks)].astype(int)
        if len(peaks) > 0:
            return peaks
    except Exception:
        pass
    thr = 0.6 * np.max(np.abs(signal))
    above = np.abs(signal) > thr
    edges = np.diff(above.astype(np.int8), prepend=0)
    cand = np.where(edges == 1)[0]
    refr = int(0.2 * fs)
    peaks, last = [], -refr * 2
    for c in cand:
        if c - last >= refr:
            win = signal[c:c + refr // 2]
            if len(win):
                peaks.append(c + int(np.argmax(np.abs(win))))
                last = c
    return np.asarray(peaks, dtype=int)


def rpeak_metrics(pred_peaks: np.ndarray, true_peaks: np.ndarray,
                  tol_ms: float = 150.0, fs: int = FS) -> dict:
    tol = int(round(tol_ms * fs / 1000.0))
    tp_set, used = 0, set()
    for p in pred_peaks:
        best, best_d = -1, tol + 1
        for i, t in enumerate(true_peaks):
            if i in used:
                continue
            d = abs(int(p) - int(t))
            if d <= tol and d < best_d:
                best, best_d = i, d
        if best >= 0:
            used.add(best)
            tp_set += 1
    tp = tp_set
    fp = len(pred_peaks) - tp
    fn = len(true_peaks) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn,
            "MP": fn / max(tp + fn, 1), "WP": fp / max(tp + fp, 1),
            "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "n_pred": len(pred_peaks), "n_true": len(true_peaks)}


def rr_intervals(peaks: np.ndarray, fs: int = FS) -> np.ndarray:
    if len(peaks) < 2:
        return np.array([])
    return np.diff(peaks) / fs


def rr_error(pred_peaks: np.ndarray, true_peaks: np.ndarray) -> float:
    rp, rt = rr_intervals(pred_peaks), rr_intervals(true_peaks)
    if len(rp) < 3 or len(rt) < 3:
        return float("nan")
    n = min(len(rp), len(rt))
    return float(np.median(np.abs(rp[:n] - rt[:n])))


def hrv_features(peaks: np.ndarray, fs: int = FS) -> dict:
    rr = rr_intervals(peaks, fs)
    out = {"sdnn": float("nan"), "rmssd": float("nan"),
           "lf": float("nan"), "hf": float("nan"), "lf_hf": float("nan")}
    if len(rr) < 3:
        return out
    out["sdnn"] = float(np.std(rr, ddof=1))
    out["rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) > 3 else float("nan")
    if len(rr) >= 8:
        rr_times = np.cumsum(rr)
        rr_times = rr_times - rr_times[0]
        time_grid = np.arange(0, rr_times[-1], 0.25)
        if len(time_grid) >= 4:
            rr_resamp = np.interp(time_grid, rr_times, rr)
            rr_resamp = rr_resamp - rr_resamp.mean()
            n = len(rr_resamp)
            win = np.hanning(n)
            spec = np.abs(np.fft.rfft(rr_resamp * win)) ** 2
            freqs = np.fft.rfftfreq(n, d=0.25)
            lf = float(spec[(freqs >= 0.04) & (freqs < 0.15)].sum())
            hf = float(spec[(freqs >= 0.15) & (freqs < 0.40)].sum())
            out["lf"], out["hf"] = lf, hf
            out["lf_hf"] = lf / hf if hf > 0 else float("nan")
    return out


def hrv_consistency(denoised_peaks: np.ndarray, clean_peaks: np.ndarray) -> dict:
    hd = hrv_features(denoised_peaks)
    hc = hrv_features(clean_peaks)
    return {k: abs(hd[k] - hc[k]) for k in hd}



def cohen_kappa(labels: np.ndarray, predictions: np.ndarray,
                n_classes: int = 3) -> float:
    y = np.asarray(labels, dtype=int).reshape(-1)
    p = np.asarray(predictions, dtype=int).reshape(-1)
    if len(y) != len(p):
        raise ValueError("labels and predictions differ in length")
    valid = (y >= 0) & (y < n_classes) & (p >= 0) & (p < n_classes)
    if not valid.any():
        return float("nan")
    y, p = y[valid], p[valid]
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    n = len(y)
    observed = np.trace(cm) / n
    expected = float((cm.sum(axis=1) * cm.sum(axis=0)).sum() / (n * n))
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else float("nan")
    return float((observed - expected) / (1.0 - expected))



def aggregate(rows: list[dict], keys: list[str] | None = None) -> dict:
    if not rows:
        return {}
    keys = keys or [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_median"] = float(np.nanmedian(vals))
        out[f"{k}_n"] = int(np.isfinite(vals).sum())
    return out
