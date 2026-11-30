from __future__ import annotations

import numpy as np
import pandas as pd

QUALITY_NAMES = ("good", "noisy", "discard")


def _pearson(first: np.ndarray, second: np.ndarray) -> float:
    x = np.asarray(first, dtype=np.float64).reshape(-1)
    y = np.asarray(second, dtype=np.float64).reshape(-1)
    if x.shape != y.shape or not len(x):
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denominator) if denominator > 1e-12 else float("nan")


def explanation_metrics(noisy: np.ndarray, clean: np.ndarray, denoised: np.ndarray,
                        residual: np.ndarray, mask_prob: np.ndarray | None = None,
                        local_mask: np.ndarray | None = None,
                        global_label: np.ndarray | None = None) -> dict:
    noisy = np.asarray(noisy, dtype=np.float64).reshape(-1)
    clean = np.asarray(clean, dtype=np.float64).reshape(-1)
    denoised = np.asarray(denoised, dtype=np.float64).reshape(-1)
    residual = np.asarray(residual, dtype=np.float64).reshape(-1)
    result = {
        "identity_max_error": float(np.max(np.abs(denoised + residual - noisy))),
        "residual_target_corr": _pearson(residual, noisy - clean),
        "mask_residual_corr": float("nan"),
        "outside_predicted_mask_residual_ratio": float("nan"),
        "outside_true_mask_residual_ratio": float("nan"),
        "outside_true_mask_rmse": float("nan"),
        "global_artifact_present": float("nan"),
    }
    energy = float(np.sum(residual ** 2))
    global_present = False
    if global_label is not None:
        global_present = bool(np.sum(np.asarray(global_label)) > 0)
        result["global_artifact_present"] = float(global_present)
    if mask_prob is not None and (global_label is None or not global_present):
        probability = np.asarray(mask_prob, dtype=np.float64).reshape(-1)
        outside = probability < 0.5
        result["mask_residual_corr"] = _pearson(probability, np.abs(residual))
        result["outside_predicted_mask_residual_ratio"] = float(
            np.sum(residual[outside] ** 2) / max(energy, 1e-12))
    if local_mask is not None and global_label is not None and not global_present:
        local = np.asarray(local_mask).reshape(-1) > 0.5
        outside = ~local
        result["outside_true_mask_residual_ratio"] = float(
            np.sum(residual[outside] ** 2) / max(energy, 1e-12))
        if outside.any():
            result["outside_true_mask_rmse"] = float(np.sqrt(np.mean(
                (denoised[outside] - clean[outside]) ** 2)))
    return result


def adaptive_summary(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    output = []
    if frame.empty:
        return pd.DataFrame()
    for model, group in frame.groupby("model", sort=True):
        retained = group[group["decision"] != "discard"].copy()
        selected = np.where(retained["decision"].to_numpy() == "pass",
                            retained["rmse_noisy"], retained["rmse_denoised"])
        retained["rmse_adaptive"] = selected
        selected_rpeak = np.where(retained["decision"].to_numpy() == "pass",
                                  retained["rpeak_f1_noisy"], retained["rpeak_f1_denoised"])
        retained["rpeak_f1_adaptive"] = selected_rpeak
        patient_macro = retained.groupby("patient_id").agg(
            rmse_adaptive=("rmse_adaptive", "mean"),
            rmse_noisy=("rmse_noisy", "mean"),
            rmse_denoised=("rmse_denoised", "mean"))
        row = {
            "model": model,
            "n_total": len(group), "n_retained": len(retained),
            "coverage": len(retained) / len(group),
            "n_pass": int((group["decision"] == "pass").sum()),
            "n_denoise": int((group["decision"] == "denoise").sum()),
            "n_discard": int((group["decision"] == "discard").sum()),
            "pass_rate": float((group["decision"] == "pass").mean()),
            "denoise_rate": float((group["decision"] == "denoise").mean()),
            "discard_rate": float((group["decision"] == "discard").mean()),
            "rmse_noisy_all": group["rmse_noisy"].mean(),
            "rmse_denoised_all": group["rmse_denoised"].mean(),
            "rmse_adaptive_retained": retained["rmse_adaptive"].mean(),
            "rmse_noisy_retained": retained["rmse_noisy"].mean(),
            "rmse_denoised_retained": retained["rmse_denoised"].mean(),
            "rmse_reduction_vs_noisy": retained["rmse_noisy"].mean() - retained["rmse_adaptive"].mean(),
            "rpeak_f1_adaptive_retained": retained["rpeak_f1_adaptive"].mean(),
            "rpeak_f1_noisy_retained": retained["rpeak_f1_noisy"].mean(),
            "rpeak_f1_denoised_retained": retained["rpeak_f1_denoised"].mean(),
            "n_patients_total": group["patient_id"].nunique(),
            "n_patients_retained": retained["patient_id"].nunique(),
            "patient_macro_rmse_adaptive": patient_macro["rmse_adaptive"].mean(),
            "patient_macro_rmse_noisy": patient_macro["rmse_noisy"].mean(),
            "patient_macro_rmse_denoised": patient_macro["rmse_denoised"].mean(),
        }
        output.append(row)
    return pd.DataFrame(output)


def paired_patient_bootstrap(rows: list[dict], reps: int = 1000,
                             seed: int = 0) -> pd.DataFrame:
    if reps <= 0:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    output = []
    for model, group in frame.groupby("model", sort=True):
        group = group[group["decision"] != "discard"].copy()
        if group.empty:
            continue
        group["selected"] = np.where(group["decision"].to_numpy() == "pass",
                                     group["rmse_noisy"], group["rmse_denoised"])
        patient_ids = np.array(sorted(group["patient_id"].unique()))
        per_patient = {patient: part[["selected", "rmse_noisy"]].mean().to_numpy()
                       for patient, part in group.groupby("patient_id")}
        differences = []
        for _ in range(reps):
            sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
            values = np.stack([per_patient[patient] for patient in sampled])
            differences.append(float(np.mean(values[:, 0] - values[:, 1])))
        output.append({
            "model": model, "reps": reps, "seed": seed,
            "n_patients": len(patient_ids),
            "delta_rmse_adaptive_minus_noisy": float(np.mean(differences)),
            "ci95_low": float(np.percentile(differences, 2.5)),
            "ci95_high": float(np.percentile(differences, 97.5)),
            "probability_delta_lt_0": float(np.mean(np.asarray(differences) < 0)),
        })
    return pd.DataFrame(output)


def quality_confusion(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    output = []
    if frame.empty:
        return pd.DataFrame()
    for model, group in frame.groupby("model", sort=True):
        valid = group.dropna(subset=["quality_true", "quality_pred"])
        if valid.empty:
            continue
        counts = valid.groupby(["quality_true", "quality_pred"]).size()
        for true in range(3):
            for pred in range(3):
                output.append({
                    "model": model, "quality_true": QUALITY_NAMES[true],
                    "quality_pred": QUALITY_NAMES[pred],
                    "n": int(counts.get((true, pred), 0)),
                })
    return pd.DataFrame(output)


def mask_by_noise(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty or "mask_f1" not in frame:
        return pd.DataFrame()
    frame = frame.dropna(subset=["mask_f1"])
    if frame.empty:
        return pd.DataFrame()
    return (frame.groupby(["model", "noise_type", "snr_target_db", "mask_target"])
            .agg(mask_point_f1=("mask_f1", "mean"),
                 mask_event_f1=("event_f1", "mean"),
                 combined_mask_f1=("combined_mask_f1", "mean"),
                 n=("mask_f1", "size")).reset_index()
            .sort_values(["model", "noise_type", "snr_target_db"]))
