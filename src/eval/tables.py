from __future__ import annotations

import numpy as np
import pandas as pd

SNR_BINS = (0, 5, 7, 10)
NOISE_COMBOS = ("MA", "EM", "BW", "BW,MA", "BW,EM", "MA,EM", "BW,MA,EM")
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def snr_bin(snr: float) -> int | None:
    if not np.isfinite(snr):
        return None
    d = [abs(snr - b) for b in SNR_BINS]
    i = int(np.argmin(d))
    return SNR_BINS[i] if d[i] <= 2.5 else None



def table_a(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["rmse"])
    if df.empty:
        return pd.DataFrame()
    if "snr_target_db" not in df:
        df["snr_target_db"] = df["snr_in_db"]
    if "snr_actual_db" not in df:
        df["snr_actual_db"] = np.nan
    df["snr_bin"] = df["snr_target_db"].map(snr_bin)
    df = df.dropna(subset=["snr_bin"])
    df["snr_bin"] = df["snr_bin"].astype(int)
    out = (df.groupby(["model", "noise_type", "snr_bin"])
             .agg(rmse=("rmse", "mean"), snr_imp=("snr_imp", "mean"),
                  prd=("prd", "mean"), snr_actual_db_mean=("snr_actual_db", "mean"),
                  n=("rmse", "size"))
             .reset_index())
    order = {c: i for i, c in enumerate(NOISE_COMBOS)}
    out["_o"] = out["noise_type"].map(lambda s: order.get(s, 99))
    out = out.sort_values(["model", "_o", "snr_bin"]).drop(columns="_o")
    return out



def table_b(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    groups = df["superclass"].astype(str)
    df = df[df["superclass"].isin(SUPERCLASSES) | groups.str.startswith("EXTERNAL_")]
    if df.empty:
        return pd.DataFrame()
    out = (df.groupby(["model", "superclass"])
             .agg(slope_err=("slope_err", "mean"),
                  deriv_corr=("deriv_corr", "mean"),
                  stft_dist=("stft_dist", "mean"),
                  rpeak_time_err_ms=("rpeak_time_err_ms", "mean"),
                  n=("superclass", "size"),
                  rpeak_n=("rpeak_time_err_ms", "count"))
             .reset_index())
    order = {c: i for i, c in enumerate(SUPERCLASSES)}
    out["_o"] = out["superclass"].map(order)
    out = out.sort_values(["model", "_o"]).drop(columns="_o")
    return out



def table_c(rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(), {}
    summaries, scalars = [], {}
    for model, g in df.groupby("model"):
        n = len(g)
        row = {"model": model,
               "mask_point_f1": g["mask_f1"].mean(),
               "mask_point_p": g["mask_p"].mean(),
               "mask_point_r": g["mask_r"].mean(),
               "mask_event_f1": g["event_f1"].mean(),
               "n": n}
        if "quality_true" in g and g["quality_true"].notna().any():
            from src.eval.metrics import (multiclass_macro_f1, multilabel_auroc,
                                          expected_calibration_error)
            qt = np.stack(g["quality_true"].to_numpy()).astype(int)
            qp = np.stack(g["quality_pred"].to_numpy()).astype(int)
            oh = np.zeros((len(qt), 3))
            oh[np.arange(len(qt)), qp] = 1
            row["quality_macro_f1"] = multiclass_macro_f1(oh, qt)
            qprob = np.stack(g["quality_prob"].to_numpy())
            conf = qprob.max(axis=1)
            hit = (qp == qt)
            row["quality_ece"] = expected_calibration_error(conf, hit)
            if "noise_type_prob" in g and g["noise_type_prob"].notna().any():
                ntp = np.stack(g["noise_type_prob"].to_numpy())
                ntt = np.stack(g["noise_type_true"].to_numpy())
                auc = multilabel_auroc(ntp, ntt)
                row["ntype_auroc_macro"] = auc.get("macro", np.nan)
                for k, name in enumerate(("MA", "EM", "BW")):
                    row[f"ntype_auroc_{name}"] = auc.get(k, np.nan)
        if "global_artifact_true" in g and g["global_artifact_true"].notna().any():
            valid = g[g["global_artifact_true"].notna() &
                      g["global_artifact_prob"].notna()]
            if not valid.empty:
                global_prob = np.stack(valid["global_artifact_prob"].to_numpy())
                global_true = np.stack(valid["global_artifact_true"].to_numpy()).astype(int)
                if global_prob.ndim == 2 and global_prob.shape == global_true.shape and \
                   global_prob.shape[1] == 2:
                    global_pred = global_prob > 0.5
                    auc = multilabel_auroc(global_prob, global_true)
                    scores = []
                    for k, name in enumerate(("BW", "powerline")):
                        actual = global_true[:, k].astype(bool)
                        estimated = global_pred[:, k]
                        tp = int((actual & estimated).sum())
                        fp = int((~actual & estimated).sum())
                        fn = int((actual & ~estimated).sum())
                        score = 2 * tp / max(2 * tp + fp + fn, 1)
                        scores.append(score)
                        row[f"global_artifact_f1_{name}"] = score
                        row[f"global_artifact_auroc_{name}"] = auc.get(k, np.nan)
                    row["global_artifact_f1_macro"] = float(np.mean(scores))
                    row["global_artifact_auroc_macro"] = auc.get("macro", np.nan)
        summaries.append(row)
        scalars[model] = row
    return pd.DataFrame(summaries), scalars



def table_d(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["decision"])
    if df.empty:
        return pd.DataFrame()
    out = (df.groupby(["model", "decision"])
             .agg(rpeak_f1=("rpeak_f1", "mean"),
                  rr_err_ms=("rr_err_s", lambda s: 1000 * s.mean()),
                  sdnn_diff=("hrv_sdnn_diff", "mean"),
                  rmssd_diff=("hrv_rmssd_diff", "mean"),
                  lf_hf_diff=("hrv_lf_hf_diff", "mean"),
                  n=("decision", "size"),
                  rpeak_n=("rpeak_f1", "count"),
                  rr_n=("rr_err_s", "count"),
                  sdnn_n=("hrv_sdnn_diff", "count"),
                  rmssd_n=("hrv_rmssd_diff", "count"),
                  lf_hf_n=("hrv_lf_hf_diff", "count"))
             .reset_index())
    order = {"all_noisy": 0, "all_denoised": 1, "pass": 2, "denoise": 3, "discard": 4}
    out["_o"] = out["decision"].map(order)
    return out.sort_values(["model", "_o"]).drop(columns="_o")



def table_e(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df["degradation"] = df["rmse_stress"] / df["rmse_base"].clip(lower=1e-12)
    out = (df.groupby(["model", "stressor"])
             .agg(rmse_stress=("rmse_stress", "mean"),
                  rmse_base=("rmse_base", "mean"),
                  degradation=("degradation", "mean"),
                  n=("stressor", "size"))
             .reset_index()
             .sort_values(["model", "degradation"], ascending=[True, False]))
    return out



def table_f(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)



def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no data_"
    try:
        return df.to_markdown(index=False, floatfmt=".4f", tablefmt="github")
    except ImportError:
        return "```\n" + df.to_csv(index=False) + "```"
