"""Compute fixed train-split normalization statistics for the deployable variant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pipeline import bandpass, resample_to # noqa: E402
from src.data.splits import load_manifest # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", default=None,
                    help="split manifest; defaults to split.manifest_path in configs/data.yaml")
    ap.add_argument("--leads", nargs="+", default=["II"])
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training records (smoke test)")
    ap.add_argument("--out", default="configs/fixed_train_stats.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    manifest_path = Path(args.manifest or cfg["split"]["manifest_path"])
    manifest = load_manifest(manifest_path)
    raw_dir = Path(cfg["raw_dir"])
    rec500 = raw_dir / "records500"
    if not rec500.exists():
        raise FileNotFoundError(f"not found: {rec500}; download PTB-XL and run build_records_index.py first")

    import wfdb
    hea_index = {p.stem: p for p in rec500.rglob("*_hr.hea")}
    fs = cfg["sampling"]["target_fs"]
    bp = cfg["preprocess"]["bandpass"]
    order = cfg["preprocess"].get("bandpass_order", 2)

    train = [s for s in manifest["samples"]
             if s["split"] == "train" and s["lead"] in args.leads]
    if args.limit:
        train = train[: args.limit]
    print(f"training records: {len(train)} entries (leads={args.leads})")

    chunks, failures = [], 0
    for i, s in enumerate(train):
        hea = hea_index.get(s["record"])
        if hea is None:
            failures += 1
            continue
        try:
            rec = wfdb.rdrecord(str(hea.with_suffix("")), channel_names=[s["lead"]])
            x = rec.p_signal[:, 0]
        except Exception as e:
            print(f"[warning] reading {s['record']}/{s['lead']} failed: {e}")
            failures += 1
            continue
        x = resample_to(x, int(rec.fs), fs)
        x = bandpass(x, fs, *bp, order=order)
        chunks.append(x.astype(np.float64))
        if (i + 1) % 1000 == 0:
            print(f" read {i + 1}/{len(train)}", flush=True)

    if not chunks:
        raise RuntimeError("no usable training record")
    pooled = np.concatenate(chunks)
    del chunks
    med = float(np.median(pooled))
    mad = float(np.median(np.abs(pooled - med)))
    print(f"pooled n={len(pooled):,} median={med:.6f} MAD={mad:.6f}")

    stats = {
        "median": med,
        "mad": max(mad, 1e-8),
        "n_samples": int(len(pooled)),
        "n_records": len(train) - failures,
        "n_failures": failures,
        "leads": args.leads,
        "bandpass": bp,
        "fs": fs,
        "source": "PTB-XL train split only (val/test excluded)",
        "manifest": str(manifest_path),
        "note": "median/MAD computed after resampling and bandpass, before scaling",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
