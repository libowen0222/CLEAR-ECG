"""Acceptance checks for the four-view V2 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="data/processed/run_v2_seed0")
    parser.add_argument("--noise-config", default="configs/v2/noise.yaml",
                        help="the no-augmentation ablation passes its own config; the default V2 behaviour is unchanged")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--skip-file-checks", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    run_dir = Path(args.run_dir)
    source = ROOT / "data/processed/run_seed0"
    meta = pd.read_csv(run_dir / "metadata.csv")
    protocol = json.loads((run_dir / "dataset_protocol.json").read_text(encoding="utf-8"))
    require(protocol.get("protocol_version") == 3, "is not V2 protocol_version=3")
    require(protocol.get("seed") == 0 and protocol.get("n_views") == 4,
            "V2 seed or view count mismatch")
    require(protocol.get("n_samples") == len(meta) and protocol.get("n_failures") == 0,
            "V2 build count mismatch")
    require(meta["sample_id"].is_unique, "V2 sample_id is not unique")
    expected = {"train": 60636, "val": 13296, "test": 3316}
    counts = meta.groupby("split").size().to_dict()
    if not args.allow_partial:
        require(counts == expected, f"V2 split counts mismatch: {counts}")
    require(meta.groupby("patient_id")["split"].nunique().max() == 1,
            "V2 contains patients shared across splits")
    require(protocol.get("noise_config") == yaml.safe_load(
        (ROOT / args.noise_config).read_text(encoding="utf-8")),
        f"V2 noise config on disk differs from the given YAML: {args.noise_config}")
    for path, expected_hash in protocol["source_sha256"].items():
        require(sha256(ROOT / path) == expected_hash,
                f"V2 data does not match the current build source: {path}")
    for split in ("train", "val"):
        part = meta[meta["split"] == split]
        views = part.groupby("source_sample_id")["view_index"].agg(list)
        require(views.map(lambda values: sorted(values) == [0, 1, 2, 3]).all(),
                f"{split} has incomplete four-view samples")
        require(np.allclose(part["base_snr_target_db"],
                            part["view_index"].map({0: 0, 1: 5, 2: 7, 3: 10})),
                f"{split} has an unexpected SNR view schedule")

    required = {"local_artifact_mask_path", "global_artifact_labels",
                "artifact_mask_path", "source_sample_id"}
    require(required <= set(meta.columns), "V2 metadata lacks local or global fields")
    replay = [entry for entry in protocol["test_files"]
              if entry["kind"] == "local_artifact_mask"]
    require(len(replay) == counts.get("test") and
            all(entry.get("legacy_replay_verified") for entry in replay),
            "test local labels were not replayed for legacy-protocol consistency")
    for entry in protocol["test_files"]:
        sid, kind = entry["sample_id"], entry["kind"]
        directory = {"clean": "clean", "noisy": "noisy", "artifact_mask": "masks",
                     "local_artifact_mask": "masks_local"}[kind]
        path = run_dir / directory / f"{sid}.npy"
        require(path.is_file() and sha256(path) == entry["sha256"],
                f"test file hash mismatch: {path}")
        if kind != "local_artifact_mask":
            np.testing.assert_array_equal(np.load(path), np.load(source / directory / f"{sid}.npy"))

    if not args.skip_file_checks:
        for split in ("train", "val", "test"):
            part = meta[meta["split"] == split]
            for row in part.itertuples(index=False):
                clean = np.load(run_dir / "clean" / f"{row.sample_id}.npy")
                noisy = np.load(run_dir / "noisy" / f"{row.sample_id}.npy")
                combined = np.load(row.artifact_mask_path)
                local = np.load(row.local_artifact_mask_path)
                require(clean.shape == noisy.shape == combined.shape == local.shape == (3600,),
                        f"V2 waveform or mask length mismatch: {row.sample_id}")
                require(np.isfinite(clean).all() and np.isfinite(noisy).all(),
                        f"V2 waveform contains NaN/Inf: {row.sample_id}")
                require(np.all(combined >= local), f"local mask exceeds the combined mask: {row.sample_id}")
                labels = set() if pd.isna(row.global_artifact_labels) else \
                    set(str(row.global_artifact_labels).split(","))
                require(labels <= {"BW", "powerline"}, f"unknown global label: {row.sample_id}")
                if labels:
                    require(combined.all(), f"global artifact lacks a full-length combined mask: {row.sample_id}")
    print(f"V2 data accepted: {len(meta)} entries, split={counts}; test waveforms identical, zero patient leakage")


if __name__ == "__main__":
    main()
