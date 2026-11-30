"""Expand the base dataset into four contamination views (0/5/7/10 dB)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_dataset import load_noise_library # noqa: E402
from src.data.noise_mixer_v2 import NoiseMixerV2 # noqa: E402
from src.utils.seed import fix_seed # noqa: E402

SNR_SCHEDULE = (0.0, 5.0, 7.0, 10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/processed/run_seed0")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--noise-config", default="configs/v2/noise.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None,
                        help="take only the first N raw samples per split; test copies the matching subset only")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def local_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_seed(seed: int, sample_id: str, view: int) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_id}:{view}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31)


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not path.is_dir():
        raise FileExistsError(f"output path is occupied by a regular file: {path}")
    if path.is_dir() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty: {path}; pass --overwrite only after confirming")
        shutil.rmtree(path)
    for name in ("clean", "noisy", "masks", "masks_local"):
        (path / name).mkdir(parents=True, exist_ok=True)


def copy_test(source: Path, output: Path, rows: pd.DataFrame,
              noise_library: dict, legacy_noise_cfg: dict,
              source_seed: int) -> tuple[list[dict], list[dict]]:
    copied, checks = [], []
    for row in rows.itertuples(index=False):
        record = row._asdict()
        sid = str(row.sample_id)
        for kind in ("clean", "noisy"):
            src = source / kind / f"{sid}.npy"
            dst = output / kind / f"{sid}.npy"
            shutil.copyfile(src, dst)
            if sha256(src) != sha256(dst):
                raise AssertionError(f"test {kind}/{sid} hash mismatch after copy")
            checks.append({"sample_id": sid, "kind": kind, "sha256": sha256(dst)})
        src_mask = local_path(row.artifact_mask_path)
        dst_mask = output / "masks" / f"{sid}.npy"
        shutil.copyfile(src_mask, dst_mask)
        if sha256(src_mask) != sha256(dst_mask):
            raise AssertionError(f"test mask/{sid} hash mismatch after copy")
        record["artifact_mask_path"] = str(dst_mask)
        checks.append({"sample_id": sid, "kind": "artifact_mask", "sha256": sha256(dst_mask)})

        try:
            manifest_index = int(sid.rsplit("-", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"cannot recover the legacy manifest index from sample_id: {sid}") from exc
        clean = np.load(source / "clean" / f"{sid}.npy").astype(np.float32)
        original_noisy = np.load(source / "noisy" / f"{sid}.npy").astype(np.float32)
        local_path_value = output / "masks_local" / f"{sid}.npy"
        replay_mask = output / "masks" / f"{sid}.replay.npy"
        mixer = NoiseMixerV2(noise_library, legacy_noise_cfg,
                             seed=source_seed * 100000 + manifest_index)
        replay_noisy, replay_meta = mixer.mix(
            clean,
            meta_kwargs={
                "sample_id": sid, "patient_id": str(row.patient_id),
                "record": str(row.record), "lead": str(row.lead), "split": "test",
                "mask_path": str(replay_mask), "local_mask_path": str(local_path_value),
            }, snr_in_db=float(row.snr_target_db), is_test=True)
        try:
            if not np.array_equal(replay_noisy, original_noisy):
                difference = float(np.max(np.abs(replay_noisy - original_noisy)))
                raise AssertionError(f"test {sid} label replay waveform mismatch, max_diff={difference}")
            if not np.array_equal(np.load(replay_mask), np.load(dst_mask)):
                raise AssertionError(f"test {sid} label replay combined mask mismatch")
        finally:
            replay_mask.unlink(missing_ok=True)
        record.update({
            "source_sample_id": sid, "view_index": -1,
            "base_snr_target_db": float(row.snr_target_db),
            "local_artifact_mask_path": str(local_path_value),
            "global_artifact_labels": replay_meta.global_artifact_labels,
        })
        copied.append(record)
        checks.append({"sample_id": sid, "kind": "local_artifact_mask",
                       "sha256": sha256(local_path_value), "legacy_replay_verified": True})
    return copied, checks


def main() -> None:
    os.chdir(ROOT)
    args = parse_args()
    if args.views != 4:
        raise ValueError("the V2 protocol fixes four views per sample to cover 0/5/7/10 dB")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    source = local_path(args.source_dir)
    output = local_path(args.out_dir or f"data/processed/run_v2_seed{args.seed}")
    if source.resolve() == output.resolve():
        raise ValueError("the output directory must not overwrite the source data")
    prepare_output(output, args.overwrite)
    fix_seed(args.seed)

    source_meta = pd.read_csv(source / "metadata.csv")
    source_protocol_path = source / "dataset_protocol.json"
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    if source_protocol.get("protocol_version") != 2:
        raise ValueError("V2 accepts only validated source data at protocol_version=2")
    with open(args.noise_config, encoding="utf-8") as handle:
        noise_cfg = yaml.safe_load(handle)
    noise_dir = local_path(source_protocol["data_config"]["noise"]["library_dir"])
    libraries = {split: load_noise_library(noise_dir, split) for split in ("train", "val", "test")}
    records: list[dict] = []
    for split in ("train", "val"):
        original = source_meta[source_meta["split"] == split]
        if args.limit is not None:
            original = original.iloc[:args.limit]
        for row in original.itertuples(index=False):
            source_id = str(row.sample_id)
            clean = np.load(source / "clean" / f"{source_id}.npy").astype(np.float32)
            if clean.shape != (3600,) or not np.isfinite(clean).all():
                raise ValueError(f"unexpected source clean signal: {source_id}")
            for view, target_snr in enumerate(SNR_SCHEDULE):
                sid = f"{source_id}_v{view}"
                mixer = NoiseMixerV2(libraries[split], noise_cfg,
                                     seed=stable_seed(args.seed, source_id, view))
                noisy, meta = mixer.mix(
                    clean,
                    meta_kwargs={
                        "sample_id": sid, "source_sample_id": source_id,
                        "view_index": view, "patient_id": str(row.patient_id),
                        "record": str(row.record), "lead": str(row.lead), "split": split,
                        "client_id": str(getattr(row, "client_id", "C0")),
                        "mask_path": str(output / "masks" / f"{sid}.npy"),
                        "local_mask_path": str(output / "masks_local" / f"{sid}.npy"),
                    }, base_snr_target_db=target_snr, is_test=False)
                np.save(output / "clean" / f"{sid}.npy", clean)
                np.save(output / "noisy" / f"{sid}.npy", noisy.astype(np.float32))
                records.append(meta.__dict__)
        print(f"{split}: {len(original)} raw samples -> {len(original) * 4} views", flush=True)

    test_rows = source_meta[source_meta["split"] == "test"]
    if args.limit is not None:
        test_rows = test_rows.iloc[:args.limit]
    test_records, test_checks = copy_test(
        source, output, test_rows, libraries["test"],
        source_protocol["noise_config"], int(source_protocol["seed"]))
    records.extend(test_records)
    metadata = pd.DataFrame(records)
    for column in ("artifact_mask_path", "local_artifact_mask_path"):
        def portable_path(value: object) -> str:
            path = Path(str(value))
            try:
                return str(path.relative_to(ROOT))
            except ValueError:
                return str(path)
        metadata[column] = metadata[column].map(portable_path)
    records = metadata.to_dict(orient="records")
    metadata.to_csv(output / "metadata.csv", index=False)
    with open(output / "metadata.jsonl", "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not metadata["sample_id"].is_unique:
        raise AssertionError("V2 sample_id is not unique")
    patient_splits = metadata.groupby("patient_id")["split"].nunique()
    if int((patient_splits > 1).sum()):
        raise AssertionError("the multi-view build produced patients shared across splits")
    for split in ("train", "val"):
        group = metadata[metadata["split"] == split]
        counts = group.groupby("source_sample_id")["view_index"].agg(list)
        if not counts.map(lambda values: sorted(values) == [0, 1, 2, 3]).all():
            raise AssertionError(f"{split} has incomplete four-view samples")
        if not np.allclose(group["base_snr_target_db"],
                           group["view_index"].map(dict(enumerate(SNR_SCHEDULE)))):
            raise AssertionError(f"{split} has an inconsistent SNR view schedule")

    protocol = {
        "protocol_version": 3,
        "seed": args.seed,
        "source_dir": str(source),
        "source_metadata_sha256": sha256(source / "metadata.csv"),
        "source_protocol_sha256": sha256(source_protocol_path),
        "source_protocol_version": source_protocol["protocol_version"],
        "source_sha256": {
            path: sha256(ROOT / path) for path in
            ("src/data/noise_mixer.py", "src/data/noise_mixer_v2.py",
             "scripts/build_v2_dataset.py")
        },
        "noise_config": noise_cfg,
        "n_views": 4,
        "snr_schedule_db": list(SNR_SCHEDULE),
        "n_samples": len(metadata),
        "n_failures": 0,
        "split_counts": {str(key): int(value) for key, value in
                         metadata.groupby("split").size().items()},
        "test_policy": "test waveforms and combined masks copied byte-for-byte; local/global labels accepted only after deterministic legacy replay matches both exactly",
        "test_files": test_checks,
        "mask_semantics": "artifact_mask=combined legacy; local_artifact_mask=MA/EM and local augment events only",
        "path_semantics": "mask paths are relative to project root when output is inside the project; portable across machines",
        "global_artifacts": ["BW", "powerline"],
        "quality_semantics": "synthetic proxy labels; BUT QDB human labels require separate calibration",
    }
    (output / "dataset_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V2 data completed: {len(metadata)} entries, split={protocol['split_counts']} -> {output}")
    print("per-file SHA256 checks passed for test; patients shared across splits = 0")


if __name__ == "__main__":
    main()
