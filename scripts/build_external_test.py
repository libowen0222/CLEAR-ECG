"""Build the frozen external test sets (QTDB, MITDB, ECG-ID)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_dataset import load_noise_library # noqa: E402
from src.data.noise_mixer_v2 import NoiseMixerV2 # noqa: E402
from src.data.pipeline import ( # noqa: E402
    bandpass,
    flag_artifacts,
    minmax_scale,
    resample_to,
    robust_scale,
)

DATASETS = ("qtdb", "mitdb", "ecgiddb")
RAW_DIR_NAMES = {
    "qtdb": "qt-database-1.0.0",
    "mitdb": "mit-bih-arrhythmia-database-1.0.0",
    "ecgiddb": "ecg-id-database-1.0.0",
}
SNR_SCHEDULE = (0.0, 5.0, 7.0, 10.0)
COMBINATIONS = (
    ("MA",), ("EM",), ("BW",), ("BW", "MA"),
    ("BW", "EM"), ("MA", "EM"), ("BW", "MA", "EM"),
)
LONG_WINDOW_FRACTIONS = (0.25, 0.5, 0.75)
EXTERNAL_SEED = 20261125


@dataclass(frozen=True)
class RecordSpec:
    dataset: str
    record: str
    patient_id: str
    path: str
    source_path: str
    source_record: str
    lead: str
    fs: int
    sig_len: int
    reference_type: str


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=str(ROOT.parent),
                    help="common parent directory of the three extracted PhysioNet datasets")
    ap.add_argument("--out-root", default="data/processed/external")
    ap.add_argument("--data-config", default="configs/data.yaml")
    ap.add_argument("--noise-config", default="configs/noise.yaml")
    ap.add_argument("--seed", type=int, default=EXTERNAL_SEED,
                    help="fixed seed for the external test sets; independent of training seeds")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--limit-records", type=int, default=None,
                    help="use at most N records per database; intended for smoke tests")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def local_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(seed: int, clean_id: str, view: int) -> int:
    digest = hashlib.sha256(f"{seed}:{clean_id}:{view}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2 ** 31)


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value)


def combo_for(clean_index: int, view: int) -> tuple[str, ...]:
    if not 0 <= view < len(SNR_SCHEDULE):
        raise ValueError(f"invalid view: {view}")
    return COMBINATIONS[(clean_index * len(SNR_SCHEDULE) + view) % len(COMBINATIONS)]


def qt_source_record(comments: list[str], fallback: str) -> str:
    match = re.search(r"from record\s+([^\s,]+)", "\n".join(comments), flags=re.I)
    return match.group(1) if match else fallback


def choose_lead(dataset: str, sig_names: list[str]) -> tuple[str, str]:
    if not sig_names:
        raise ValueError("record has no signal channel")
    if dataset == "ecgiddb":
        filtered = [name for name in sig_names if "filtered" in name.casefold()]
        if len(filtered) != 1:
            raise ValueError(f"ECG-ID should expose exactly one filtered channel, found {sig_names}")
        return filtered[0], "official_filtered_proxy_clean"
    if dataset == "qtdb":
        lead = next((name for name in sig_names if name.casefold() == "ecg1"), sig_names[0])
        return lead, "selected_raw_reference"
    by_casefold = {name.casefold(): name for name in sig_names}
    lead = next((by_casefold[name] for name in ("ii", "mlii") if name in by_casefold),
                sig_names[0])
    return lead, "raw_reference"


def discover_records(dataset: str, raw_root: Path) -> tuple[list[RecordSpec], list[dict]]:
    import wfdb

    raw_dir = raw_root / RAW_DIR_NAMES[dataset]
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"missing raw-data directory: {raw_dir}")

    if dataset == "mitdb":
        headers = sorted(path for path in raw_dir.glob("*.hea") if path.stem.isdigit())
        if len(headers) != 48:
            raise ValueError(f"MIT-BIH should contain 48 primary records, found {len(headers)}")
    elif dataset == "qtdb":
        records_file = raw_dir / "RECORDS"
        if not records_file.is_file():
            raise FileNotFoundError(f"missing {records_file}")
        names = [line.strip() for line in records_file.read_text().splitlines() if line.strip()]
        headers = [raw_dir / f"{name}.hea" for name in names]
        if len(headers) != 105 or any(not path.is_file() for path in headers):
            raise ValueError("QTDB RECORDS should list 105 entries with headers present")
    else:
        headers = sorted(raw_dir.glob("Person_*/*.hea"))
        if len(headers) != 310:
            raise ValueError(f"ECG-ID should contain 310 records, found {len(headers)}")

    mitdb_ids = {path.stem for path in
                 (raw_root / RAW_DIR_NAMES["mitdb"]).glob("*.hea") if path.stem.isdigit()}
    specs: list[RecordSpec] = []
    exclusions: list[dict] = []
    for header_path in headers:
        record_path = header_path.with_suffix("")
        header = wfdb.rdheader(str(record_path))
        if dataset == "qtdb":
            record = header_path.stem
            source_record = qt_source_record(list(header.comments or []), record)
            if source_record in mitdb_ids:
                exclusions.append({"dataset": dataset, "record": record,
                                   "source_record": source_record,
                                   "reason": "duplicate_of_mitdb_main_record"})
                continue
            patient_id = f"QTDB_RECORD_{record}"
        elif dataset == "mitdb":
            record = header_path.stem
            source_record = record
            patient_id = "MITDB_SUBJECT_201_202" if record in {"201", "202"} else f"MITDB_{record}"
        else:
            person = header_path.parent.name
            record = f"{person}_{header_path.stem}"
            source_record = record
            patient_id = f"ECGID_{person}"
        lead, reference_type = choose_lead(dataset, list(header.sig_name))
        specs.append(RecordSpec(
            dataset=dataset, record=record, patient_id=patient_id,
            path=str(record_path), source_path=str(record_path.relative_to(raw_root)),
            source_record=source_record, lead=lead, fs=int(header.fs),
            sig_len=int(header.sig_len), reference_type=reference_type,
        ))
    return specs, exclusions


def window_starts(sig_len: int, fs: int, window_s: float, long_record: bool) -> list[int]:
    window = int(round(window_s * fs))
    if sig_len < window:
        return []
    fractions = LONG_WINDOW_FRACTIONS if long_record else (0.5,)
    starts = []
    for fraction in fractions:
        center = int(round(sig_len * fraction))
        start = min(max(center - window // 2, 0), sig_len - window)
        if start not in starts:
            starts.append(start)
    return starts


def preprocess_window(spec: RecordSpec, start: int, data_cfg: dict,
                      window_s: float = 10.0, pad_s: float = 5.0) -> tuple[np.ndarray, dict]:
    import wfdb

    source_window = int(round(window_s * spec.fs))
    target_fs = int(data_cfg["sampling"]["target_fs"])
    target_length = int(round(window_s * target_fs))
    pad = int(round(pad_s * spec.fs))
    read_start = max(0, start - pad)
    read_end = min(spec.sig_len, start + source_window + pad)
    segment = wfdb.rdrecord(spec.path, sampfrom=read_start, sampto=read_end,
                            channel_names=[spec.lead])
    values = np.asarray(segment.p_signal[:, 0], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("raw window contains NaN/inf; no silent interpolation is applied")
    resampled = resample_to(values, int(segment.fs), target_fs)
    prep = data_cfg["preprocess"]
    filtered = bandpass(resampled, target_fs, *prep["bandpass"],
                        order=prep.get("bandpass_order", 2))
    center = int(round((start - read_start) * target_fs / spec.fs))
    core = filtered[center:center + target_length]
    if len(core) != target_length:
        raise ValueError(f"preprocessed window length {len(core)} != {target_length}")
    if prep.get("scaling", "robust") == "robust":
        clean, scale_stats = robust_scale(core, **prep.get("robust", {}))
    else:
        clean, scale_stats = minmax_scale(core)
    if not np.isfinite(clean).all() or float(np.std(clean)) < 1e-8:
        raise ValueError("the normalized signal is invalid or nearly flat")
    flags = flag_artifacts(clean, target_fs, prep)
    details = {
        "source_start_sample": start,
        "source_end_sample_exclusive": start + source_window,
        "window_start_s": start / spec.fs,
        "window_end_s": (start + source_window) / spec.fs,
        "scale_stats": scale_stats,
        "flag_saturated": bool(flags.saturated),
        "flag_flatline": bool(flags.flatline),
        "flag_dropout": bool(flags.dropout),
    }
    return np.asarray(clean, dtype=np.float32), details


def portable_path(value: object) -> str:
    path = Path(str(value))
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not path.is_dir():
        raise FileExistsError(f"output path is occupied by a regular file: {path}")
    if path.is_dir() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty: {path}; pass --overwrite only after confirming")
        shutil.rmtree(path)
    for name in ("clean", "noisy", "masks", "masks_local"):
        (path / name).mkdir(parents=True, exist_ok=True)


def validate_metadata(metadata: pd.DataFrame) -> None:
    if metadata.empty or not metadata["sample_id"].is_unique:
        raise AssertionError("external metadata is empty or sample_id is not unique")
    if set(metadata["split"]) != {"test"}:
        raise AssertionError("external data can only be labelled as test")
    if set(metadata["noise_type"]) != {",".join(combo) for combo in COMBINATIONS}:
        raise AssertionError("external data does not cover all seven base noise combinations")
    counts = metadata.groupby(["noise_type", "snr_target_db"]).size()
    expected = {(",".join(combo), snr) for combo in COMBINATIONS for snr in SNR_SCHEDULE}
    if set(counts.index) != expected or int(counts.min()) <= 0:
        raise AssertionError("not all 28 noise-combination-by-SNR cells are covered")
    if not np.isfinite(metadata["snr_actual_db"].to_numpy(dtype=float)).all():
        raise AssertionError("non-finite measured SNR")


def build_one(dataset: str, args: argparse.Namespace, raw_root: Path,
              data_cfg: dict, noise_cfg: dict) -> dict:
    out_dir = local_path(args.out_root) / dataset
    prepare_output(out_dir, args.overwrite)
    specs, exclusions = discover_records(dataset, raw_root)
    if args.limit_records is not None:
        specs = specs[:args.limit_records]
    if not specs:
        raise RuntimeError(f"{dataset} no record can be built")
    noise_library = load_noise_library(ROOT / "data/noise", "test")
    if set(noise_library) != {"BW", "EM", "MA"}:
        raise ValueError(f"unexpected test noise-library types: {sorted(noise_library)}")

    rows: list[dict] = []
    clean_rows: list[dict] = []
    failures: list[dict] = []
    clean_index = 0
    for spec_index, spec in enumerate(specs):
        starts = window_starts(spec.sig_len, spec.fs, 10.0, dataset != "ecgiddb")
        if not starts:
            failures.append({"record": spec.record, "reason": "record_shorter_than_10s"})
            continue
        for window_index, start in enumerate(starts):
            clean_id = f"{dataset}_{safe_id(spec.record)}_w{window_index}"
            try:
                clean, details = preprocess_window(spec, start, data_cfg)
            except Exception as exc:
                failures.append({"record": spec.record, "window_index": window_index,
                                 "reason": f"{type(exc).__name__}: {exc}"})
                continue
            clean_rows.append({
                "clean_id": clean_id, "clean_index": clean_index,
                "source_dataset": dataset, "patient_id": spec.patient_id,
                "record": spec.record, "source_record": spec.source_record,
                "source_path": spec.source_path, "lead": spec.lead,
                "source_fs": spec.fs, "reference_type": spec.reference_type,
                **{key: value for key, value in details.items() if key != "scale_stats"},
                "scale_median": details["scale_stats"].get("median"),
                "scale_mad": details["scale_stats"].get("mad"),
                "scale_min": details["scale_stats"].get("min"),
                "scale_max": details["scale_stats"].get("max"),
            })
            for view, target_snr in enumerate(SNR_SCHEDULE):
                combo = combo_for(clean_index, view)
                sample_id = f"{clean_id}_v{view}"
                mask_path = out_dir / "masks" / f"{sample_id}.npy"
                local_path_value = out_dir / "masks_local" / f"{sample_id}.npy"
                view_cfg = copy.deepcopy(noise_cfg)
                view_cfg["combinations"] = [list(combo)]
                view_cfg["combo_probs"] = [1.0]
                mixer = NoiseMixerV2(noise_library, view_cfg,
                                     seed=stable_seed(args.seed, clean_id, view))
                noisy, meta = mixer.mix(
                    clean,
                    meta_kwargs={
                        "sample_id": sample_id, "source_sample_id": clean_id,
                        "view_index": view, "patient_id": spec.patient_id,
                        "record": spec.record, "lead": spec.lead, "split": "test",
                        "client_id": "EXTERNAL", "mask_path": str(mask_path),
                        "local_mask_path": str(local_path_value),
                    }, base_snr_target_db=target_snr, is_test=True)
                if clean.shape != (3600,) or noisy.shape != (3600,):
                    raise AssertionError(f"{sample_id} unexpected waveform length")
                np.save(out_dir / "clean" / f"{sample_id}.npy", clean)
                np.save(out_dir / "noisy" / f"{sample_id}.npy", noisy.astype(np.float32))
                row = meta.__dict__
                row.update({
                    "source_dataset": dataset, "source_record": spec.source_record,
                    "source_path": spec.source_path, "reference_type": spec.reference_type,
                    "window_index": window_index,
                    "window_start_s": details["window_start_s"],
                    "window_end_s": details["window_end_s"],
                })
                rows.append(row)
            clean_index += 1
        if (spec_index + 1) % 25 == 0 or spec_index + 1 == len(specs):
            print(f"[{dataset}] record {spec_index + 1}/{len(specs)}, "
                  f"generated {len(rows)} test views", flush=True)

    metadata = pd.DataFrame(rows)
    validate_metadata(metadata)
    for column in ("artifact_mask_path", "local_artifact_mask_path"):
        metadata[column] = metadata[column].map(portable_path)
    metadata.to_csv(out_dir / "metadata.csv", index=False)
    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as handle:
        for row in metadata.to_dict(orient="records"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    pd.DataFrame(clean_rows).to_csv(out_dir / "clean_windows.csv", index=False)
    (out_dir / "failures.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")

    noise_files = sorted((ROOT / "data/noise/test").glob("*.npy"))
    protocol = {
        "protocol_version": 1,
        "purpose": "external zero-fine-tuning test only; no training or checkpoint selection",
        "source_dataset": dataset,
        "source_directory": RAW_DIR_NAMES[dataset],
        "reference_semantics": {
            "qtdb": "selected raw ECG reference; not guaranteed noise-free ground truth",
            "mitdb": "raw ECG reference; not guaranteed noise-free ground truth",
            "ecgiddb": "official filtered channel used only as proxy clean; not absolute ground truth",
        }[dataset],
        "external_test_seed": args.seed,
        "target_fs": int(data_cfg["sampling"]["target_fs"]),
        "window_s": 10.0,
        "filter_guard_s": 5.0,
        "snr_schedule_db": list(SNR_SCHEDULE),
        "combination_schedule": "flat_view_index modulo 7; each consecutive 28 views cover all 7 combinations x 4 SNR levels",
        "noise_library_split": "test",
        "noise_library_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in noise_files},
        "data_config": data_cfg,
        "noise_config": noise_cfg,
        "source_sha256": {
            path: sha256(ROOT / path) for path in
            ("scripts/build_external_test.py", "src/data/pipeline.py",
             "src/data/noise_mixer.py", "src/data/noise_mixer_v2.py")
        },
        "n_records_discovered_after_exclusions": len(specs),
        "n_clean_windows": len(clean_rows),
        "n_samples": len(metadata),
        "n_failures": len(failures),
        "split_counts": {"test": len(metadata)},
        "excluded_cross_dataset_duplicates": exclusions,
        "limit_records": args.limit_records,
        "combination_snr_counts": {
            f"{noise}|{snr:g}dB": int(count)
            for (noise, snr), count in metadata.groupby(
                ["noise_type", "snr_target_db"]).size().items()
        },
    }
    (out_dir / "dataset_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{dataset}] done: {len(clean_rows)} clean windows, {len(metadata)} paired views, "
          f"failures {len(failures)}; excluded across databases {len(exclusions)} -> {out_dir}", flush=True)
    return protocol


def main() -> None:
    args = parse_args()
    if args.limit_records is not None and args.limit_records <= 0:
        raise ValueError("--limit-records must be a positive integer")
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("--datasets entries must be unique")
    raw_root = local_path(args.raw_root)
    data_cfg = yaml.safe_load(local_path(args.data_config).read_text(encoding="utf-8"))
    noise_cfg = yaml.safe_load(local_path(args.noise_config).read_text(encoding="utf-8"))
    if int(data_cfg["sampling"]["target_fs"]) != 360:
        raise ValueError("checkpoint evaluation requires target_fs=360")
    summaries = [build_one(dataset, args, raw_root, data_cfg, noise_cfg)
                 for dataset in args.datasets]
    manifest = {
        "protocol": "external paired test v1",
        "external_test_seed": args.seed,
        "datasets": {item["source_dataset"]: {
            "n_clean_windows": item["n_clean_windows"], "n_samples": item["n_samples"],
            "n_failures": item["n_failures"],
            "n_excluded_cross_dataset_duplicates": len(item["excluded_cross_dataset_duplicates"]),
        } for item in summaries},
        "smoke_only": args.limit_records is not None,
    }
    out_root = local_path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "external_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("external test sets completed: " + json.dumps(manifest["datasets"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
