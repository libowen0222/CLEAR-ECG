"""Build the BUT QDB window-level human-quality dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pipeline import preprocess_record # noqa: E402
from src.data.splits import audit_manifest, make_splits, save_manifest # noqa: E402

QUALITY_BY_CLASS = {1: "good", 2: "noisy", 3: "discard"}
ANNOTATOR_COLUMNS = {
    "annotator1": (0, 3),
    "annotator2": (3, 6),
    "annotator3": (6, 9),
    "consensus": (9, 12),
}


def read_annotations(path: Path) -> dict[str, np.ndarray]:
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != 12:
        raise ValueError(f"{path} expected 12 columns, got {raw.shape[1]} columns")
    annotations: dict[str, np.ndarray] = {}
    for name, (lo, hi) in ANNOTATOR_COLUMNS.items():
        part = raw.iloc[:, lo:hi].dropna().to_numpy(dtype=np.int64)
        if len(part) == 0:
            raise ValueError(f"{path} {name} annotation is empty")
        starts, ends, labels = part.T
        if np.any(starts < 1) or np.any(ends < starts):
            raise ValueError(f"{path} {name} invalid sample interval")
        if not set(np.unique(labels)).issubset({0, 1, 2, 3}):
            raise ValueError(f"{path} {name} labels outside 0/1/2/3")
        order = np.argsort(starts, kind="stable")
        annotations[name] = part[order]
    return annotations


def consensus_windows(consensus: np.ndarray, window_samples: int):
    for start, end, label in consensus:
        if int(label) == 0:
            continue
        stop = int(end) - window_samples + 2
        for window_start in range(int(start), stop, window_samples):
            yield window_start, window_start + window_samples - 1, int(label)


def majority_label(annotation: np.ndarray, start: int, end: int) -> tuple[int, float, float]:
    labels = np.zeros(end - start + 1, dtype=np.int8)
    for segment_start, segment_end, label in annotation:
        if segment_end < start:
            continue
        if segment_start > end:
            break
        if label == 0:
            continue
        lo = max(int(segment_start), start)
        hi = min(int(segment_end), end)
        labels[lo - start:hi - start + 1] = int(label)
    covered = int(np.count_nonzero(labels))
    coverage = covered / len(labels)
    if covered == 0:
        return 0, 0.0, 0.0
    counts = np.bincount(labels, minlength=4)
    label = int(np.argmax(counts[1:]) + 1)
    purity = float(counts[label] / covered)
    return label, float(coverage), purity


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", default="data/raw/but-qdb")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out-dir", default="data/processed/butqdb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="build at most the first N windows")
    ap.add_argument("--records", nargs="+", default=None, help="process the given record only")
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--pad-s", type=float, default=5.0)
    ap.add_argument("--dry-run", action="store_true", help="count windows and splits only; do not read waveforms")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.window_s <= 0 or args.pad_s < 0:
        raise ValueError("window-s must be positive and pad-s non-negative")

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    cfg = load_yaml(args.config)
    target_fs = int(cfg["sampling"]["target_fs"])
    headers = sorted(raw_dir.glob("*/*_ECG.hea"))
    if args.records:
        selected = set(args.records)
        headers = [path for path in headers if path.name.split("_")[0] in selected]
    if not headers:
        raise FileNotFoundError(f"{raw_dir} : no matching *_ECG.hea found")

    records = pd.DataFrame([
        {"patient_id": path.name.split("_")[0][:3],
         "record": path.name.split("_")[0], "lead": "ECG"}
        for path in headers
    ])
    manifest = make_splits(records, ratios=cfg["split"]["ratios"], seed=args.seed)
    passed, audit = audit_manifest(manifest)
    if not passed:
        raise RuntimeError(f"BUT QDB subject-split audit failed: {audit}")
    split_by_record = {s["record"]: s["split"] for s in manifest["samples"]}

    out_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, out_dir / "split_manifest.json")
    (out_dir / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    metadata: list[dict] = []
    planned_rows: list[dict] = []
    failures: list[dict] = []
    stop = False
    for hea in headers:
        if stop:
            break
        record = hea.name.split("_")[0]
        annotation_path = hea.with_name(f"{record}_ANN.csv")
        if not annotation_path.exists():
            raise FileNotFoundError(f"missing {annotation_path}")
        annotations = read_annotations(annotation_path)
        if not args.dry_run:
            import wfdb
            header = wfdb.rdheader(str(hea.with_suffix("")))
        source_fs = 1000 if args.dry_run else int(header.fs)
        n_samples = None if args.dry_run else int(header.sig_len)
        if source_fs != 1000:
            raise ValueError(f"{record} expected 1000 Hz, got {source_fs} Hz")
        window_samples = int(round(args.window_s * source_fs))
        target_length = int(round(args.window_s * target_fs))
        pad_samples = int(round(args.pad_s * source_fs))
        split = split_by_record[record]

        for start, end, quality_class in consensus_windows(
                annotations["consensus"], window_samples):
            if (not args.dry_run and args.limit is not None
                    and len(metadata) + len(failures) >= args.limit):
                stop = True
                break
            planned_rows.append({"record": record, "subject_id": record[:3],
                                 "split": split, "quality_label": QUALITY_BY_CLASS[quality_class]})
            if args.dry_run:
                if args.limit is not None and len(planned_rows) >= args.limit:
                    stop = True
                    break
                continue

            sample_id = f"{record}_{start:010d}"
            try:
                import wfdb
                start0 = start - 1
                read_start = max(0, start0 - pad_samples)
                read_end = min(n_samples, end + pad_samples)
                left_samples = start0 - read_start
                segment = wfdb.rdrecord(
                    str(hea.with_suffix("")), sampfrom=read_start, sampto=read_end)
                x = np.asarray(segment.p_signal[:, 0], dtype=np.float64)
                if not np.isfinite(x).all():
                    raise ValueError("local waveform contains NaN/inf; no silent interpolation is applied")
                processed = preprocess_record(
                    x, int(segment.fs), target_fs, cfg["preprocess"])
                center = int(round(left_samples * target_fs / source_fs))
                signal = processed["x"][center:center + target_length]
                if len(signal) != target_length:
                    raise ValueError(f"preprocessed window length {len(signal)} != {target_length}")

                signal_path = out_dir / "signals" / f"{sample_id}.npy"
                signal_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(signal_path, signal.astype(np.float32))
                row = {
                    "sample_id": sample_id,
                    "subject_id": record[:3],
                    "patient_id": record[:3],
                    "record": record,
                    "lead": "ECG",
                    "split": split,
                    "signal_path": str(signal_path),
                    "start_sample_1000": start,
                    "end_sample_1000_inclusive": end,
                    "window_start_s": (start - 1) / source_fs,
                    "window_end_s": end / source_fs,
                    "fs": target_fs,
                    "quality_class": quality_class,
                    "quality_label": QUALITY_BY_CLASS[quality_class],
                    "scale_median": processed["scale_stats"]["median"],
                    "scale_mad": processed["scale_stats"]["mad"],
                    "flag_saturated": bool(processed["flags"].saturated),
                    "flag_flatline": bool(processed["flags"].flatline),
                    "flag_dropout": bool(processed["flags"].dropout),
                }
                for name in ("annotator1", "annotator2", "annotator3"):
                    label, coverage, purity = majority_label(annotations[name], start, end)
                    row[f"{name}_class"] = label
                    row[f"{name}_label"] = QUALITY_BY_CLASS.get(label, "unannotated")
                    row[f"{name}_coverage"] = coverage
                    row[f"{name}_purity"] = purity
                metadata.append(row)
                if len(metadata) % 100 == 0:
                    print(f"written {len(metadata)} windows (currently {record})")
            except Exception as exc:
                failures.append({"record": record, "start": start,
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"[warning] skipping {sample_id}: {exc}")

    planned = pd.DataFrame(planned_rows)
    if planned.empty:
        raise RuntimeError("no label-only window can be built")
    summary_by_group = (planned.groupby(["split", "quality_label"]).size()
                        .rename("n_windows").reset_index())
    summary_by_group.to_csv(out_dir / "window_summary.csv", index=False)
    print("\nplanned window distribution: ")
    print(summary_by_group.to_string(index=False))

    if not args.dry_run:
        if not metadata:
            raise RuntimeError(f"no waveform was written; failures={len(failures)}")
        frame = pd.DataFrame(metadata)
        frame.to_csv(out_dir / "metadata.csv", index=False)
        with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
            for row in metadata:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if failures:
            (out_dir / "failures.json").write_text(
                json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {
            "seed": args.seed,
            "n_records": len(headers),
            "n_subjects": int(records["patient_id"].nunique()),
            "n_planned_windows": len(planned_rows),
            "n_written": len(metadata),
            "n_failures": len(failures),
            "window_s": args.window_s,
            "pad_s": args.pad_s,
            "source_fs": 1000,
            "target_fs": target_fs,
            "dry_run": False,
            "label_counts": frame["quality_label"].value_counts().to_dict(),
            "split_counts": frame["split"].value_counts().to_dict(),
        }
        (out_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\ndone: {len(metadata)} windows, failures: {len(failures)} -> {out_dir}")
    else:
        print(f"dry run completed without reading waveforms; split manifest and window statistics written {out_dir}")


if __name__ == "__main__":
    main()
