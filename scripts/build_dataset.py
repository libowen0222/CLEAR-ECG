"""Preprocess PTB-XL and synthesize contamination to produce the base dataset."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import load_manifest # noqa: E402
from src.data.noise_mixer import NoiseMixer # noqa: E402
from src.utils.seed import fix_seed # noqa: E402


def load_noise_library(library_dir: Path, split: str) -> dict:
    lib = {}
    for f in sorted((library_dir / split).glob("*.npy")):
        ntype = f.stem.split("_")[0]
        lib.setdefault(ntype, []).append(np.load(f).astype(np.float64))
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--noise-config", default="configs/noise.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N samples (smoke test)")
    ap.add_argument("--leads", nargs="+", default=["II"], help="lead to use (default lead II)")
    ap.add_argument("--manifest", default=None,
                    help="override the split manifest path; the record-split ablation must set it explicitly")
    ap.add_argument("--out-dir", default=None,
                    help="override the output directory so ablation data never overwrites the main run_seedN")
    ap.add_argument("--stats-source", default="record", choices=["record", "fixed_train"],
                    help="record: per-record oracle statistics (default protocol); "
                         "fixed_train: fixed training-split statistics (deployable variant)")
    ap.add_argument("--fixed-stats-file", default=None,
                    help="statistics JSON used when stats_source=fixed_train "
                         "(output of scripts/compute_fixed_stats.py)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.stats_source == "fixed_train":
        if not args.fixed_stats_file:
            raise ValueError("--stats-source fixed_train requires --fixed-stats-file")
        fixed = json.loads(Path(args.fixed_stats_file).read_text(encoding="utf-8"))
        cfg["preprocess"].setdefault("robust", {})["stats_source"] = "fixed_train"
        cfg["preprocess"]["robust"]["fixed_stats"] = {
            "median": fixed["median"], "mad": fixed["mad"]}
        print(f"fixed statistics: median={fixed['median']:.6f} MAD={fixed['mad']:.6f} "
              f"({fixed.get('n_records', '?')} train records)")
    ncfg = yaml.safe_load(open(args.noise_config, encoding="utf-8"))
    fix_seed(args.seed)

    manifest_path = Path(args.manifest or cfg["split"]["manifest_path"])
    if not manifest_path.exists():
        print(f"[error] split manifest not found: {manifest_path}; run scripts/make_splits.py first")
        sys.exit(1)
    raw_dir = Path(cfg["raw_dir"])
    rec500 = raw_dir / "records500"
    if not rec500.exists():
        print(f"[error] not found: {rec500}; download PTB-XL and run scripts/build_records_index.py first")
        sys.exit(1)

    import wfdb
    from src.data.pipeline import preprocess_record

    manifest = load_manifest(manifest_path)
    fs = cfg["sampling"]["target_fs"]
    seg_len = int(ncfg.get("segment_len_s", 10) * fs)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.stats_source == "fixed_train":
        out_dir = Path("data/processed") / f"run_fixed_seed{args.seed}"
    else:
        out_dir = Path("data/processed") / f"run_seed{args.seed}"
    for sub in ("clean", "noisy", "masks"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    samples = [s for s in manifest["samples"] if s["lead"] in args.leads][: args.limit]
    libs = {sp: load_noise_library(Path(cfg["noise"]["library_dir"]), sp) for sp in ("train", "val", "test")}
    hea_index = {p.stem: p for p in rec500.rglob("*_hr.hea")}

    metas, failures = [], 0
    for i, s in enumerate(samples):
        split = s["split"]
        mixer = NoiseMixer(libs[split], ncfg, seed=args.seed * 100000 + i)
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

        out = preprocess_record(x, int(rec.fs), fs, cfg["preprocess"])
        clean = out["x"].astype(np.float32)
        if len(clean) > seg_len:
            clean = clean[:seg_len]
        elif len(clean) < seg_len:
            print(f"[warning] {s['record']}/{s['lead']} length {len(clean)} < {seg_len}; skipped")
            failures += 1
            continue

        sid = f"{split}-{i:06d}"
        is_test = split == "test"
        snr = float(cfg["noise"]["snr_in_test"][i % len(cfg["noise"]["snr_in_test"])]) if is_test else None
        noisy, meta = mixer.mix(
            clean,
            meta_kwargs={"sample_id": sid, "patient_id": s["patient_id"],
                         "record": s["record"], "lead": s["lead"], "split": split,
                         "mask_path": str(out_dir / "masks" / f"{sid}.npy")},
            snr_in_db=snr, is_test=is_test)
        np.save(out_dir / "clean" / f"{sid}.npy", clean)
        np.save(out_dir / "noisy" / f"{sid}.npy", noisy.astype(np.float32))
        metas.append(meta.__dict__)

    pd.DataFrame(metas).to_csv(out_dir / "metadata.csv", index=False)
    with open(out_dir / "metadata.jsonl", "w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    import hashlib
    source_paths = ("src/data/noise_mixer.py", "src/data/pipeline.py",
                    "scripts/build_dataset.py")
    protocol = {
        "protocol_version": 2,
        "seed": args.seed,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                          for path in source_paths},
        "data_config": cfg,
        "noise_config": ncfg,
        "n_samples": len(metas),
        "n_failures": failures,
        "split_counts": pd.DataFrame(metas).groupby("split").size().to_dict() if metas else {},
        "snr_semantics": "snr_target_db is the base-noise calibration target; snr_actual_db is the measured SNR after all augmentations",
        "quality_semantics": "synthetic proxy labels; saturation or dropped beats map to discard; BUT QDB is used for external evaluation only",
    }
    (out_dir / "dataset_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"succeeded: {len(metas)}, failed: {failures} -> {out_dir}")
    if metas:
        md = pd.DataFrame(metas)
        print(md.groupby(["split", "noise_type"]).size().to_string())


if __name__ == "__main__":
    main()
