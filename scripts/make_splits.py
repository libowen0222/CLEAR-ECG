"""Create and audit the patient-level split manifest."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import make_splits, make_record_splits, audit_manifest, save_manifest # noqa: E402
from src.utils.seed import fix_seed # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategy", default="patient", choices=["patient", "record"],
                    help="record is used only for ablation 1 (leak quantification); outputs carry a _record suffix")
    ap.add_argument("--out", default=None, help="manifest output path (defaults to the config path; record adds a suffix automatically)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    fix_seed(args.seed)

    index_path = Path(cfg["records_index"])
    if not index_path.exists():
        print(f"[error] record index not found: {index_path}")
        print("build the record index from raw PTB-XL first (scripts/build_records_index.py); "
              "the CSV needs patient_id, record and lead")
        sys.exit(1)

    records = pd.read_csv(index_path, dtype={"patient_id": str})
    if args.strategy == "record":
        manifest = make_record_splits(records, cfg["split"]["ratios"], seed=args.seed)
    else:
        manifest = make_splits(records, cfg["split"]["ratios"], seed=args.seed)

    out_path = args.out or cfg["split"]["manifest_path"]
    if args.strategy == "record" and args.out is None:
        p = Path(out_path)
        out_path = str(p.with_name(p.stem + "_record" + p.suffix))

    ok, report = audit_manifest(manifest)
    save_manifest(manifest, out_path)

    print(f"strategy={args.strategy} patients={report['n_patients']} samples={report['n_samples']}")
    for sp, c in report["counts"].items():
        print(f" {sp:5s}: patients={c['patients']:6d} samples={c['samples']:6d}")
    print(f"leakage: {report['leak_count']} occurrences")
    if not ok:
        if args.strategy == "record":
            print(" (the record split is expected to leak, which is exactly what ablation 1 quantifies; the manifest is kept for the control run)")
            print(f" -> {out_path}")
        else:
            print("audit failed", report["leaks"])
            sys.exit(2)
    else:
        print(f"audit passed -> {out_path}")


if __name__ == "__main__":
    main()
