"""Build the PTB-XL record index (records.csv) used by all splits."""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    raw = Path(cfg["raw_dir"])
    db_csv = raw / "ptbxl_database.csv"
    rec500 = raw / "records500"
    if not db_csv.exists() or not rec500.exists():
        print(f"[error] requires {db_csv} and {rec500}; download PTB-XL first (see data/raw/SOURCES.md)")
        sys.exit(1)

    db = pd.read_csv(db_csv)
    if "patient_id" not in db.columns:
        print(f"[error] {db_csv} missing the patient_id column; columns are: {list(db.columns)}")
        sys.exit(1)

    try:
        import wfdb
    except ImportError:
        print("[error] requires wfdb: pip install wfdb")
        sys.exit(1)

    hea_files = sorted(rec500.rglob("*_hr.hea"))
    if not hea_files:
        print(f"[error] {rec500} : no *_hr.hea found; directory layout: {list(rec500.iterdir())[:5]}")
        sys.exit(1)

    rows = []
    for hea in hea_files:
        record = hea.stem # 00001_hr
        m = re.match(r"(\d{5})_hr", record)
        if not m:
            continue
        ecg_id = int(m.group(1))
        hit = db[db["ecg_id"] == ecg_id]
        if hit.empty:
            print(f"[warning] ecg_id={ecg_id} is absent from ptbxl_database.csv; skipped")
            continue
        pid = str(hit.iloc[0]["patient_id"])
        try:
            rec = wfdb.rdheader(str(hea.with_suffix("")))
        except Exception as e:
            print(f"[warning] reading {hea.name} failed: {e}")
            continue
        for lead in rec.sig_name:
            rows.append({"patient_id": pid, "record": record, "lead": lead})

    out = pd.DataFrame(rows)
    out_path = Path(cfg["records_index"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f" index {len(out)} (record, lead) entries covering {out['patient_id'].nunique()} patients -> {out_path}")
    print(out["lead"].value_counts().to_string())


if __name__ == "__main__":
    main()
