"""Build the unified 360 Hz noise library from MIT-BIH NST with temporal isolation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pipeline import resample_to # noqa: E402

FS = 360
SPLITS = ("train", "val", "test")
RATIOS = (0.80, 0.10, 0.10)
NST_RECORDS = {"bw": "BW", "em": "EM", "ma": "MA"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    raw = Path(cfg["noise"]["sources"]["mitbih_nst"])
    if not raw.exists():
        print(f"[error] not found: {raw}; download MIT-BIH NST first (see data/raw/SOURCES.md)")
        sys.exit(1)

    try:
        import wfdb
    except ImportError:
        print("[error] requires wfdb: pip install wfdb")
        sys.exit(1)

    out_root = Path(cfg["noise"]["library_dir"])
    index = []
    for rec_name, ntype in NST_RECORDS.items():
        hea = list(raw.rglob(f"{rec_name}.hea"))
        if not hea:
            print(f"[error] not found: {rec_name}.hea headers (searched under {raw} )")
            sys.exit(1)
        rec = wfdb.rdrecord(str(hea[0].with_suffix("")))
        fs_in = int(rec.fs)
        n_samples = rec.p_signal.shape[0]
        edges = [int(n_samples * r) for r in np.cumsum(RATIOS)[:-1]]

        for ch in range(rec.p_signal.shape[1]):
            sig = rec.p_signal[:, ch]
            sig = np.nan_to_num(sig.astype(np.float64))
            sig = resample_to(sig, fs_in, FS)
            bounds = [0] + [int(round(e * FS / fs_in)) for e in edges] + [len(sig)]
            for sp, s, e in zip(SPLITS, bounds[:-1], bounds[1:]):
                seg = sig[s:e]
                if len(seg) < FS:
                    continue
                fname = f"{ntype}_{rec_name}_ch{ch}_{sp}.npy"
                out_dir = out_root / sp
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / fname, seg.astype(np.float32))
                index.append({"noise_type": ntype, "file": f"{sp}/{fname}",
                              "n_samples": len(seg), "fs": FS, "split": sp,
                              "source_record": rec_name, "channel": ch})

    (out_root / "index.json").write_text(json.dumps(index, indent=1))
    df = {}
    for e in index:
        df.setdefault((e["noise_type"], e["split"]), 0)
        df[(e["noise_type"], e["split"])] += e["n_samples"] / FS / 60
    print(f"noise library written to {out_root} (minutes: ")
    for k in sorted(df):
        print(f" {k[0]:3s} {k[1]:5s}: {df[k]:.1f} min")
    print("done")


if __name__ == "__main__":
    main()
