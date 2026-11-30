import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def _patient_hash(patient_id: str, seed: int) -> float:
    h = hashlib.sha256(f"{patient_id}|{seed}".encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def make_splits(records: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 0) -> dict:
    assert abs(sum(ratios) - 1.0) < 1e-9, f"ratios must sum to one, got {sum(ratios)}"
    pids = sorted(records["patient_id"].unique().tolist())

    r = np.array([_patient_hash(str(p), seed) for p in pids])
    edges = np.cumsum(ratios)[:-1]
    split_idx = np.digitize(r, edges) # 0/1/2
    patient_split = {p: SPLITS[i] for p, i in zip(pids, split_idx)}

    samples = [
        {"patient_id": row.patient_id, "record": row.record, "lead": row.lead,
         "split": patient_split[row.patient_id]}
        for row in records.itertuples()
    ]
    return {
        "seed": seed,
        "ratios": list(ratios),
        "n_patients": len(pids),
        "patients": patient_split,
        "samples": samples,
    }


def make_record_splits(records: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 0) -> dict:
    assert abs(sum(ratios) - 1.0) < 1e-9
    keys = sorted(records["record"].unique().tolist())
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(keys))
    n_tr = int(round(len(keys) * ratios[0]))
    n_va = int(round(len(keys) * ratios[1]))
    assign = {}
    for i, k in enumerate(keys):
        assign[k] = SPLITS[0] if i < n_tr else (SPLITS[1] if i < n_tr + n_va else SPLITS[2])
    samples = [
        {"patient_id": row.patient_id, "record": row.record, "lead": row.lead,
         "split": assign[row.record]}
        for row in records.itertuples()
    ]
    pids = sorted(records["patient_id"].unique().tolist())
    return {
        "seed": seed, "ratios": list(ratios), "strategy": "record",
        "n_patients": len(pids),
        "patients": {},
        "samples": samples,
    }


def audit_manifest(manifest: dict) -> tuple[bool, dict]:
    strategy = manifest.get("strategy", "patient")
    patients = manifest.get("patients", {})
    leak = []
    by_patient: dict = {}
    for s in manifest["samples"]:
        by_patient.setdefault(s["patient_id"], set()).add(s["split"])
        if patients and patients.get(s["patient_id"]) != s["split"]:
            leak.append(("manifest_vs_assignment", s["patient_id"]))
    for pid, splits in by_patient.items():
        if len(splits) > 1:
            leak.append(("cross_split_patient", pid))

    counts = {sp: {"patients": 0, "samples": 0} for sp in SPLITS}
    for pid, sp in patients.items():
        counts[sp]["patients"] += 1
    for s in manifest["samples"]:
        counts[s["split"]]["samples"] += 1
    if not patients:
        seen = set()
        for s in manifest["samples"]:
            if (s["patient_id"], s["split"]) not in seen:
                seen.add((s["patient_id"], s["split"]))
                counts[s["split"]]["patients"] += 1

    report = {
        "strategy": strategy,
        "n_patients": manifest["n_patients"],
        "n_samples": len(manifest["samples"]),
        "leak_count": len(leak),
        "leaks": leak[:20],
        "counts": counts,
        "passed": len(leak) == 0,
    }
    return report["passed"], report


def save_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)


def load_manifest(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
