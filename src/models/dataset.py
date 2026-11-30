from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

QUALITY_CLASSES = ("good", "noisy", "discard")
NOISE_TYPES = ("MA", "EM", "BW")
GLOBAL_ARTIFACTS = ("BW", "powerline")


class NoisyECGDataset(Dataset):
    def __init__(self, run_dir: str | Path, split: str, leads: list[str] | None = None,
                 mode: str = "denoise"):
        assert mode in ("denoise", "multitask")
        self.run_dir = Path(run_dir)
        self.mode = mode
        md = pd.read_csv(self.run_dir / "metadata.csv")
        md = md[md["split"] == split]
        if leads:
            md = md[md["lead"].isin(leads)]
        self.meta = md.reset_index(drop=True)
        local = self.meta.get("local_artifact_mask_path", pd.Series(index=self.meta.index,
                                                                    dtype=object))
        present = local.notna() & local.astype(str).str.len().gt(0)
        if present.any() and not present.all():
            raise ValueError(f"{run_dir}/{split} has incomplete local-mask labels; the legacy fallback must not be mixed in")
        self.has_v2_labels = bool(len(self.meta) and present.all() and
                                  "global_artifact_labels" in self.meta)

    def __len__(self) -> int:
        return len(self.meta)

    def _load(self, i: int):
        row = self.meta.iloc[i]
        sid = row["sample_id"]
        clean = np.load(self.run_dir / "clean" / f"{sid}.npy").astype(np.float32)
        noisy = np.load(self.run_dir / "noisy" / f"{sid}.npy").astype(np.float32)
        mask = np.load(row["artifact_mask_path"]).astype(np.float32)
        return row, noisy, clean, mask.reshape(-1, 1)

    def __getitem__(self, i: int):
        row, noisy, clean, mask = self._load(i)
        if self.mode == "denoise":
            return (torch.from_numpy(noisy).unsqueeze(-1),
                    torch.from_numpy(clean).unsqueeze(-1))
        nt = row["noise_type"]
        nt_label = torch.tensor([1.0 if t in str(nt).split(",") else 0.0
                                 for t in NOISE_TYPES])
        sample = {
            "noisy": torch.from_numpy(noisy).unsqueeze(-1),
            "clean": torch.from_numpy(clean).unsqueeze(-1),
            "mask": torch.from_numpy(mask),
            "quality_label": torch.tensor(QUALITY_CLASSES.index(row["quality_label"])),
            "noise_type_label": nt_label,
        }
        if self.has_v2_labels:
            local = np.load(row["local_artifact_mask_path"]).astype(np.float32).reshape(-1, 1)
            if local.shape != mask.shape:
                raise ValueError(f"{row['sample_id']} local mask length does not match the waveform")
            raw = row["global_artifact_labels"]
            tokens = set() if pd.isna(raw) else set(str(raw).split(","))
            unknown = tokens - set(GLOBAL_ARTIFACTS)
            if unknown:
                raise ValueError(f"unknown global-artifact label: {sorted(unknown)}")
            sample.update({
                "local_mask": torch.from_numpy(local),
                "global_artifact_label": torch.tensor(
                    [float(name in tokens) for name in GLOBAL_ARTIFACTS]),
                "mask_label_mode": "exact_local_global",
            })
        return sample
