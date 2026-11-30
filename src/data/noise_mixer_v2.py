from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.noise_mixer import FS, NoiseMixer, SampleMeta

GLOBAL_ARTIFACTS = ("BW", "powerline")


@dataclass
class SampleMetaV2(SampleMeta):
    source_sample_id: str = ""
    view_index: int = 0
    base_snr_target_db: float | None = None
    local_artifact_mask_path: str = ""
    global_artifact_labels: str = ""


class NoiseMixerV2(NoiseMixer):

    def mix(self, clean: np.ndarray, meta_kwargs: dict,
            snr_in_db: float | None = None, is_test: bool = False,
            base_snr_target_db: float | None = None) -> tuple[np.ndarray, SampleMetaV2]:
        n = len(clean)
        if n <= 0:
            raise ValueError("clean input must not be empty")
        requested_snr = base_snr_target_db if base_snr_target_db is not None else snr_in_db
        if requested_snr is not None and not np.isfinite(requested_snr):
            raise ValueError("the target SNR must be finite")
        rng = self.rng
        combo = self.sample_combination()
        test_target = float(requested_snr) if is_test and requested_snr is not None else None
        severe_artifact = bool(meta_kwargs.get("severe_artifact", False))
        mask_path = meta_kwargs["mask_path"]
        local_path = meta_kwargs["local_mask_path"]
        common = dict(
            sample_id=meta_kwargs["sample_id"], patient_id=meta_kwargs["patient_id"],
            record=meta_kwargs["record"], lead=meta_kwargs["lead"],
            split=meta_kwargs["split"], artifact_mask_path=mask_path,
            source_sample_id=meta_kwargs.get("source_sample_id", meta_kwargs["sample_id"]),
            view_index=int(meta_kwargs.get("view_index", 0)),
            base_snr_target_db=(float(requested_snr) if requested_snr is not None else None),
            local_artifact_mask_path=local_path,
            client_id=meta_kwargs.get("client_id", "C0"))

        if not is_test and not severe_artifact and rng.random() < self.cfg.get("clean_preserve_frac", 0.15):
            np.save(mask_path, np.zeros(n, dtype=bool))
            np.save(local_path, np.zeros(n, dtype=bool))
            return clean.copy(), SampleMetaV2(
                **common, noise_type="none", snr_in_db=float("inf"),
                snr_target_db=None, snr_actual_db=float("inf"), quality_label="good",
                clean_preserved=True, seed=int(rng.integers(2 ** 31)),
                global_artifact_labels="")

        noise_total = np.zeros(n)
        local_mask = np.zeros(n, dtype=bool)
        global_mask = np.zeros(n, dtype=bool)
        for ntype in combo:
            seg = self._random_segment(ntype, n)
            if self.cfg.get("augment", {}).get("enabled") and ntype != "BW" and \
               rng.random() < self.cfg["augment"].get("time_varying_snr", {}).get("prob", 0.0):
                seg = self._time_vary(seg)
            if ntype == "BW":
                noise_total += seg
                global_mask |= np.ones(n, dtype=bool)
            else:
                placed, selected = self._place_local(seg, n)
                noise_total += placed
                local_mask |= selected

        signal_power = np.mean(clean ** 2) + 1e-12
        noise_power = np.mean(noise_total ** 2) + 1e-12
        if requested_snr is not None:
            target_noise_power = signal_power / (10 ** (float(requested_snr) / 10))
            scale = np.sqrt(target_noise_power / noise_power)
        else:
            lo, hi = self.cfg.get("amp_jitter", [0.7, 1.5])
            scale = rng.uniform(lo, hi)
        noise_total *= scale

        powerline = False
        aug_cfg = self.cfg.get("augment", {})
        if aug_cfg.get("enabled"):
            noisy = clean + noise_total
            if rng.random() < aug_cfg.get("powerline", {}).get("prob", 0):
                noisy = self._add_powerline(noisy)
                powerline = True
                global_mask |= np.ones(n, dtype=bool)
            if rng.random() < aug_cfg.get("burst", {}).get("prob", 0):
                noisy, selected = self._add_burst(noisy)
                local_mask |= selected
            if rng.random() < aug_cfg.get("electrode_pop", {}).get("prob", 0):
                noisy, selected = self._add_electrode_pop(noisy)
                local_mask |= selected
            if rng.random() < aug_cfg.get("saturation", {}).get("prob", 0):
                noisy, selected = self._add_saturation(noisy)
                local_mask |= selected
                severe_artifact = True
            if rng.random() < aug_cfg.get("packet_loss", {}).get("prob", 0):
                noisy, selected = self._add_packet_loss(noisy)
                local_mask |= selected
                severe_artifact = True
        else:
            noisy = clean + noise_total

        combined_mask = local_mask | global_mask
        noisy = np.asarray(noisy, dtype=np.float32)
        clean64 = np.asarray(clean, dtype=np.float64)
        residual64 = noisy.astype(np.float64) - clean64
        actual_snr = float(10 * np.log10(
            (np.mean(clean64 ** 2) + 1e-12) / (np.mean(residual64 ** 2) + 1e-12)))
        fraction = combined_mask.mean()
        if severe_artifact or actual_snr < 0:
            quality = "discard"
        elif fraction == 0 or actual_snr >= 10:
            quality = "good"
        else:
            quality = "noisy"
        labels = [name for name, present in (("BW", "BW" in combo), ("powerline", powerline))
                  if present]
        meta = SampleMetaV2(
            **common, noise_type=",".join(combo),
            snr_in_db=float(test_target if test_target is not None else actual_snr),
            snr_target_db=test_target, snr_actual_db=actual_snr,
            quality_label=quality, clean_preserved=False, seed=int(rng.integers(2 ** 31)),
            global_artifact_labels=",".join(labels))
        np.save(mask_path, combined_mask)
        np.save(local_path, local_mask)
        return noisy, meta
