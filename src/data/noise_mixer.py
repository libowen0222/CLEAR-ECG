from dataclasses import dataclass, asdict

import numpy as np

FS = 360
N_TYPES = ("EM", "MA", "BW")


@dataclass
class SampleMeta:
    sample_id: str
    patient_id: str
    record: str
    lead: str
    split: str
    noise_type: str
    artifact_mask_path: str
    snr_in_db: float
    snr_target_db: float | None
    snr_actual_db: float
    quality_label: str
    clean_preserved: bool
    seed: int
    client_id: str = "C0"


class NoiseMixer:

    def __init__(self, noise_lib: dict, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        for t, pool in noise_lib.items():
            if not pool:
                raise ValueError(f"noise library is empty: {t}")
        self.noise_lib = noise_lib
        self._validate_combination_config()

    def _validate_combination_config(self) -> None:
        combos = self.cfg.get("combinations")
        probs = np.asarray(self.cfg.get("combo_probs", []), dtype=float)
        if not isinstance(combos, list) or not combos:
            raise ValueError("combinations must be a non-empty list")
        if any(not isinstance(combo, (list, tuple)) or not combo or
               any(ntype not in N_TYPES for ntype in combo) or
               len(set(combo)) != len(combo) for combo in combos):
            raise ValueError(f"invalid noise combination; supported types are {N_TYPES} ; entries inside a combination must be unique")
        if probs.ndim != 1 or len(probs) != len(combos):
            raise ValueError("combo_probs must have the same length as combinations")
        if not np.isfinite(probs).all() or np.any(probs < 0):
            raise ValueError("combo_probs must be finite and non-negative")
        if not np.isclose(probs.sum(), 1.0, rtol=0.0, atol=1e-8):
            raise ValueError(f"combo_probs must sum to one, got {probs.sum():.12g}")

    def _pick(self, ntype: str) -> np.ndarray:
        pool = self.noise_lib[ntype]
        return pool[self.rng.integers(len(pool))]

    def _random_segment(self, ntype: str, n: int) -> np.ndarray:
        src = self._pick(ntype)
        if len(src) >= n:
            s = self.rng.integers(len(src) - n + 1)
            return src[s:s + n].copy()
        reps = int(np.ceil(n / len(src)))
        tiled = np.tile(src, reps)
        return tiled[:n].copy()

    def _place_local(self, noise: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.cfg["local_noise"]["dur_range_s"]
        dur = int(self.rng.uniform(lo, hi) * FS)
        dur = min(dur, n)
        start = int(self.rng.integers(0, n - dur + 1))
        out = np.zeros(n)
        mask = np.zeros(n, dtype=bool)
        out[start:start + dur] = noise[:dur]
        mask[start:start + dur] = True
        return out, mask

    def _add_powerline(self, x: np.ndarray, fs: float = FS) -> np.ndarray:
        aug = self.cfg.get("augment", {})
        pl = aug.get("powerline", {})
        f0 = float(pl.get("freqs_hz", [50])[self.rng.integers(len(pl.get("freqs_hz", [50])))])
        t = np.arange(len(x)) / fs
        y = x.copy()
        for h in range(1, int(pl.get("harmonics", 3)) + 1):
            amp = 0.05 / h
            phase = self.rng.uniform(0, 2 * np.pi)
            y = y + amp * np.sin(2 * np.pi * f0 * h * t + phase)
        return y

    def _add_burst(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aug = self.cfg.get("augment", {})
        dur = int(self.rng.uniform(*aug.get("burst", {}).get("dur_range_s", [0.05, 0.5])) * FS)
        start = int(self.rng.integers(0, len(x) - dur + 1))
        y = x.copy()
        y[start:start + dur] += self.rng.normal(0, 1.0, dur) * np.max(np.abs(x))
        mask = np.zeros(len(x), dtype=bool)
        mask[start:start + dur] = True
        return y, mask

    def _add_electrode_pop(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dur = int(self.rng.uniform(0.02, 0.2) * FS)
        start = int(self.rng.integers(0, len(x) - dur + 1))
        step = self.rng.choice([-1, 1]) * self.rng.uniform(0.2, 0.8) * np.max(np.abs(x))
        y = x.copy()
        y[start:start + dur] += step * np.hanning(dur)
        mask = np.zeros(len(x), dtype=bool)
        mask[start:start + dur] = True
        return y, mask

    def _add_saturation(self, x: np.ndarray, clip: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        y = x.copy()
        seg = int(self.rng.uniform(0.5, 2.0) * FS)
        start = int(self.rng.integers(0, len(x) - seg + 1))
        y[start:start + seg] = np.clip(y[start:start + seg], -clip, clip)
        mask = np.zeros(len(x), dtype=bool)
        mask[start:start + seg] = True
        return y, mask

    def _add_packet_loss(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aug = self.cfg.get("augment", {})
        dur = int(self.rng.uniform(*aug.get("packet_loss", {}).get("dur_range_s", [0.05, 0.3])) * FS)
        start = int(self.rng.integers(0, len(x) - dur + 1))
        y = x.copy()
        y[start:start + dur] = 0.0
        mask = np.zeros(len(x), dtype=bool)
        mask[start:start + dur] = True
        return y, mask

    def _time_vary(self, noise: np.ndarray) -> np.ndarray:
        n = len(noise)
        k = max(2, n // 360)
        env = self.rng.uniform(0.3, 1.7, k)
        env = np.interp(np.linspace(0, k - 1, n), np.arange(k), env)
        return noise * env

    def sample_combination(self) -> list[str]:
        combos = self.cfg["combinations"]
        probs = np.asarray(self.cfg["combo_probs"], dtype=float)
        return list(combos[self.rng.choice(len(combos), p=probs)])

    def mix(self, clean: np.ndarray, meta_kwargs: dict,
            snr_in_db: float | None = None, is_test: bool = False) -> tuple[np.ndarray, SampleMeta]:
        n = len(clean)
        rng = self.rng
        combo = self.sample_combination()
        target_snr = float(snr_in_db) if is_test and snr_in_db is not None else None
        severe_artifact = bool(meta_kwargs.get("severe_artifact", False))

        if not is_test and not severe_artifact and rng.random() < self.cfg.get("clean_preserve_frac", 0.15):
            meta = SampleMeta(
                sample_id=meta_kwargs["sample_id"], patient_id=meta_kwargs["patient_id"],
                record=meta_kwargs["record"], lead=meta_kwargs["lead"],
                split=meta_kwargs["split"], noise_type="none",
                artifact_mask_path=meta_kwargs["mask_path"],
                snr_in_db=float("inf"), snr_target_db=None, snr_actual_db=float("inf"),
                quality_label="good", clean_preserved=True, seed=int(rng.integers(2 ** 31)),
                client_id=meta_kwargs.get("client_id", "C0"))
            np.save(meta.artifact_mask_path, np.zeros(n, dtype=bool))
            return clean.copy(), meta

        noise_total = np.zeros(n)
        mask_total = np.zeros(n, dtype=bool)
        for ntype in combo:
            seg = self._random_segment(ntype, n)
            if self.cfg.get("augment", {}).get("enabled") and ntype != "BW" and \
               rng.random() < self.cfg["augment"].get("time_varying_snr", {}).get("prob", 0.0):
                seg = self._time_vary(seg)
            if ntype == "BW":
                noise_total += seg
                mask_total |= np.ones(n, dtype=bool)
            else:
                placed, m = self._place_local(seg, n)
                noise_total += placed
                mask_total |= m

        sig_power = np.mean(clean ** 2) + 1e-12
        noise_power = np.mean(noise_total ** 2) + 1e-12
        if snr_in_db is not None and is_test:
            target_noise_power = sig_power / (10 ** (snr_in_db / 10))
            scale = np.sqrt(target_noise_power / noise_power)
        else:
            lo, hi = self.cfg.get("amp_jitter", [0.7, 1.5])
            scale = rng.uniform(lo, hi)
        noise_total *= scale

        aug_mask_extra = np.zeros(n, dtype=bool)
        aug_cfg = self.cfg.get("augment", {})
        if aug_cfg.get("enabled"):
            noisy = clean + noise_total
            if rng.random() < aug_cfg.get("powerline", {}).get("prob", 0):
                noisy = self._add_powerline(noisy)
                aug_mask_extra |= np.ones(n, dtype=bool)
            if rng.random() < aug_cfg.get("burst", {}).get("prob", 0):
                noisy, m = self._add_burst(noisy)
                aug_mask_extra |= m
            if rng.random() < aug_cfg.get("electrode_pop", {}).get("prob", 0):
                noisy, m = self._add_electrode_pop(noisy)
                aug_mask_extra |= m
            if rng.random() < aug_cfg.get("saturation", {}).get("prob", 0):
                noisy, m = self._add_saturation(noisy)
                aug_mask_extra |= m
                severe_artifact = True
            if rng.random() < aug_cfg.get("packet_loss", {}).get("prob", 0):
                noisy, m = self._add_packet_loss(noisy)
                aug_mask_extra |= m
                severe_artifact = True
        else:
            noisy = clean + noise_total

        mask_total |= aug_mask_extra
        noisy = np.asarray(noisy, dtype=np.float32)
        clean64 = np.asarray(clean, dtype=np.float64)
        residual64 = noisy.astype(np.float64) - clean64
        actual_snr = float(10 * np.log10(
            (np.mean(clean64 ** 2) + 1e-12) / (np.mean(residual64 ** 2) + 1e-12)))
        frac = mask_total.mean()

        if severe_artifact or actual_snr < 0:
            quality_label = "discard"
        elif frac == 0 or actual_snr >= 10:
            quality_label = "good"
        else:
            quality_label = "noisy"

        meta = SampleMeta(
            sample_id=meta_kwargs["sample_id"], patient_id=meta_kwargs["patient_id"],
            record=meta_kwargs["record"], lead=meta_kwargs["lead"],
            split=meta_kwargs["split"], noise_type=",".join(combo),
            artifact_mask_path=meta_kwargs["mask_path"],
            snr_in_db=float(target_snr if target_snr is not None else actual_snr),
            snr_target_db=target_snr, snr_actual_db=actual_snr,
            quality_label=quality_label, clean_preserved=False,
            seed=int(rng.integers(2 ** 31)),
            client_id=meta_kwargs.get("client_id", "C0"))
        np.save(meta.artifact_mask_path, mask_total)
        return noisy, meta
