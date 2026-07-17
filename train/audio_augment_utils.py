"""Shared raw-waveform augmentation primitives used by
augment_respiratory.py and augment_cardiac.py."""
import numpy as np


def add_noise_at_snr(y, snr_db, rng):
    sig_power = np.mean(y ** 2) + 1e-12
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = rng.normal(0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
    return y + noise


def apply_gain(y, gain_db_range, rng):
    """Random amplitude/volume scaling -- real stethoscope recordings vary a
    lot in contact pressure and mic gain across devices, so this simulates
    that instead of only ever training on the recorded loudness level."""
    gain_db = rng.uniform(*gain_db_range)
    y_scaled = y * (10 ** (gain_db / 20))
    return np.clip(y_scaled, -1.0, 1.0).astype(np.float32)
