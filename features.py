"""Band-power features for EEG epochs."""
import numpy as np
from scipy.signal import welch

# Upper limit stays below 60 Hz to avoid line noise (the public dataset is notch-filtered at 60 Hz).
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}


def band_power(epochs, sfreq):
    """epochs: array (n_epochs, n_channels, n_times) -> (n_epochs, n_channels * n_bands).

    Returns log10 of the mean power in each band, per channel.
    """
    freqs, psd = welch(epochs, fs=sfreq, nperseg=min(epochs.shape[-1], int(sfreq * 2)), axis=-1)
    feats = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        feats.append(np.log10(psd[..., mask].mean(axis=-1) + 1e-12))
    # feats: list of (n_epochs, n_channels) -> (n_epochs, n_channels * n_bands)
    return np.concatenate(feats, axis=1)
