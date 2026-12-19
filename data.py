"""Data loading. Synthetic data is for testing the code ONLY. It is not a scientific result."""
import numpy as np


def make_synthetic(n_subjects=12, n_epochs=60, n_channels=8, sfreq=250, seconds=4, seed=0):
    """Fake EEG: noise + 10 Hz rhythm, with a weak 35 Hz bump in the 'pain' class (label 1)."""
    rng = np.random.default_rng(seed)
    t = np.arange(sfreq * seconds) / sfreq
    subjects = []
    for _ in range(n_subjects):
        gain = rng.uniform(0.7, 1.5, size=(n_channels, 1))  # subject-specific scaling
        X, y = [], []
        for i in range(n_epochs):
            label = (i // 6) % 2  # blocks of 6 epochs, like a real session
            sig = rng.normal(0, 1, (n_channels, t.size)) * gain
            sig += np.sin(2 * np.pi * 10 * t) * rng.uniform(0.5, 1.5)
            if label:
                sig += 0.4 * np.sin(2 * np.pi * 35 * t)
            X.append(sig)
            y.append(label)
        subjects.append((np.array(X), np.array(y)))
    return subjects, sfreq


def load_real(data_dir):
    """TODO: fill this in for the real dataset.

    Return (subjects, sfreq) where subjects is a list of (X, y) per participant:
      X: (n_epochs, n_channels, n_times)   y: (n_epochs,) with 1 = painful thermal, 0 = aversive sound
    The paper describing the public dataset reports preprocessed arrays of shape
    (500, 64, 1000) per participant at 250 Hz (4-second epochs). Check the actual files
    and adapt this function to their format (BIDS / .npy / .fif).
    """
    raise NotImplementedError("Write the loader for the real dataset files in data.py")


def load_eegbci(n_subjects=10, runs=(4, 8, 12)):
    """PRACTICE data: PhysioNet motor-imagery EEG (left vs right fist imagery), via MNE.

    Not pain data. Use it to practice the pipeline on real EEG while waiting for the pain dataset.
    Downloads roughly 10 MB per subject the first time, then reuses the local copy.
    """
    import mne
    from mne.datasets import eegbci

    mne.set_log_level("ERROR")
    subjects, sfreq = [], None
    for subj in range(1, n_subjects + 1):
        paths = eegbci.load_data(subj, list(runs))
        raw = mne.concatenate_raws([mne.io.read_raw_edf(p, preload=True) for p in paths])
        eegbci.standardize(raw)
        raw.filter(1.0, 45.0)
        events, event_id = mne.events_from_annotations(raw)
        keep = {k: v for k, v in event_id.items() if k in ("T1", "T2")}
        epochs = mne.Epochs(raw, events, keep, tmin=0.0, tmax=4.0 - 1 / raw.info["sfreq"],
                            baseline=None, preload=True)
        X = epochs.get_data()                      # (n_epochs, n_channels, n_times)
        y = (epochs.events[:, 2] == keep["T2"]).astype(int)
        subjects.append((X, y))
        sfreq = raw.info["sfreq"]
    return subjects, sfreq


def load_dataset(data_dir=None):
    if data_dir is None:
        return make_synthetic()
    if data_dir == "eegbci":
        return load_eegbci()
    return load_real(data_dir)
