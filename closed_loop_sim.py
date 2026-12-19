"""Simulate a closed-loop 'stimulate / do not stimulate' decision on recorded EEG.

A classifier is trained on other participants, then one held-out participant's epochs are
streamed through it one window at a time, as if live. A stimulation trigger fires only after
`k` consecutive windows are classified as pain (a simple debounce).

Run on synthetic data (code test only):   python closed_loop_sim.py
"""
import argparse
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_dataset
from features import band_power


def simulate(model, X_stream, y_stream, sfreq, threshold=0.7, k=2):
    consecutive = 0
    triggers, latencies = [], []
    for epoch in X_stream:
        t0 = time.perf_counter()
        p_pain = model.predict_proba(band_power(epoch[None], sfreq))[0, 1]
        consecutive = consecutive + 1 if p_pain >= threshold else 0
        triggers.append(consecutive >= k)
        latencies.append((time.perf_counter() - t0) * 1000)  # compute time per window, ms
    triggers = np.array(triggers)
    pain = y_stream == 1
    return {
        "hit_rate": triggers[pain].mean(),            # triggered during pain windows
        "false_trigger_rate": triggers[~pain].mean(), # triggered during non-pain windows
        "median_latency_ms": float(np.median(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }


def main(data_dir=None, threshold=0.7, k=2):
    subjects, sfreq = load_dataset(data_dir)
    results = []
    for held_out in range(len(subjects)):
        train = [s for i, s in enumerate(subjects) if i != held_out]
        X_tr = np.vstack([band_power(X, sfreq) for X, _ in train])
        y_tr = np.concatenate([y for _, y in train])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
        X_te, y_te = subjects[held_out]
        results.append(simulate(model, X_te, y_te, sfreq, threshold, k))

    for key in results[0]:
        vals = [r[key] for r in results]
        print(f"{key}: {np.mean(vals):.3f} +/- {np.std(vals):.3f}")
    print(f"(threshold={threshold}, k={k} consecutive windows; each window is 4 s, "
          f"so the trigger needs at least {k * 4} s of data)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=None)
    p.add_argument("--threshold", type=float, default=0.7)
    p.add_argument("--k", type=int, default=2)
    a = p.parse_args()
    main(a.data_dir, a.threshold, a.k)
