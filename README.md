# Closed-Loop Stimulation Trigger Simulation

**Status: in progress.**

## Goal
Simulate the decision step of a closed-loop neuromodulation system: stream recorded EEG through a
pain classifier window by window and decide "stimulate" or "do not stimulate." Measure how often it
triggers when it should, how often it triggers when it shouldn't, and how fast each decision is.

## Plan
- [x] Starter simulation with a debounce rule (k consecutive positive windows)
- [ ] Connect the real dataset loader (shared with the classification project)
- [ ] Sweep threshold and k, plot the hit rate vs. false-trigger rate trade-off
- [ ] Note limits: recorded data, healthy participants, compute latency only (not real hardware)

## Run
```
pip install -r requirements.txt
python closed_loop_sim.py                 # synthetic data, tests the code only
python closed_loop_sim.py --data-dir PATH # real data, after data.py is done
```
Synthetic-data output is not a scientific result. This is a software simulation, not a medical device.
