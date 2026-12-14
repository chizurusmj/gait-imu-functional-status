"""Write a small synthetic dataset in the input format, so that the pipeline can be run without
study data. The signals are simple periodic patterns with noise; nothing computed from them has
any meaning.

Writes <GAIT_DATA_DIR>/participants.csv and <GAIT_DATA_DIR>/recordings/<id>/<trial>/<sensor>.csv

    python 00_example_data.py [--participants 60] [--seed 0]
"""
import argparse

import numpy as np
import pandas as pd

from gaitfs import config as cfg


def recording(rng, duration_s, stride_s, amplitude):
    """Three sensors of one walk: standing, walking for `duration_s`, standing."""
    rest_before, rest_after = rng.uniform(1.5, 3.0, 2)
    n = int((rest_before + duration_s + rest_after) * cfg.FS)
    t = np.arange(n) / cfg.FS
    walking = ((t >= rest_before) & (t < rest_before + duration_s)).astype(float)
    k = int(0.3 * cfg.FS)
    ramp = amplitude * np.convolve(walking, np.ones(k) / k, mode="same")
    phase = 2 * np.pi * (t - rest_before) / stride_s
    signals = {}
    for sensor, shift in (("waist", 0.0), ("left", 0.0), ("right", np.pi)):
        p = phase + shift + rng.uniform(-0.2, 0.2)
        if sensor == "waist":                                   # x up, y left, z backward
            acc = [250 * np.sin(2 * p), 80 * np.sin(p), 180 * np.sin(2 * p + 0.8)]
            gyr = [25 * np.sin(p), 15 * np.sin(2 * p), 20 * np.sin(p + 0.5)]
            gravity = np.array([1000.0, 0.0, 0.0])
        else:                                                   # x forward, y left, z up
            swing = np.exp(-((np.mod(p, 2 * np.pi) - 4.0) / 0.6) ** 2)      # one swing phase per stride
            acc = [1500 * swing * np.sin(3 * p) + 200 * np.sin(p), 150 * np.sin(p + 1), 900 * swing - 200 * np.sin(2 * p)]
            gyr = [60 * np.sin(p + 0.3), 800 * swing - 150 * np.sin(p), 50 * np.sin(2 * p)]
            gravity = np.array([0.0, 0.0, 1000.0])
        acc = np.stack(acc, axis=1) * ramp[:, None] + gravity + rng.normal(0, 5, (n, 3))
        gyr = np.stack(gyr, axis=1) * ramp[:, None] + rng.normal(0, 1, (n, 3))
        start = int(rng.integers(0, 2))                         # sensors start up to 1 ms apart
        signals[sensor] = pd.DataFrame(np.column_stack([start + 2.0 * np.arange(n), acc, gyr]).round(2),
                                       columns=["time_ms"] + cfg.AXES)
    return signals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participants", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    n = args.participants
    abnormal = np.zeros(n, int)
    abnormal[rng.choice(n, round(0.3 * n), replace=False)] = 1
    fall = np.zeros(n, int)
    fall[rng.choice(np.flatnonzero(abnormal), max(3, round(0.25 * abnormal.sum())), replace=False)] = 1
    female = (rng.random(n) < 0.6).astype(int)
    tests = ["Balance", "TUG+Balance", "TUG", "CS30", "TUG+CS30+Balance"]
    participants = pd.DataFrame({
        "id": [f"S{i + 1:03d}" for i in range(n)],
        "abnormal": abnormal, "fall_injury": fall,
        "age": np.clip(rng.normal(70 + 6 * abnormal, 7), 55, 93).round(),
        "female": female,
        "height_cm": rng.normal(166 - 10 * female, 6).round(1),
        "weight_kg": rng.normal(60 - 8 * female + 4 * abnormal, 8).round(1),
        "cs30": rng.normal(24 - 6 * abnormal, 4).round(),
        "tug_s": rng.normal(6.4 + 1.2 * abnormal, 0.8).round(2),
        "failed_tests": [rng.choice(tests, p=[0.7, 0.13, 0.1, 0.05, 0.02]) if a else "" for a in abnormal],
    })
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    participants.to_csv(cfg.PARTICIPANTS_CSV, index=False)

    for _, person in participants.iterrows():
        usual = rng.normal(9.6 + 1.0 * person.abnormal, 0.8)          # walking duration (s), usual speed
        stride = rng.normal(0.90 + 0.02 * person.abnormal, 0.05)       # stride period (s), usual speed
        for trial in cfg.TRIALS:
            fast = trial.startswith("F")
            duration = usual * (rng.uniform(0.72, 0.85) if fast else rng.uniform(0.95, 1.05))
            amplitude = (10 / duration) * rng.normal(1, 0.08)
            walk = recording(rng, duration, stride * (0.85 if fast else 1.0), amplitude)
            folder = cfg.RECORDINGS_DIR / person.id / trial
            folder.mkdir(parents=True, exist_ok=True)
            for sensor, frame in walk.items():
                frame.to_csv(folder / f"{sensor}.csv", index=False)
    print(f"wrote {n} synthetic participants to {cfg.DATA_DIR}")


if __name__ == "__main__":
    main()
