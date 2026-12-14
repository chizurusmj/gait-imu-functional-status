"""Paths, input format and analysis constants.

Input (see README.md):

    <GAIT_DATA_DIR>/participants.csv                        one row per analysed participant
    <GAIT_DATA_DIR>/recordings/<id>/<trial>/<sensor>.csv    one file per trial and sensor

All outputs are written to GAIT_OUT_DIR.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("GAIT_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("GAIT_OUT_DIR", ROOT / "outputs"))

PARTICIPANTS_CSV = DATA_DIR / "participants.csv"
RECORDINGS_DIR = DATA_DIR / "recordings"
WINDOW_DIR = OUT_DIR / "windows"
WALKING_CSV = OUT_DIR / "walking.csv"
FEATURE_DIR = OUT_DIR / "features"
STATS_DIR = OUT_DIR / "stats"
CLF_DIR = OUT_DIR / "classification"
FIG_DIR = OUT_DIR / "figures"

# ---------------------------------------------------------------- recordings
FS = 500.0                                                   # Hz
TRIALS = ["F1", "F2", "N1", "N2"]                            # two fast and two usual-speed trials
SENSORS = ["waist", "left", "right"]                         # waist, left foot, right foot
AXES = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
CHANNELS = AXES + ["acc_norm", "gyro_norm"]

# ---------------------------------------------------------------- analysis windows
WINDOWS = ["head", "mid", "tail", "full"]                    # head is the primary window
WINDOW_SAMPLES = 3000                                        # 6 s
SENSOR_SETS = {"waist": [0], "left": [1], "right": [2], "rl": [1, 2], "wrl": [0, 1, 2]}
CONDITIONS = {"all": [0, 1, 2, 3], "F": [0, 1], "N": [2, 3]}  # indices into TRIALS

# movement component of each channel (sensor frames: feet x forward, y left, z up;
# waist x up, y left, z backward); used only to label the figures
COMPONENTS = {
    "feet": {"acc_x": "Forward–Backward", "acc_z": "Up–Down", "gyr_y": "Forward Rotation",
             "acc_y": "Side-to-Side", "gyr_x": "Sideways Tilt", "gyr_z": "Turning",
             "acc_norm": "Total Acceleration", "gyro_norm": "Total Rotation"},
    "waist": {"acc_z": "Forward–Backward", "acc_x": "Up–Down", "gyr_y": "Forward Rotation",
              "acc_y": "Side-to-Side", "gyr_z": "Sideways Tilt", "gyr_x": "Turning",
              "acc_norm": "Total Acceleration", "gyro_norm": "Total Rotation"},
}
