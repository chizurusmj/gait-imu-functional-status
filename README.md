# Gait measures and signal features from wearable IMUs in relation to functional-test status

Example code for the analyses in the paper *Wearable inertial sensor-derived gait measures and
signal features in relation to functional-test status and retrospective fall history*.

The study data are private. Prepare your own CSV files in the format below before running the scripts.

## Quick start

```
pip install -r requirements.txt
python 01_preprocess.py
python 02_features.py
python 03_group_comparisons.py
python 04_amplitude_speed.py
python 05_classify_features.py
python 06_classify_gait_measures.py
python 09_selected_features.py
```

Input and output folders default to `data/` and `outputs/` and can be changed with the
environment variables `GAIT_DATA_DIR` and `GAIT_OUT_DIR`.

## Input format

```
data/participants.csv
data/recordings/<id>/<trial>/<sensor>.csv
```

`participants.csv` lists the analysed participants, one row each:

| Column | Meaning |
|---|---|
| `id` | identifier, also the name of the recording folder |
| `abnormal` | 1 = at least one functional test not passed, 0 = healthy control |
| `fall_injury` | 1 = fall or injury reported for the previous year, 0 = none |
| `age`, `female` | covariates (`female`: 1 = woman, 0 = man) |
| `height_cm`, `weight_kg` | body size (sensitivity analyses) |

Each participant has four trials, `F1` and `F2` at fast and `N1` and `N2` at usual walking speed,
recorded with three sensors, `waist`, `left` (foot) and `right` (foot), at 500 Hz. Each
recording is a CSV file with the columns `time_ms`, `acc_x`, `acc_y`, `acc_z`, `gyr_x`, `gyr_y`
and `gyr_z`. For the foot sensors, x points forward, y left and z up. For the waist sensor,
x points up, y left and z backward.

## Pipeline

| Script | What it does | Output (in `outputs/`) |
|---|---|---|
| `01_preprocess.py` | alignment to a 2-ms grid, walking interval, gait measures (walking duration, stride period, stride count), 10-Hz low-pass filter, head/mid/tail/full windows | `walking.csv`, `windows/` |
| `02_features.py` | 24 feature extractors per participant, trial, sensor and channel | `features/` |
| `03_group_comparisons.py` | Mann-Whitney U, Cliff's delta and rank-based ANCOVA (age, sex) with BH-FDR; sensitivity analyses of the gait measures | `stats/` |
| `04_amplitude_speed.py` | correlation of the amplitude tests with walking speed | `stats/amplitude_speed_tests.csv` |
| `05_classify_features.py` | 120 nested cross-validated classifiers (RF, SVM, LightGBM) | `classification/results/` |
| `06_classify_gait_measures.py` | SVM on gait measures alone | `classification/results/` |
| `09_selected_features.py` | features selected by the waist-plus-feet classifiers | `classification/selected_features_wrl.csv` |

## Software versions

The analyses were run with Python 3.13 and the package versions in `requirements.txt`. The
low-pass filtered signals differ in the last float32 digit between SciPy versions; the paper's
windows were computed with NumPy 1.26.4, SciPy 1.13.1 and pandas 2.2.2.
