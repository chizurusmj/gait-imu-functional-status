"""CNN and BiLSTM on short segments of the head-window signals (supplementary methods).

The usual-speed head windows of the waist or left-foot sensor are cut into non-overlapping
250- or 500-sample segments. Within each outer training fold, 20% of the participants form a
validation set (participant-disjoint). Each of the 16 hyperparameter settings is trained for up
to 40 epochs with early stopping on the participant-level validation loss; the setting and the
decision threshold with the highest validation macro-F1 are applied to the outer test fold.
Segment probabilities are averaged per participant.

Writes outputs/classification/results/deep_<model>_head_<sensor>_N_w<segment>.json

    python 08_classify_deep.py [--models cnn,bilstm] [--sensors waist,left] [--windows 250,500]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import itertools
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from gaitfs import classification as clf
from gaitfs import config as cfg
from gaitfs import deep

EPOCHS, PATIENCE, BATCH = 40, 8, 256
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
GRID = [dict(lr=lr, wd=wd, dropout=dr, smooth=sm, width=16, hidden=24)
        for lr, wd, dr, sm in itertools.product([1e-3, 3e-4], [0.01, 0.1], [0.5, 0.7], [0.0, 0.1])]


def load_segments(sensor_set, length):
    """Usual-speed head windows cut into segments -> (segments, channels, length), owner row."""
    bank = np.load(cfg.WINDOW_DIR / "bank_head.npy", mmap_mode="r")
    segments, owners = [], []
    for row in range(bank.shape[0]):
        for trial in cfg.CONDITIONS["N"]:
            block = np.concatenate([bank[row, s, trial] for s in cfg.SENSOR_SETS[sensor_set]], axis=0)
            for start in range(0, cfg.WINDOW_SAMPLES - length + 1, length):
                segments.append(block[:, start:start + length])
                owners.append(row)
    return np.stack(segments).astype(np.float32), np.asarray(owners)


def validation_split(train, y):
    """Hold out 20% of the training participants (stratified)."""
    fit, val = next(StratifiedKFold(5, shuffle=True, random_state=0).split(train, y[train]))
    return train[fit], train[val]


def participant_scores(probs, owners, participants):
    return np.array([probs[owners == p].mean() for p in participants])


def choose_threshold(scores, target):
    values = [float(f1_score(target, scores > t, average="macro", zero_division=0)) for t in THRESHOLDS]
    j = max(range(len(THRESHOLDS)), key=lambda j: (values[j], -abs(THRESHOLDS[j] - 0.5)))
    return THRESHOLDS[j], values[j]


def train_candidate(name, hp, x_fit, y_fit, x_val, owner_val, val_ids, y_val):
    deep.seed_everything(0)
    model = deep.build(name, x_fit.shape[1], hp)
    counts = np.bincount(y_fit, minlength=2)
    class_weights = counts.sum() / (2 * np.maximum(counts, 1))
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=deep.DEVICE),
                                          label_smoothing=hp["smooth"])
    optimiser = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)
    xt = torch.as_tensor(x_fit, device=deep.DEVICE)
    yt = torch.as_tensor(y_fit, dtype=torch.long, device=deep.DEVICE)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(xt), device=deep.DEVICE)
        for start in range(0, len(order), BATCH):
            ids = order[start:start + BATCH]
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xt[ids]), yt[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        schedule.step()
        model.eval()
        p = participant_scores(deep.window_probs(model, x_val), owner_val, val_ids)
        p_true = np.where(y_val == 1, p, 1 - p)
        val_loss = float(np.average(-np.log(np.clip(p_true, 1e-7, 1)), weights=class_weights[y_val]))
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = val_loss, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss, best_epoch


def run_one(model_name, sensor_set, length):
    name = f"deep_{model_name}_head_{sensor_set}_N_w{length}"
    if (clf.RESULTS / f"{name}.json").exists():
        return
    start = time.time()
    y = clf.labels()
    segments, owners = load_segments(sensor_set, length)
    predictions, folds = [], []
    for i, (train, test) in enumerate(clf.outer_folds(y)):
        fit, val = validation_split(train, y)
        fm, vm, tm = np.isin(owners, fit), np.isin(owners, val), np.isin(owners, test)
        sample = segments[fm]
        mean = sample.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        std = (sample.std(axis=(0, 2), keepdims=True, dtype=np.float64) + 1e-6).astype(np.float32)
        x_fit = ((segments[fm] - mean) / std).astype(np.float32)
        x_val = ((segments[vm] - mean) / std).astype(np.float32)
        best_key, best = (-np.inf, -np.inf), None
        for hp in GRID:
            model, val_loss, epoch = train_candidate(model_name, hp, x_fit, y[owners[fm]], x_val, owners[vm], val, y[val])
            threshold, f1 = choose_threshold(participant_scores(deep.window_probs(model, x_val), owners[vm], val), y[val])
            if (f1, -val_loss) > best_key:
                best_key, best = (f1, -val_loss), (model, hp, threshold, f1, epoch)
        model, hp, threshold, f1, epoch = best
        x_test = ((segments[tm] - mean) / std).astype(np.float32)
        score = participant_scores(deep.window_probs(model, x_test), owners[tm], test)
        predictions += clf.prediction_rows(y, test, (score > threshold).astype(int), score, i, threshold=threshold)
        folds.append({"outer": i, **hp, "threshold": threshold, "val_macro_f1": f1, "best_epoch": epoch})
        print(f"{name} fold {i + 1}/5", flush=True)
    clf.save_result(name, "deep", predictions, {"model": model_name, "bank": "head", "sensor": sensor_set,
                                                "condition": "N", "window": length, "folds": folds,
                                                "seconds": round(time.time() - start, 1)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="cnn,bilstm")
    parser.add_argument("--sensors", default="waist,left")
    parser.add_argument("--windows", default="250,500")
    args = parser.parse_args()
    for length in map(int, args.windows.split(",")):
        for sensor_set in args.sensors.split(","):
            for model_name in args.models.split(","):
                run_one(model_name, sensor_set, length)


if __name__ == "__main__":
    main()
