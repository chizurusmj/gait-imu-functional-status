"""Small convolutional and recurrent networks for windowed sensor signals."""
import inspect
import random

import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AttentionPool(nn.Module):
    """Additive attention over time."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h):                       # h: (batch, time, dim)
        return (torch.softmax(self.score(h), dim=1) * h).sum(dim=1)


class CNN1D(nn.Module):
    """Three one-dimensional convolutions followed by attention pooling."""

    def __init__(self, channels, n_class=2, width=16, dropout=0.5):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, width, 7, stride=2, padding=3),
            nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout * 0.4),
            nn.Conv1d(width, width * 2, 5, stride=2, padding=2),
            nn.BatchNorm1d(width * 2), nn.GELU(), nn.Dropout(dropout * 0.4),
            nn.Conv1d(width * 2, width * 2, 3, padding=1),
            nn.BatchNorm1d(width * 2), nn.GELU())
        self.pool = AttentionPool(width * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 2, n_class))

    def forward(self, x):
        return self.head(self.pool(self.body(x).transpose(1, 2)))


class BiLSTM(nn.Module):
    """A strided convolutional front end, one bidirectional LSTM layer and attention pooling."""

    def __init__(self, channels, n_class=2, hidden=24, dropout=0.5):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv1d(channels, 16, 7, stride=4, padding=3), nn.BatchNorm1d(16), nn.GELU())
        self.rnn = nn.LSTM(16, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = AttentionPool(hidden * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, n_class))

    def forward(self, x):
        out, _ = self.rnn(self.pre(x).transpose(1, 2))
        return self.head(self.pool(out))


MODELS = {"cnn": CNN1D, "bilstm": BiLSTM}


def build(name, channels, hp):
    """Instantiate a model with the hyperparameters its constructor accepts."""
    accepted = set(inspect.signature(MODELS[name].__init__).parameters) - {"self", "channels"}
    return MODELS[name](channels, **{k: v for k, v in hp.items() if k in accepted}).to(DEVICE)


def window_probs(model, X, batch=512):
    """Probability of abnormal function for every window."""
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            chunk = torch.tensor(X[i:i + batch], device=DEVICE)
            out.append(torch.softmax(model(chunk), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def seed_everything(seed=0, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
