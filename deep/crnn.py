"""Small CRNN (CNN + BiLSTM) trained with CTC loss on rectified plates."""

import cv2
import numpy as np
import torch
from torch import nn

from utils.image_io import to_gray


def _block(cin, cout, pool):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class CRNN(nn.Module):
    """Input 1 x 32 x 128, output T=32 steps of class log-probabilities
    (index 0 is the CTC blank)."""

    def __init__(self, n_classes: int, hidden: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            _block(1, 64, (2, 2)),  # 16 x 64
            _block(64, 128, (2, 2)),  # 8 x 32
            _block(128, 256, (2, 1)),  # 4 x 32
            _block(256, 256, (2, 1)),  # 2 x 32
            nn.AdaptiveAvgPool2d((1, None)),  # 1 x 32
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2).permute(2, 0, 1)  # T x B x 256
        out, _ = self.rnn(f)
        return self.head(out).log_softmax(2)


def to_tensor(plate: np.ndarray, height: int, width: int) -> torch.Tensor:
    gray = cv2.resize(to_gray(plate), (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(gray).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0)


def encode(text: str, charset: str) -> list[int]:
    return [charset.index(c) + 1 for c in text]


def greedy_decode(log_probs: torch.Tensor, charset: str) -> list[tuple[str, float]]:
    """Best path decoding: argmax per step, merge repeats, drop blanks."""
    probs, idx = log_probs.exp().max(2)  # T x B
    results = []
    for b in range(idx.shape[1]):
        chars, confs, prev = [], [], 0
        for t in range(idx.shape[0]):
            k = int(idx[t, b])
            if k != 0 and k != prev:
                chars.append(charset[k - 1])
                confs.append(float(probs[t, b]))
            prev = k
        results.append(("".join(chars), float(np.mean(confs)) if confs else 0.0))
    return results
