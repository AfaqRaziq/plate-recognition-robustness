import numpy as np
import pytest

torch = pytest.importorskip("torch")

from data.ccpd import CHARSET  # noqa: E402
from deep.crnn import CRNN, encode, greedy_decode, to_tensor  # noqa: E402


def test_crnn_output_shape():
    model = CRNN(len(CHARSET) + 1).eval()
    x = torch.stack([to_tensor(np.zeros((80, 240, 3), np.uint8), 32, 128)] * 2)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (32, 2, len(CHARSET) + 1)  # T x B x classes
    assert torch.allclose(out.exp().sum(2), torch.ones(32, 2), atol=1e-4)


def test_greedy_decode_merges_repeats_and_blanks():
    charset = "AB12"
    steps = [1, 1, 0, 1, 2, 0, 0, 3, 3, 4]  # A A _ A B _ _ 1 1 2
    log_probs = torch.full((len(steps), 1, len(charset) + 1), -10.0)
    for t, k in enumerate(steps):
        log_probs[t, 0, k] = 0.0
    ((text, conf),) = greedy_decode(log_probs, charset)
    assert text == "AAB12"
    assert conf > 0.99


def test_encode():
    assert encode("AB", CHARSET) == [1, 2]
