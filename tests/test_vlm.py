import torch

from khata.model.connector import pixel_shuffle


def test_pixel_shuffle_keeps_neighbours_together():
    # A 4 x 4 grid of patches numbered 0..15. The first output token must hold the top-left square.
    x = torch.arange(16.0).view(1, 16, 1)
    out = pixel_shuffle(x, 2)
    assert out.shape == (1, 4, 4)
    assert out[0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
