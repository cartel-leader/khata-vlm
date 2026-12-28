"""Turns image patches from the vision encoder into tokens the language model can read."""
from torch import nn


def pixel_shuffle(x, r):
    """Merge every r x r square of neighbouring patches into one longer vector.

    (batch, patches, dim) -> (batch, patches / r^2, dim * r^2). Nothing is thrown away: with r = 2,
    1024 patches of 768 numbers become 256 tokens of 3072 numbers.
    """
    b, n, d = x.shape
    side = int(n ** 0.5)
    x = x.view(b, side // r, r, side // r, r, d)       # split rows and columns into groups of r
    x = x.permute(0, 1, 3, 2, 4, 5)                    # put the r x r patches of a square together
    return x.reshape(b, (side // r) ** 2, d * r * r)


class Connector(nn.Module):
    def __init__(self, vision_dim, lm_dim, r=2):
        super().__init__()
        self.r = r
        self.proj = nn.Linear(vision_dim * r * r, lm_dim, bias=False)

    def forward(self, patches):
        return self.proj(pixel_shuffle(patches, self.r))
