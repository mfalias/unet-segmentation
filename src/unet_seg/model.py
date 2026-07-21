"""2D U-Net for single-channel FLAIR abnormality segmentation.

Follows Ronneberger et al. (2015) with two deliberate departures, both standard
in modern re-implementations:

* **Padded convolutions.** The original crops the encoder feature map before
  concatenating, because unpadded 3x3 convs shrink the map by 2px per conv. We
  pad instead, so output resolution equals input resolution and the mask needs
  no resizing to be comparable to the prediction.
* **Batch norm.** Not in the 2015 paper (it predates common use here) but it
  makes the net trainable at sensible learning rates without careful init.

The net emits **logits**, not probabilities — one channel, no final activation.
Sigmoid belongs in the loss (`BCEWithLogitsLoss` is numerically stable in a way
that `sigmoid` then `BCELoss` is not) and in the metric threshold, not here.
"""

from __future__ import annotations

import torch
from torch import nn

# Probability above which a pixel is called foreground. Lives here because it is
# part of how this model's output becomes a decision, not a property of any one
# caller. The validation metric and the inference service both read it from
# here, so a served mask is produced by the same rule the reported Dice was
# computed under -- if these two ever drifted apart, the number in the README
# would silently stop describing what the service does.
MASK_THRESHOLD = 0.5


class DoubleConv(nn.Module):
    """(conv 3x3 -> BN -> ReLU) x 2 — the repeating unit of both paths."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # bias=False: the BatchNorm immediately after has its own shift, so a
            # conv bias would be a redundant parameter.
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net with a configurable width and depth.

    Args:
        in_channels: input channels. 1 for FLAIR-only, which is what the loader
            produces.
        out_channels: output channels. 1 for binary segmentation — a single
            logit map, thresholded at 0 (equivalently, probability 0.5).
        base_width: channels after the first block. Each level doubles it, so
            `base_width=64` is the paper's model (~31M params) and `base_width=32`
            is a quarter the size (~7.8M) and trains noticeably faster. Kept
            configurable so the debug subset can run a small net.
        depth: number of downsampling steps. The input's height and width must
            each be divisible by `2 ** depth`.

    Shape: (N, in_channels, H, W) -> (N, out_channels, H, W).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_width: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if base_width < 1:
            raise ValueError(f"base_width must be >= 1, got {base_width}")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        self.depth = depth

        # Encoder: widths base, 2*base, 4*base, ... one DoubleConv per level.
        widths = [base_width * 2**i for i in range(depth)]
        self.encoders = nn.ModuleList()
        channels = in_channels
        for width in widths:
            self.encoders.append(DoubleConv(channels, width))
            channels = width

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(widths[-1], widths[-1] * 2)

        # Decoder: mirror of the encoder. Each level upsamples, concatenates the
        # skip connection from the matching encoder level, then convolves. The
        # DoubleConv takes 2*width because of that concatenation.
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        channels = widths[-1] * 2
        for width in reversed(widths):
            self.upsamples.append(
                nn.ConvTranspose2d(channels, width, kernel_size=2, stride=2)
            )
            self.decoders.append(DoubleConv(width * 2, width))
            channels = width

        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"expected (N, C, H, W), got shape {tuple(x.shape)}")
        divisor = 2**self.depth
        height, width = x.shape[-2:]
        if height % divisor or width % divisor:
            # Caught here rather than as a confusing concat-time size mismatch
            # several layers deeper.
            raise ValueError(
                f"input H and W must each be divisible by {divisor} for depth="
                f"{self.depth}, got {height}x{width}"
            )

        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for upsample, decoder, skip in zip(
            self.upsamples, self.decoders, reversed(skips)
        ):
            x = upsample(x)
            x = torch.cat([skip, x], dim=1)
            x = decoder(x)

        return self.head(x)
