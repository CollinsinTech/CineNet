
import torch
import torch.nn as nn


class DepthwiseBlock(nn.Module):
    """Lightweight depthwise-separable convolution block."""

    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=3,
                padding=1,
                groups=channels
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels, channels,
                kernel_size=3,
                padding=1,
                groups=channels
            ),
            nn.Conv2d(channels, channels, kernel_size=1)
        )

    def forward(self, x):
        return x + self.block(x) * 0.2


class CineNet(nn.Module):
    """
    CineNet v1:
    Lightweight residual neural image enhancement.
    """

    def __init__(self, channels=32, blocks=4):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.features = nn.Sequential(
            *[DepthwiseBlock(channels) for _ in range(blocks)]
        )

        self.head = nn.Conv2d(
            channels, 3,
            kernel_size=3,
            padding=1
        )

        # Start with identity image reconstruction.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        features = self.stem(x)
        features = self.features(features)

        correction = self.head(features)

        enhanced = torch.clamp(x + correction, 0.0, 1.0)

        return enhanced


if __name__ == "__main__":

    model = CineNet()

    test_image = torch.rand(1, 3, 256, 256)

    with torch.no_grad():
        output = model(test_image)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("CineNet v1 initialized successfully")
    print("Input shape:", test_image.shape)
    print("Output shape:", output.shape)
    print("Parameters:", f"{parameters:,}")
    print("Output range:",
          output.min().item(),
          output.max().item())
