import torch.nn as nn

from .blocks import DoubleConv, Down, OutConv, Up


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, n_layers=3, n_filters=64, bilinear=False):
        super().__init__()
        self.inc = DoubleConv(n_channels, n_filters)
        self.downs = nn.ModuleList(
            [Down(n_filters * 2**i, n_filters * 2 ** (i + 1)) for i in range(n_layers)]
        )
        self.ups = nn.ModuleList(
            [
                Up(
                    n_filters * 2 ** (n_layers - i),
                    n_filters * 2 ** (n_layers - i - 1),
                    bilinear,
                )
                for i in range(n_layers)
            ]
        )
        self.outc = OutConv(n_filters, n_classes)

    def forward(self, x):
        skip_connections = []
        x = self.inc(x)
        skip_connections.append(x)

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)

        for idx, up in enumerate(self.ups):
            x = up(x, skip_connections[-(idx + 2)])

        return self.outc(x)
