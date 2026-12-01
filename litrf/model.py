import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class LiteRFNet(nn.Module):
    """Small CNN (~0.3M params) for UAV identification from a 1xSxS spectrogram.

    Global average pooling makes the classifier head independent of where in
    the frequency axis a pattern appears, which pairs with the frequency-shift
    augmentation and row normalisation in `transforms.py`.
    """

    def __init__(self, n_classes, width=(16, 32, 64, 128)):
        super().__init__()
        layers, cin = [], 1
        for w in width:
            layers.append(_block(cin, w))
            cin = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(cin, n_classes))

    def forward(self, x):
        return self.head(self.features(x))
