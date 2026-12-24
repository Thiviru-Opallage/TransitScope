"""Dual-branch vetting model, restricted checkpoint loading and attribution."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn

from transitscope.preprocess import GLOBAL_BINS, LOCAL_BINS, PREPROCESS_VERSION


class TransitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_branch = self._branch(7)
        self.local_branch = self._branch(5)
        self.classifier = nn.Sequential(nn.Linear(256, 48), nn.GELU(), nn.Dropout(0.2),
                                        nn.Linear(48, 1))

    @staticmethod
    def _branch(kernel: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv1d(2, 16, kernel, padding=kernel // 2), nn.GroupNorm(4, 16), nn.GELU(),
            nn.MaxPool1d(2), nn.Conv1d(16, 32, 5, padding=2), nn.GroupNorm(8, 32),
            nn.GELU(), nn.MaxPool1d(2), nn.AdaptiveAvgPool1d(4), nn.Flatten(),
        )

    def forward(self, global_view: torch.Tensor, local_view: torch.Tensor) -> torch.Tensor:
        features = torch.cat((self.global_branch(global_view), self.local_branch(local_view)), dim=1)
        return self.classifier(features).squeeze(1)


def encode(views: np.ndarray) -> torch.Tensor:
    """Compress large depth scales while preserving zero and flux sign."""
    output = views.copy()
    output[..., 0, :] = np.arcsinh(output[..., 0, :])
    return torch.from_numpy(output.astype(np.float32))


def load_checkpoint(path: Path) -> tuple[TransitNet, dict]:
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if (checkpoint["preprocess_version"] != PREPROCESS_VERSION
            or checkpoint["bins"] != [GLOBAL_BINS, LOCAL_BINS]):
        raise ValueError("Checkpoint uses an incompatible representation.")
    model = TransitNet()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def classify(model, checkpoint, global_view, local_view) -> tuple[float, float]:
    with torch.inference_mode():
        logit = model(encode(global_view[None]), encode(local_view[None])).item()
    probability = expit(checkpoint["slope"] * logit + checkpoint["intercept"])
    return float(probability), float(checkpoint["threshold"])


def integrated_gradients(model: TransitNet, global_view: np.ndarray, local_view: np.ndarray,
                         steps: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Attribute the raw logit to flux, holding observation masks constant."""
    if steps < 2:
        raise ValueError("At least two integration steps are required.")
    inputs = [encode(view[None]) for view in (global_view, local_view)]
    alphas = torch.linspace(0, 1, steps + 1).reshape(-1, 1, 1)
    paths = []
    baselines = [item.clone() for item in inputs]
    for baseline, item in zip(baselines, inputs, strict=True):
        baseline[:, 0] = 0
        paths.append((baseline + alphas * (item - baseline)).requires_grad_())
    gradients = torch.autograd.grad(model(*paths).sum(), paths)
    results = []
    for baseline, item, gradient in zip(baselines, inputs, gradients, strict=True):
        average = torch.trapezoid(gradient, dx=1 / steps, dim=0)
        results.append(((item - baseline)[0, 0] * average[0]).detach().numpy())
    return results[0], results[1]
