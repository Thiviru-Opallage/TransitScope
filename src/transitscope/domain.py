from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Ephemeris:
    period: float
    duration: float
    epoch: float

    def __post_init__(self):
        values = (self.period, self.duration, self.epoch)
        if not np.all(np.isfinite(values)) or not 0 < self.duration < self.period:
            raise ValueError("Provide finite day values with 0 < duration < period.")

    def phase_days(self, time: np.ndarray) -> np.ndarray:
        return (time - self.epoch + self.period / 2) % self.period - self.period / 2


@dataclass(frozen=True)
class Photometry:
    time: np.ndarray
    flux: np.ndarray
    error: np.ndarray
    quarter: np.ndarray
    source: str


@dataclass(frozen=True)
class Processed:
    time: np.ndarray
    flux: np.ndarray
    error: np.ndarray


@dataclass(frozen=True)
class View:
    centers: np.ndarray
    flux: np.ndarray
    counts: np.ndarray

    @property
    def channels(self) -> np.ndarray:
        observed = self.counts > 0
        return np.stack((np.where(observed, self.flux, 0), observed)).astype(np.float32)
