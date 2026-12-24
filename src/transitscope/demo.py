"""Deterministic synthetic example for an offline, explicitly labeled walkthrough."""

import numpy as np

from transitscope.domain import Ephemeris, Photometry


def simulated_transit() -> tuple[Photometry, Ephemeris]:
    rng = np.random.default_rng(210)
    time = np.arange(120.0, 246.0, 0.0204336)
    time = time[(rng.random(len(time)) > 0.07) & ((time < 173) | (time > 177))]
    quarter = 1 + (time >= 207).astype(int)
    ephemeris = Ephemeris(3.5247, 0.145, 121.82)
    phase = np.abs(ephemeris.phase_days(time))
    shape = np.clip((ephemeris.duration / 2 - phase) / 0.021, 0, 1)
    flux = 1 - 0.0082 * shape + 0.00125 * np.sin(time * 0.81)
    flux += rng.normal(0, 0.00063, len(time))
    flux *= 1 + 0.006 * (quarter - 1)
    return Photometry(time, 17000 * flux, np.full(len(time), 10.71), quarter,
                      "Simulated photometry"), ephemeris
