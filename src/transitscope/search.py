"""Classical search for periodic box-shaped decreases in relative flux."""

from dataclasses import dataclass

import numpy as np
from astropy.timeseries import BoxLeastSquares

from transitscope.domain import Ephemeris, Processed


@dataclass(frozen=True)
class SearchResult:
    ephemeris: Ephemeris
    depth_ppt: float
    depth_snr: float
    events: int
    periods: np.ndarray
    power: np.ndarray


def search_transit(curve: Processed, min_period: float = 0.5,
                   max_period: float = 50.0) -> SearchResult:
    baseline = np.ptp(curve.time)
    max_period = min(max_period, baseline / 2)
    if not 0 < min_period < max_period:
        raise ValueError("Observations do not cover the requested search interval.")
    durations = np.array([0.04, 0.08, 0.13, 0.20, 0.30])
    durations = durations[durations < min_period]
    if not len(durations):
        raise ValueError("Minimum period is too short for the duration grid.")
    valid_error = np.isfinite(curve.error) & (curve.error > 0)
    errors = None
    if valid_error.sum() >= len(curve.time) / 2:
        typical = np.median(curve.error[valid_error])
        errors = np.where(valid_error, np.maximum(curve.error, typical / 5), typical)
    model = BoxLeastSquares(curve.time, curve.flux, dy=errors)
    min_frequency, max_frequency = 1 / max_period, 1 / min_period
    natural_step = 3 * durations.min() / baseline**2
    trials = min(70_000, max(2, 1 + round((max_frequency - min_frequency) / natural_step)))
    periods = 1 / np.linspace(max_frequency, min_frequency, trials)
    result = model.power(periods, durations)
    for index in np.argsort(result.power)[::-1]:
        if not np.isfinite(result.power[index]) or result.depth[index] <= 0:
            continue
        ephemeris = Ephemeris(result.period[index], result.duration[index],
                              result.transit_time[index])
        masked = np.abs(ephemeris.phase_days(curve.time)) <= ephemeris.duration / 2
        epochs = np.rint((curve.time[masked] - ephemeris.epoch) / ephemeris.period)
        events = len(np.unique(epochs))
        if events >= 3:
            return SearchResult(ephemeris, 1000 * result.depth[index], result.depth_snr[index],
                                events, result.period, result.power)
    raise ValueError("No positive-depth BLS solution spans at least three observed events.")
