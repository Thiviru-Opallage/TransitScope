"""Gap-aware detrending and fixed-grid representations of folded transits."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import binned_statistic

from transitscope.domain import Ephemeris, Photometry, Processed, View

GLOBAL_BINS = 201
LOCAL_BINS = 81
PREPROCESS_VERSION = 1


def detrend(raw: Photometry, ephemeris: Ephemeris | None = None) -> Processed:
    clean = np.isfinite(raw.time) & np.isfinite(raw.flux)
    pieces = []
    for quarter in np.unique(raw.quarter[clean]):
        selected = np.flatnonzero(clean & (raw.quarter == quarter))
        selected = selected[np.argsort(raw.time[selected], kind="stable")]
        _, unique = np.unique(raw.time[selected], return_index=True)
        selected = selected[unique]
        time = raw.time[selected]
        cuts = np.flatnonzero(np.diff(time) > 0.75) + 1
        for part in np.split(selected, cuts):
            if len(part) < 9:
                continue
            time, flux, error = raw.time[part], raw.flux[part], raw.error[part]
            baseline = np.median(flux)
            if baseline <= 0:
                continue
            flux = flux / baseline
            anchors = np.ones(len(time), dtype=bool)
            if ephemeris is not None:
                anchors = np.abs(ephemeris.phase_days(time)) > 0.65 * ephemeris.duration
            if anchors.sum() < 5:
                continue
            anchor_time, anchor_flux = time[anchors], flux[anchors]
            cadence = np.median(np.diff(time))
            span = max(2.0, 8 * ephemeris.duration) if ephemeris else 2.0
            window = min(max(3, int(span / cadence) // 2 * 2 + 1),
                         ((len(anchor_flux) - 1) // 2) * 2 + 1)
            trend = np.interp(time, anchor_time, median_filter(anchor_flux, window, mode="nearest"))
            valid_trend = np.isfinite(trend) & (trend > 0)
            relative = np.divide(flux, trend, out=np.full_like(flux, np.nan), where=valid_trend)
            center = np.nanmedian(relative)
            sigma = max(1e-7, 1.4826 * np.nanmedian(np.abs(relative - center)))
            keep = np.isfinite(relative) & (relative < center + 7 * sigma)
            pieces.append((time[keep], relative[keep], error[keep] / (baseline * trend[keep])))
    if not pieces:
        raise ValueError("Too few usable photometry segments.")
    time, flux, error = (np.concatenate(values) for values in zip(*pieces, strict=True))
    time, deduplicated = np.unique(time, return_index=True)
    if len(time) < 30:
        raise ValueError("At least 30 valid cadences are required.")
    return Processed(time, flux[deduplicated], error[deduplicated])


def fold_views(curve: Processed, ephemeris: Ephemeris) -> tuple[View, View]:
    phase = ephemeris.phase_days(curve.time)
    in_transit = np.abs(phase) <= ephemeris.duration / 2
    if in_transit.sum() < 3 or (~in_transit).sum() < 10:
        raise ValueError("The ephemeris has insufficient in-transit or baseline coverage.")
    baseline = np.median(curve.flux[~in_transit])
    relative = (curve.flux / baseline - 1) * 1000
    local_half = min(ephemeris.period / 2, 2.5 * ephemeris.duration)
    views = []
    for bins, half, unit in (
        (GLOBAL_BINS, ephemeris.period / 2, ephemeris.period),
        (LOCAL_BINS, local_half, ephemeris.duration),
    ):
        edges = np.linspace(-half, half, bins + 1)
        medians = binned_statistic(phase, relative, statistic="median", bins=edges).statistic
        counts = np.histogram(phase, edges)[0]
        views.append(View((edges[:-1] + edges[1:]) / (2 * unit), medians, counts))
    return views[0], views[1]
