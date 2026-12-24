import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.utils.masked import Masked

from transitscope.archive import LABELS, download_kepler, read_catalog
from transitscope.dataset import build_dataset
from transitscope.demo import simulated_transit
from transitscope.domain import Ephemeris, Photometry
from transitscope.preprocess import GLOBAL_BINS, LOCAL_BINS, detrend, fold_views
from transitscope.search import search_transit


def test_archive_keeps_candidates_and_converts_duration_hours():
    data = (
        "kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_duration,koi_time0bk\n"
        "101,K00001.01,Kepler-1 b,CONFIRMED,2.4,3,123.5\n"
        "102,K00002.01,,CANDIDATE,3.1,4.8,120.2\n"
        "103,K00003.01,,FALSE POSITIVE,0,2,118\n"
    )
    planet, candidate = read_catalog(data)
    assert planet.ephemeris == Ephemeris(2.4, 0.125, 123.5)
    assert candidate.ephemeris.duration == pytest.approx(0.2)
    assert candidate.disposition not in LABELS


def test_fits_arrays_are_plain_numpy_after_cache_serialization(tmp_path, monkeypatch):
    class FitsCurve(SimpleNamespace):
        def __len__(self):
            return len(self.flux.value)

    time = Masked(np.array([2454834.0, 2454835.0]), mask=[False, False])
    flux = Masked(np.array([110.0, 120.0]), mask=[False, True])
    errors = Masked(np.array([0.5, 0.7]), mask=[True, False])
    curve = FitsCurve(
        meta={"KEPLERID": 12}, quarter=4,
        time=SimpleNamespace(tdb=SimpleNamespace(jd=time)),
        flux=SimpleNamespace(value=flux), flux_err=SimpleNamespace(value=errors),
    )
    monkeypatch.setattr("transitscope.archive._portal_products", lambda kic, cache: [curve])
    # Streamlit pickles archive results before serving them from its data cache.
    raw = pickle.loads(pickle.dumps(download_kepler(12, tmp_path)))
    assert all(type(values) is np.ndarray for values in (raw.time, raw.flux, raw.error))
    np.testing.assert_allclose(raw.time, [1.0, 2.0])
    np.testing.assert_allclose(raw.flux, [110.0, np.nan])
    np.testing.assert_allclose(raw.error, [np.nan, 0.7])


def test_detrending_preserves_dips_and_missing_cadences():
    raw, eph = simulated_transit()
    raw.flux[100] = np.nan
    raw.flux[101] *= 5
    series = detrend(raw, eph)
    assert np.all(np.diff(series.time) > 0)
    assert not np.isin(raw.time[100:102], series.time).any()
    assert not ((series.time > 173) & (series.time < 177)).any()
    in_transit = np.abs(eph.phase_days(series.time)) < 0.25 * eph.duration
    assert np.median(series.flux[in_transit]) < 0.995
    assert np.median(series.flux[~in_transit]) == pytest.approx(1, abs=0.001)


def test_fold_representation_preserves_observation_mask():
    raw, eph = simulated_transit()
    series = detrend(raw, eph)
    global_view, local = fold_views(series, eph)
    assert global_view.channels.shape == (2, GLOBAL_BINS)
    assert local.channels.shape == (2, LOCAL_BINS)
    assert global_view.centers[GLOBAL_BINS // 2] == pytest.approx(0)
    assert local.flux[LOCAL_BINS // 2] < -5
    assert np.array_equal(local.channels[1], local.counts > 0)
    assert np.isfinite(local.channels).all()


def test_detrending_short_series_fails_with_actionable_error():
    empty = np.array([])
    with pytest.raises(ValueError, match="Too few"):
        detrend(Photometry(empty, empty, empty, empty, "test"))


def test_blind_bls_recovers_injected_period_and_epoch():
    raw, eph = simulated_transit()
    result = search_transit(detrend(raw), min_period=2, max_period=6)
    assert result.ephemeris.period == pytest.approx(eph.period, abs=0.005)
    assert abs(eph.phase_days(np.asarray(result.ephemeris.epoch))) < 0.025
    assert result.events >= 25
    assert result.depth_ppt > 5


def test_dataset_shares_host_photometry_and_excludes_unresolved_labels(tmp_path, monkeypatch):
    raw, eph = simulated_transit()
    columns = "kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_duration,koi_time0bk\n"
    rows = [
        (101, "K00001.01", "CONFIRMED"),
        (101, "K00001.02", "FALSE POSITIVE"),
        (102, "K00002.01", "CANDIDATE"),
        (103, "K00003.01", "FALSE POSITIVE"),
    ]
    inputs = tmp_path / "snapshot.csv"
    inputs.write_text(columns + "".join(
        f"{kic},{koi},,{label},{eph.period},{eph.duration * 24},{eph.epoch}\n"
        for kic, koi, label in rows
    ), encoding="utf-8")
    called = []

    def photometry(kic, cache, transport):
        called.append(kic)
        if kic == 103:
            raise OSError("Fixture download failure")
        return raw

    monkeypatch.setattr("transitscope.dataset.download_kepler", photometry)
    output = tmp_path / "views.npz"
    manifest = build_dataset(inputs, output, tmp_path, None, 42, allow_failures=True)
    assert called == [101, 103]
    assert manifest["samples"] == 2
    assert manifest["failures"][0]["koi"] == "K00003.01"
    with np.load(output, allow_pickle=False) as dataset:
        assert dataset["labels"].tolist() == [1, 0]
        assert dataset["hosts"].tolist() == [101, 101]
        assert json.loads(dataset["manifest"].item()) == manifest
