"""Adapters for the NASA Exoplanet Archive and Kepler pipeline photometry."""

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from transitscope.domain import Ephemeris, Photometry

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
COLUMNS = (
    "kepid,kepoi_name,kepler_name,koi_disposition,koi_period,koi_duration,koi_time0bk"
)
LABELS = {"CONFIRMED": 1, "FALSE POSITIVE": 0}


@dataclass(frozen=True)
class CatalogSignal:
    kic: int
    koi: str
    name: str
    disposition: str
    ephemeris: Ephemeris


def catalog_csv(kic: int | None = None) -> str:
    query = f"SELECT {COLUMNS} FROM cumulative"
    if kic is not None:
        query += f" WHERE kepid = {int(kic)}"
    query += " ORDER BY kepid,kepoi_name"
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get(TAP, params={"query": query, "format": "csv"}, timeout=(10, 90))
        response.raise_for_status()
        return response.text


def read_catalog(csv_text: str) -> list[CatalogSignal]:
    table = pd.read_csv(StringIO(csv_text))
    if missing := set(COLUMNS.split(",")) - set(table.columns):
        raise ValueError(f"Catalog missing required columns: {', '.join(sorted(missing))}")
    signals = []
    for row in table.drop_duplicates("kepoi_name").itertuples(index=False):
        try:
            ephemeris = Ephemeris(row.koi_period, row.koi_duration / 24, row.koi_time0bk)
            kic = int(row.kepid)
        except (TypeError, ValueError):
            continue
        name = str(row.kepler_name) if pd.notna(row.kepler_name) else row.kepoi_name
        signals.append(CatalogSignal(kic, row.kepoi_name, name, row.koi_disposition, ephemeris))
    return signals


def mast_observations(kic: int):
    from astroquery.mast import Observations

    return Observations.query_criteria(
        obs_collection="Kepler", target_name=str(int(kic)), dataproduct_type="timeseries"
    )


def download_kepler(kic: int, cache_dir: Path) -> Photometry:
    import lightkurve as lk

    cache_dir.mkdir(parents=True, exist_ok=True)
    matches = lk.search_lightcurve(f"KIC {int(kic)}", mission="Kepler", author="Kepler",
                                   exptime="long")
    if not len(matches):
        raise ValueError(f"No Kepler long-cadence products were found for KIC {kic}.")
    curves = matches.download_all(
        download_dir=str(cache_dir), quality_bitmask="default", flux_column="pdcsap_flux"
    )
    parts = []
    for curve in curves or []:
        if curve is None:
            continue
        if int(curve.meta.get("KEPLERID", -1)) != kic:
            raise ValueError(f"MAST returned photometry for a different target than KIC {kic}.")
        parts.append((curve.time.tdb.jd - 2454833.0, curve.flux.value,
                      curve.flux_err.value, np.full(len(curve), int(curve.quarter))))
    if not parts or len(parts) != len(matches):
        raise ValueError(f"Could not download all {len(matches)} Kepler products for KIC {kic}.")
    time, flux, error, quarter = (np.concatenate(items) for items in zip(*parts, strict=True))
    return Photometry(time, flux, error, quarter, "MAST / Kepler PDCSAP long cadence")
