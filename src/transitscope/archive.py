"""Adapters for the NASA Exoplanet Archive and Kepler pipeline photometry."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from transitscope.domain import Ephemeris, Photometry

TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
MAST_MIRROR = "https://stpubdata.s3.amazonaws.com"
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
        obs_collection="Kepler", target_name=f"kplr{int(kic):09d}",
        dataproduct_type="timeseries"
    )


def _mirror_products(kic: int, cache_dir: Path):
    import lightkurve as lk

    kic_text = f"{int(kic):09d}"
    prefix = f"kepler/public/lightcurves/{kic_text[:4]}/{kic_text}/"
    products = []
    params = {"list-type": "2", "prefix": prefix}
    while True:
        listing = requests.get(MAST_MIRROR, params=params, timeout=(8, 25))
        listing.raise_for_status()
        root = ElementTree.fromstring(listing.content)
        for item in root.findall("{*}Contents"):
            key = item.findtext("{*}Key")
            if key and key.startswith(prefix) and key.endswith("_llc.fits"):
                products.append((key, int(item.findtext("{*}Size"))))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token
    if not products:
        raise ValueError(f"No Kepler long-cadence products were found for KIC {kic}.")
    target_dir = cache_dir / "mirror" / kic_text
    target_dir.mkdir(parents=True, exist_ok=True)

    def download(product):
        key, size = product
        path = target_dir / Path(key).name
        if path.is_file() and path.stat().st_size == size:
            return path
        response = requests.get(f"{MAST_MIRROR}/{key}", timeout=(8, 40))
        response.raise_for_status()
        if len(response.content) != size:
            raise OSError(f"Incomplete MAST mirror response for {path.name}.")
        temporary = None
        try:
            with NamedTemporaryFile(dir=target_dir, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(response.content)
            temporary.replace(path)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
        return path

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, products))
    return [lk.read(path, quality_bitmask="default", flux_column="pdcsap_flux") for path in files]


def _portal_products(kic: int, cache_dir: Path):
    import lightkurve as lk

    matches = lk.search_lightcurve(f"KIC {int(kic)}", mission="Kepler", author="Kepler",
                                   exptime="long")
    if not len(matches):
        raise ValueError(f"No Kepler long-cadence products were found for KIC {kic}.")
    curves = matches.download_all(
        download_dir=str(cache_dir), quality_bitmask="default", flux_column="pdcsap_flux"
    )
    if curves is None or len(curves) != len(matches):
        raise ValueError(f"Could not download all {len(matches)} Kepler products for KIC {kic}.")
    return curves


def _numeric(values) -> np.ndarray:
    data = np.asarray(getattr(values, "unmasked", values))
    return np.where(getattr(values, "mask", False), np.nan, data)


def download_kepler(kic: int, cache_dir: Path, transport: str = "portal") -> Photometry:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if transport == "portal":
        curves = _portal_products(kic, cache_dir)
    elif transport == "mirror":
        curves = _mirror_products(kic, cache_dir)
    else:
        raise ValueError("Choose the portal or mirror transport.")
    parts = []
    for curve in curves:
        if curve is None:
            raise ValueError(f"A Kepler product could not be read for KIC {kic}.")
        if int(curve.meta.get("KEPLERID", -1)) != kic:
            raise ValueError(f"MAST returned photometry for a different target than KIC {kic}.")
        parts.append((_numeric(curve.time.tdb.jd) - 2454833.0, _numeric(curve.flux.value),
                      _numeric(curve.flux_err.value), np.full(len(curve), int(curve.quarter))))
    if not parts:
        raise ValueError(f"No photometry could be read for KIC {kic}.")
    time, flux, error, quarter = (np.concatenate(items) for items in zip(*parts, strict=True))
    return Photometry(time, flux, error, quarter, "MAST / Kepler PDCSAP long cadence")
