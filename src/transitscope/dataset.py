"""Build a versioned two-view dataset from a frozen catalog snapshot."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from transitscope.archive import LABELS, download_kepler, read_catalog
from transitscope.preprocess import PREPROCESS_VERSION, detrend, fold_views

LOG = logging.getLogger(__name__)


def build_dataset(catalog: Path, output: Path, cache: Path, per_class: int | None,
                  seed: int, allow_failures: bool) -> dict:
    if per_class is not None and per_class < 1:
        raise ValueError("per_class must be positive.")
    snapshot = catalog.read_bytes()
    catalog_signals = read_catalog(snapshot.decode("utf-8-sig"))
    rng = np.random.default_rng(seed)
    signals = []
    for disposition in LABELS:
        eligible = [row for row in catalog_signals if row.disposition == disposition]
        if per_class is not None:
            eligible = [eligible[i] for i in rng.permutation(len(eligible))[:per_class]]
        signals.extend(eligible)
    if not signals:
        raise ValueError("No confirmed or false-positive signals with valid ephemerides were found.")

    global_views, local_views, labels, hosts, identifiers, failures = [], [], [], [], [], []
    current_host = None
    for row in sorted(signals, key=lambda r: (r.kic, r.koi)):
        if row.kic != current_host:
            current_host = row.kic
            raw = None
            download_error = None
            try:
                raw = download_kepler(row.kic, cache)
            except Exception as error:
                download_error = error
        try:
            if download_error is not None:
                raise download_error
            global_view, local_view = fold_views(detrend(raw, row.ephemeris), row.ephemeris)
        except Exception as error:
            if not allow_failures:
                raise RuntimeError(f"Could not prepare {row.koi} (KIC {row.kic})") from error
            LOG.warning("Skipping %s (KIC %s): %s", row.koi, row.kic, error)
            failures.append({"koi": row.koi, "kic": row.kic, "reason": str(error)})
            continue
        LOG.info("Prepared %s (KIC %s)", row.koi, row.kic)
        global_views.append(global_view.channels)
        local_views.append(local_view.channels)
        labels.append(LABELS[row.disposition])
        hosts.append(row.kic)
        identifiers.append(row.koi)
    if len(set(labels)) < 2:
        raise ValueError("Dataset preparation requires usable samples from both labeled classes.")

    manifest = {
        "preprocess_version": PREPROCESS_VERSION,
        "catalog_sha256": hashlib.sha256(snapshot).hexdigest(),
        "seed": seed,
        "per_class": per_class,
        "attempted": len(signals),
        "failures": failures,
        "samples": len(labels),
        "hosts": len(set(hosts)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, global_views=global_views, local_views=local_views,
                            labels=labels, hosts=hosts, identifiers=identifiers,
                            manifest=json.dumps(manifest))
    temporary.replace(output)
    return manifest
