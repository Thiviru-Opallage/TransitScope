"""Build a versioned two-view dataset from a frozen catalog snapshot."""

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from transitscope.archive import LABELS, download_kepler, read_catalog
from transitscope.preprocess import PREPROCESS_VERSION, detrend, fold_views

LOG = logging.getLogger(__name__)


def build_dataset(catalog: Path, output: Path, cache: Path, per_class: int | None,
                  seed: int, allow_failures: bool, transport: str = "portal",
                  workers: int = 1) -> dict:
    if per_class is not None and per_class < 1:
        raise ValueError("per_class must be positive.")
    if workers < 1 or workers > 8 or (transport == "portal" and workers > 1):
        raise ValueError("Use 1–8 workers with the mirror, or one worker with the MAST portal.")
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
    def prepare_host(job):
        kic, rows = job
        try:
            raw = download_kepler(kic, cache, transport)
        except Exception as error:
            return (), [(row, error) for row in rows]
        prepared, skipped = [], []
        for row in rows:
            try:
                global_view, local_view = fold_views(detrend(raw, row.ephemeris), row.ephemeris)
                prepared.append((row, global_view.channels, local_view.channels))
            except ValueError as error:
                skipped.append((row, error))
        return prepared, skipped

    jobs = [(kic, list(rows)) for kic, rows in
            groupby(sorted(signals, key=lambda row: (row.kic, row.koi)), key=lambda row: row.kic)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(jobs), workers):
            for prepared, skipped in pool.map(prepare_host, jobs[start:start + workers]):
                for row, error in skipped:
                    if not allow_failures:
                        raise RuntimeError(f"Could not prepare {row.koi} (KIC {row.kic})") from error
                    LOG.warning("Skipping %s (KIC %s): %s", row.koi, row.kic, error)
                    failures.append({"koi": row.koi, "kic": row.kic, "reason": str(error)})
                for row, global_view, local_view in prepared:
                    LOG.info("Prepared %s (KIC %s)", row.koi, row.kic)
                    global_views.append(global_view)
                    local_views.append(local_view)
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
        "transport": transport,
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
