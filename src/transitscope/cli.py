"""Project entry points for catalog snapshots, dataset preparation and training."""

import argparse
import json
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="transitscope", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("catalog", help="Snapshot the NASA cumulative KOI table.")
    catalog.add_argument("--output", type=Path, default=Path("data/koi.csv"))
    mast = commands.add_parser("mast", help="Show MAST observation metadata for a KIC target.")
    mast.add_argument("kic", type=int)
    prepare = commands.add_parser("prepare", help="Build views from archived Kepler observations.")
    prepare.add_argument("--catalog", type=Path, default=Path("data/koi.csv"))
    prepare.add_argument("--output", type=Path, default=Path("data/kepler.npz"))
    prepare.add_argument("--cache", type=Path, default=Path("data/mast"))
    prepare.add_argument("--per-class", type=int)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--allow-failures", action="store_true")
    prepare.add_argument("--transport", choices=("portal", "mirror"), default="portal")
    prepare.add_argument("--workers", type=int, default=1)
    fit = commands.add_parser("train", help="Train and evaluate by host group.")
    fit.add_argument("--dataset", type=Path, default=Path("data/kepler.npz"))
    fit.add_argument("--output", type=Path, default=Path("artifacts"))
    fit.add_argument("--epochs", type=int, default=25)
    fit.add_argument("--batch-size", type=int, default=64)
    fit.add_argument("--folds", type=int, default=8)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--learning-rate", type=float, default=0.001)
    fit.add_argument("--tracking-uri")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "catalog":
        from transitscope.archive import catalog_csv, read_catalog

        csv = catalog_csv()
        count = len(read_catalog(csv))
        if not count:
            parser.error("NASA returned no valid KOI ephemerides.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(csv, encoding="utf-8")
        print(f"Saved {count} valid ephemerides to {args.output}")
    elif args.command == "mast":
        from transitscope.archive import mast_observations

        print(mast_observations(args.kic))
    elif args.command == "prepare":
        from transitscope.dataset import build_dataset

        report = build_dataset(args.catalog, args.output, args.cache, args.per_class,
                               args.seed, args.allow_failures, args.transport, args.workers)
        print(json.dumps(report, indent=2))
    elif args.command == "train":
        from transitscope.train import train

        report = train(args.dataset, args.output, epochs=args.epochs, batch_size=args.batch_size,
                       seed=args.seed, folds=args.folds, learning_rate=args.learning_rate,
                       tracking_uri=args.tracking_uri)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
