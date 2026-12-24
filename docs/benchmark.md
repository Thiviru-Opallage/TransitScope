# Kepler pilot benchmark

TransitScope sampled 64 confirmed and 64 false-positive signals from the frozen NASA KOI snapshot. The 128 signals came from 126 Kepler targets. All 128 were prepared successfully from real MAST long-cadence PDCSAP photometry. The CNN, Random Forest, and fixed-ephemeris box contrast used the same host-grouped partitions.

| Partition | Kepler signals | KIC hosts |
| --- | ---: | ---: |
| Training | 80 | 79 |
| Validation | 16 | 16 |
| Calibration | 16 | 16 |
| Test | 16 | 15 |

The test partition contained 8 confirmed and 8 false-positive signals.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dual-view CNN | 0.778 | 0.875 | 0.824 | 0.938 | 0.947 | 0.163 |
| Random Forest | 1.000 | 0.500 | 0.667 | 0.906 | 0.925 | 0.221 |
| Fixed box contrast | 0.667 | 1.000 | 0.800 | 0.547 | 0.467 | 0.281 |

The CNN recovered 7 of the 8 confirmed signals and flagged 2 of the 8 false positives as planet-like. This pilot estimates performance on a small, balanced set of catalog-guided KOI signals. The calibration sample also has 16 signals. A larger and more representative validation study is needed before operational use, including evaluation on blind BLS triggers.

In a separate observational check, BLS recovered a **2.470601-day** period for Kepler-1 from 52,195 quality-screened raw cadences while scanning 1.8–3.3 days. The KOI catalog period is **2.470613 days**. This targeted period check measures recovery for one star. [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) · [MAST Kepler data](https://archive.stsci.edu/missions-and-data/kepler)

## Reproduce the pilot

```sh
transitscope prepare --catalog models/kepler-pilot-koi.csv --output data/kepler-pilot.npz --per-class 64 --seed 42 --transport mirror --workers 6
transitscope train --dataset data/kepler-pilot.npz --output artifacts --epochs 30 --batch-size 16 --folds 8 --seed 42 --tracking-uri sqlite:///mlflow.db
```

The reference run used Python 3.13, Lightkurve 2.6.0, Astropy 7.2.4, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0 and PyTorch 2.16.0 on CPU. The local MLflow run ID was `05f92e47be16464bb335d4f316e0161d`.

- [Frozen KOI catalog](../models/kepler-pilot-koi.csv)
- [KIC host assignments](../models/kepler-pilot-splits.csv)
- [Held-out probabilities](../models/kepler-pilot-predictions.csv)
- [Metrics, confusion matrices, and reliability bins](../models/kepler-pilot-metrics.json)
- [Bundled PyTorch checkpoint](../models/kepler-pilot.pt)

Checkpoint SHA-256 `c011edc1eab23c17a7828cbb20c0da2acc3a67ccb952319427eeee30f3f7344a`.
