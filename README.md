# TransitScope

TransitScope is a Python workbench for finding and vetting transit-like signals in NASA Kepler light curves. It combines blind Box Least Squares search with a dual-input 1D convolutional neural network for catalog-guided vetting.

A model classification can help prioritize follow-up. Scientific confirmation requires independent evidence and expert vetting.

The included Kepler pilot model was evaluated on 16 held-out signals from 15 stars. It achieved **0.824 F1**, **0.938 ROC-AUC**, and **0.947 PR-AUC**. See the [pilot benchmark](docs/benchmark.md) for the comparison, test predictions, source snapshot, and model limitations.

![TransitScope showing the folded Kepler-1 b light curve](docs/workbench.png)

## Run the workbench

Use Python 3.11–3.13. The simulated example opens offline and is labeled in the interface. Enter a Kepler Input Catalog ID such as **11446443** to request long-cadence photometry and KOI ephemerides from the archives.

```sh
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e '.[dev,train]'
streamlit run app.py
```

- **Transit close-up** shows the folded light curve near mid-transit. **Full orbit** shows neighboring orbital phases where secondary eclipses can appear.
- **Original** shows the archive’s quality-screened PDCSAP photometry. **Detrended** shows the relative flux after baseline correction.
- **BLS search** searches for periodic box-shaped decreases over a configurable period range. For targets without a usable KOI ephemeris, a BLS result also enables folding.
- **Model assessment** displays the calibrated planet-class score and optional Integrated Gradients when a trained checkpoint is deployed and a real KOI ephemeris is selected.

## Prepare real Kepler data and train

```sh
transitscope catalog --output data/koi.csv
transitscope mast 11446443
transitscope prepare --catalog data/koi.csv --cache data/mast --output data/kepler.npz --per-class 120 --seed 42
transitscope train --dataset data/kepler.npz --output artifacts --epochs 25 --batch-size 64 --folds 8 --seed 42 --tracking-uri sqlite:///mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The preparation command samples up to 120 eligible signals per labeled class in this example. Omit `--per-class` to attempt all eligible labeled signals. Full Kepler ingestion downloads many FITS files. Keep the frozen catalog snapshot and MAST cache to reproduce the inputs. By default, preparation stops on errors. `--allow-failures` records and skips failed signals so you can review the selection effect before training.

For batch preparation, `--transport mirror --workers 6` retrieves the same Kepler products through [MAST’s public cloud mirror](https://registry.opendata.aws/mast-kepler/). The workbench uses the MAST portal by default. Set `TRANSITSCOPE_MAST_TRANSPORT=mirror` to select the mirror for the app.

The model trainer saves a PyTorch checkpoint, learning history, host partition assignments, held-out predictions, comparison plots, and a JSON metrics report. The workbench loads `artifacts/checkpoint.pt` when present and falls back to the bundled pilot. Use `TRANSITSCOPE_MODEL` to point to another checkpoint and `TRANSITSCOPE_CACHE` to configure the MAST cache location. Set `TRANSITSCOPE_MODEL` only to checkpoints from a trusted training run.

See [Scientific methodology](docs/science.md) for units, label selection, evaluation design, and limits on interpreting results.

## Verify and deploy

```sh
python -m ruff check .
python -m pytest -q
docker build -t transitscope .
docker run --rm -p 127.0.0.1:8501:8501 transitscope
```

To serve a trained model, mount the artifacts directory read-only and a named volume for the photometry cache.

```sh
docker run --rm -p 127.0.0.1:8501:8501 \
  --mount "type=bind,source=$(pwd)/artifacts,target=/app/artifacts,readonly" \
  --mount type=volume,source=transitscope-mast,target=/app/data \
  transitscope
```

GitHub Actions runs static checks and offline tests across the supported Python versions.
