# Scientific methodology

## Observational sources

TransitScope reads the Cumulative Kepler Objects of Interest (KOI) table from the NASA Exoplanet Archive TAP service. Every dataset contains the SHA-256 of its original snapshot, its sampling seed and a record of any skipped signals. A second SHA-256 identifies the exact NPZ consumed by training. Preserve that artifact and its catalog, FITS cache, package versions and Git revision when reporting experiments.

The input is Kepler Science Processing Pipeline long-cadence PDCSAP flux and its uncertainties. Lightkurve retrieves observations from MAST using its Astroquery integration. Batch ingestion can also read the same FITS products from the MAST cloud mirror using Lightkurve. The command `transitscope mast <KIC>` issues an explicit Astroquery observation query. The downloader checks the FITS target identity and uses Lightkurve’s default Kepler quality mask. PDCSAP has already undergone mission-level systematic correction. Both SAP and pixel-level vetting would be valuable independent checks.

Period, duration and epoch are represented in days internally. The catalog duration in hours is divided by 24. Kepler FITS timestamps are converted to BKJD (BJD TDB − 2454833.0), matching the catalog epoch `koi_time0bk`. The close-up plot displays hours from mid-transit, the full-orbit plot displays phase cycles, and modeled flux is in parts per thousand.

- [NASA Exoplanet Archive KOI column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html)
- [NASA Exoplanet Archive TAP documentation](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html)
- [Lightkurve archive search API](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_lightcurve.html)
- [MAST Kepler cloud data](https://registry.opendata.aws/mast-kepler/)
- [Astropy Box Least Squares](https://docs.astropy.org/en/stable/timeseries/bls.html)

## From cadences to views

Photometry is screened for finite time and flux, deduplicated, separated by quarter and split at gaps exceeding 0.75 days. Each segment is median-normalized. A rolling median trend models stellar and residual instrumental variability. For catalog-guided processing, the fit excludes a window around each expected transit. Positive deviations above seven robust standard deviations are removed. Deep flux decreases are retained because eclipsing binaries and some transit-like artifacts are scientifically informative. Interpolation evaluates the estimated trend at observed times and does not generate missing flux cadences.

The phase fold centers the supplied ephemeris at zero. The global view has 201 median bins spanning one orbit. The local view has 81 median bins spanning ±2.5 transit durations, capped at half an orbit. A signal must have at least three in-transit and ten baseline cadences. Empty bins carry a separate observation mask and a zero placeholder for model input. Flux is encoded with an inverse hyperbolic sine to compress large outliers and retain direction.

The blind BLS branch detrends without any catalog transit mask. It searches five box durations from 0.04 to 0.30 days where allowed by minimum period. The frequency grid is bounded at 70,000 trial periods and the search enforces a positive depth with at least three covered events. For a long baseline and a wide search interval, the grid can be too coarse for narrow transits. Use a narrower interval to improve resolution around a period of interest. Reported BLS power and depth S/N describe a fitted periodic box. They do not provide a calibrated classification probability or control for the look-elsewhere effect. Aliases, stellar variability and grazing binaries can dominate this search.

## Classification and assessment

Archive dispositions `CONFIRMED` and `FALSE POSITIVE` are the training labels. Unresolved `CANDIDATE` entries remain visible and eligible for catalog-guided assessment. No catalog disposition, host ID, or metadata field is fed to the model as a feature. Selection still reflects properties of the catalog and its confirmation history.

The CNN uses independent local and global convolutional branches for flux and observation masks. Weighted binary cross entropy derives its positive weight from the training class ratio. The comparison uses a class-weighted Random Forest over the same observations and a fixed-ephemeris robust box contrast score. The fixed box baseline uses the supplied orbital phase and differs from the standalone blind BLS search, which solves for period, transit time and duration.

Host-grouped partitions keep all signals for a KIC target together. The validation partition selects the best CNN epoch. A disjoint calibration partition fits each model’s sigmoid and selects its F1 threshold. The held-out test partition supplies precision, recall, F1, ROC-AUC, trapezoidal PR-AUC, average precision, Brier score, log loss, confusion matrices and reliability diagrams. Report the test prevalence and per-partition host counts alongside these metrics. A balanced or subsampled study changes prevalence, which affects probabilities and precision. Treat the score as conditional on the training population and calibration sample.

Integrated Gradients compares the raw CNN logit to a flat-flux baseline while holding each input’s observation mask fixed. The workbench visualizes signed contributions in the local view. Attribution reveals which inputs influence the model. It does not establish a physical cause.

## Scope of conclusions

The supervised task is vetting **ephemeris-aligned KOI signals**. It does not evaluate CNN recovery on blind BLS triggers, unseen missions or randomly searched stars. Confirmed-planet labels come from the archive. A model score cannot change a catalog disposition. Refer to results by dataset snapshot, split, configuration, and evaluation figures, and avoid extrapolating small benchmark results to the full Kepler population.
