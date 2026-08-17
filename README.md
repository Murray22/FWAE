# FWAE: Foul Won Above Expected

A machine learning framework for quantifying foul-drawing skill in professional soccer, submitted to the Carnegie Mellon Sports Analytics Conference (CMSAC).

- **Paper:** [`FWAE_CMSAC.md`](FWAE_CMSAC.md)
- **Live dashboard:** https://xfexplorer.netlify.app/
- **Contact:** stephenmurray22@gmail.com

## Reproducing the results

All results are computed from the StatsBomb open-data 2015–16 Big 5 European leagues (EPL, La Liga, Serie A, Ligue 1, Bundesliga) — freely available, no API key required.

```bash
pip install -r fwae_cmsac_2026/requirements.txt

# Fetches raw events for all 5 leagues from StatsBomb's public open-data repo
# and applies the feature-engineering SQL macro (~10-15 min, mostly API fetch time).
# Not shipped in this repo to keep it lightweight -- regenerate locally.
python fwae_cmsac_2026/scripts/fetch_and_preprocess.py

# Runs every table/figure in the paper end to end, section by section,
# each cell labeled with which paper table it reproduces.
jupyter nbconvert --to notebook --execute fwae_cmsac_2026/FWAE_Reproduction_Notebook.ipynb
```

The trained production model (`exports/swish_xf_model_b5_tuned.joblib`) is included directly — the notebook loads it rather than retraining from scratch by default (`USE_PRETRAINED = True` in its first cell; set to `False` to retrain, including the Optuna hyperparameter search).

## Repository layout

```
FWAE_CMSAC.md                          Paper
exports/
  swish_xf_model_b5_tuned.joblib       Trained, calibrated production model
fwae_cmsac_2026/
  FWAE_Reproduction_Notebook.ipynb     Full reproduction, section-by-section vs. paper tables
  requirements.txt
  scripts/
    fetch_and_preprocess.py            Regenerates data/parquet/ from StatsBomb open-data
    feature_engineering.sql            Feature engineering macro (Macro Trajectory + Micro Arrival)
  models/
    xf_model_spatial_baseline.joblib   Spatial-only baseline model (Table 2 comparison)
  data/parquet/                        Populated by fetch_and_preprocess.py (not committed)
```
