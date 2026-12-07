# Geomodeling — GPR and Variogram

Map a sparse spatial property with an experimental variogram and Gaussian process regression (predictive mean + uncertainty).

## What it shows

1. Generate a smooth 2D permeability field and sample sparse “wells”
2. Experimental semi-variogram
3. Fit `sklearn` `GaussianProcessRegressor`
4. Predictive mean and standard-deviation maps

No SPE9 GRDECL file required — the field is synthetic so the demo runs offline.

## Run

```bash
uv sync
uv run python demo.py
```

## Source

Adapted from `keep/geoscience/geomodeling-gpr-and-kriging.ipynb`
(SPE9 / gpytorch / PyKrige paths deferred; sklearn GPR only).
