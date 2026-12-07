#!/usr/bin/env python3
"""2D geomodeling demo: experimental variogram + Gaussian process regression."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
_LIB_ROOT = ROOT if (ROOT / "demo_lib").is_dir() else next(p for p in ROOT.parents if (p / "demo_lib").is_dir())
if str(_LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LIB_ROOT))

from demo_lib import Config, apply_minimal_style, run_demo, save_hero, savefig  # noqa: E402


def make_field(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 5000, n)
    y = np.linspace(0, 4000, n)
    XX, YY = np.meshgrid(x, y)
    field = (
        80
        + 40 * np.sin(XX / 1800) * np.cos(YY / 1400)
        + 25 * np.exp(-((XX - 2500) ** 2 + (YY - 1800) ** 2) / 2.5e6)
        + rng.normal(0, 2.5, size=XX.shape)
    )
    return XX, YY, field


def sample_wells(XX, YY, field, n_wells: int, seed: int, out_csv: Path) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    flat = np.column_stack([XX.ravel(), YY.ravel(), field.ravel()])
    wells = pd.DataFrame(flat[rng.choice(flat.shape[0], size=n_wells, replace=False)], columns=["x", "y", "perm"])
    wells.to_csv(out_csv, index=False)
    return wells


def experimental_variogram(xy: np.ndarray, values: np.ndarray, n_lags: int = 12, min_pairs: int = 5):
    """Upper-triangle pairs binned with np.digitize (vectorized)."""
    dists = squareform(pdist(xy))
    semi = 0.5 * squareform(pdist(values.reshape(-1, 1))) ** 2
    iu = np.triu_indices_from(dists, k=1)
    d, s = dists[iu], semi[iu]
    edges = np.linspace(0, d.max() * 0.6, n_lags + 1)
    bins = np.digitize(d, edges) - 1
    valid = (bins >= 0) & (bins < n_lags)
    bins, s = bins[valid], s[valid]
    counts = np.bincount(bins, minlength=n_lags)
    sums = np.bincount(bins, weights=s, minlength=n_lags)
    keep = counts >= min_pairs
    lags = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.where(keep, sums / counts, np.nan)
    return lags[keep], gamma[keep], counts[keep]


def main(config_path: Path) -> None:
    apply_minimal_style()
    cfg = Config.load(config_path)
    dirs = cfg.ensure("images", "data")
    images, data_dir = dirs["images"], dirs["data"]
    dpi = cfg.int("dpi", 160)
    seed = cfg.int("seed", 11)
    wells_file = data_dir / cfg.get("well_samples_file", "well_samples.csv")

    print(f"config: {cfg.config_path}")
    XX, YY, field = make_field(cfg.int("grid_n", 60), seed)
    wells = sample_wells(XX, YY, field, cfg.int("n_wells", 28), seed, wells_file)
    print(f"wells={len(wells)}, field shape={field.shape}")
    print(wells.describe().round(2).to_string())

    lags, gamma, counts = experimental_variogram(
        wells[["x", "y"]].to_numpy(),
        wells["perm"].to_numpy(),
        n_lags=cfg.int("variogram_lags", 12),
    )
    print(f"variogram lags={len(lags)}, pair counts={counts.tolist()}")

    X = wells[["x", "y"]].to_numpy()
    y = wells["perm"].to_numpy()
    x_scaler = StandardScaler().fit(X)
    y_mean, y_std = y.mean(), y.std()
    kernel = 1.0 * RBF(length_scale=[1.0, 1.0], length_scale_bounds=(0.05, 20.0)) + WhiteKernel(
        noise_level=0.05, noise_level_bounds=(1e-5, 1.0)
    )
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=False, random_state=42)
    gpr.fit(x_scaler.transform(X), (y - y_mean) / y_std)
    print(f"GPR kernel: {gpr.kernel_}")

    mu_s, std_s = gpr.predict(x_scaler.transform(np.column_stack([XX.ravel(), YY.ravel()])), return_std=True)
    mu = (mu_s * y_std + y_mean).reshape(XX.shape)
    std = (std_s * y_std).reshape(XX.shape)
    rmse = float(np.sqrt(np.mean((mu - field) ** 2)))
    print(f"map RMSE vs truth: {rmse:.2f}")

    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    mesh = ax.pcolormesh(XX, YY, field, shading="auto", cmap="Greys_r")
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("permeability")
    ax.scatter(wells["x"], wells["y"], c="#c0392b", s=28, linewidths=0, label="wells", zorder=3)
    ax.set(title="property field + wells", xlabel="x", ylabel="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_hero(fig, images, dpi=dpi)

    fig, ax = plt.subplots(figsize=(7.0, 5.4))
    mesh = ax.pcolormesh(XX, YY, field, shading="auto", cmap="Greys_r")
    fig.colorbar(mesh, ax=ax, shrink=0.85, pad=0.02, label="perm")
    ax.scatter(wells["x"], wells["y"], c="#c0392b", s=28, linewidths=0, label="wells", zorder=3)
    ax.set(title="True field + well samples", xlabel="x", ylabel="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    savefig(fig, images / "true_field_wells.png", dpi=dpi)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lags, gamma, "o-", color="C0")
    ax.set(xlabel="lag distance", ylabel="semi-variance", title="Experimental variogram")
    fig.tight_layout()
    savefig(fig, images / "variogram.png", dpi=dpi)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    m0 = axes[0].pcolormesh(XX, YY, mu, shading="auto", cmap="Greys_r")
    axes[0].scatter(wells["x"], wells["y"], c="#c0392b", s=25, edgecolor="k")
    axes[0].set_title("GPR predictive mean")
    fig.colorbar(m0, ax=axes[0], label="perm")
    m1 = axes[1].pcolormesh(XX, YY, std, shading="auto", cmap="Greys")
    axes[1].scatter(wells["x"], wells["y"], c="#222222", s=25, edgecolor="k")
    axes[1].set_title("GPR predictive std")
    fig.colorbar(m1, ax=axes[1], label="std")
    for ax in axes:
        ax.set(xlabel="x", ylabel="y")
    fig.tight_layout()
    savefig(fig, images / "gpr_maps.png", dpi=dpi)
    print("\nDone.")


if __name__ == "__main__":
    run_demo(main, ROOT / "config.yaml", description=__doc__)
