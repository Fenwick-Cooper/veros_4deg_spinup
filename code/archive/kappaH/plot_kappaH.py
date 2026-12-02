#!/usr/bin/env python3
"""
Plot the top-layer vertical diffusivity kappa_H from extract_kappaH.py.

Run with a plain Python environment that has matplotlib (not necessarily `veros`):
    python plot_kappaH.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IN_NPZ = os.path.join(HERE, "kappaH_top.npz")
OUT_PNG = os.path.join(HERE, "kappaH_top.png")


def main():
    data = np.load(IN_NPZ)
    xt, yt, kappaH_top = data["xt"], data["yt"], data["kappaH_top"]

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    im = ax.pcolormesh(xt, yt, kappaH_top.T, shading="nearest")
    ax.set_title(r"Top-layer vertical diffusivity $\kappa_H$ (4-year warm-up restart)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.colorbar(im, ax=ax, label=r"$\kappa_H$ (m$^2$/s)")
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
