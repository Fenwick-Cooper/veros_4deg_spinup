#!/usr/bin/env python3
"""
Extract the vertical diffusivity kappa_H, top layer, from the 4-year warm-up restart
(warmup_0004yr_fresh.restart.h5) used throughout the ablation study.

Run in the `veros` conda environment:
    python extract_kappaH.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(HERE, "..", "spin-up-veros-config"))
FRESH_RESTART_FILE = os.path.join(HERE, "warmup_0004yr_fresh.restart.h5")
OUT_NPZ = os.path.join(HERE, "kappaH_top.npz")

sys.path.insert(0, HERE)
sys.path.insert(0, CONFIG_DIR)

from build_advection_matrix import SHAPE, XT, YT, get_mask_t  # noqa: E402
from build_vertical_mixing_matrix import kappaH_from_restart  # noqa: E402


MID_LEVEL = SHAPE[2] // 2  # k=7 of 15 levels (k=0 bottom, k=14 top)


def main():
    mask_t = get_mask_t()
    top_mask = mask_t[:, :, -1] > 0
    mid_mask = mask_t[:, :, MID_LEVEL] > 0

    kappaH = kappaH_from_restart(FRESH_RESTART_FILE).reshape(SHAPE)
    kappaH_top = np.where(top_mask, kappaH[:, :, -1], np.nan)
    kappaH_mid = np.where(mid_mask, kappaH[:, :, MID_LEVEL], np.nan)

    np.savez(OUT_NPZ, xt=XT, yt=YT, kappaH_top=kappaH_top, kappaH_mid=kappaH_mid, mid_level=MID_LEVEL)
    print(f"Saved {OUT_NPZ}")


if __name__ == "__main__":
    main()
