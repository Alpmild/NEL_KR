"""Карты LLE Sprott E по паре коэффициентов, как в lab3/3.py."""

from pathlib import Path

import numpy as np

from sprott_e.bifurcation_kernel import METHODS
from sprott_e.lyapunov import FRAC_LIST, INT_BITS, common_epsilon, save_lle_maps


RES = 100
H = 2.0 ** -6
T = 2000.0
WINDOW = 0.4
TRANSIENT = 0.7
EPS = 2.0 ** -7
SEED = 12345
IC_RANGE = (0.0, 1.0)
RANGES = {"a1": (0.0, 3.0), "a2": (0.0, 3.0), "a3": (0.0, 3.0)}
BASE_PARAMS = (1.0, 0.955, 1.0)
PARAM_NAMES = ("a1", "a2", "a3")
PAIRS = [
    ("a1", "a2"),
    # ("a1", "a3"),
    # ("a2", "a3"),
]
COLOR_LIMITS = (-0.3, 0.3)
SAVE_FOLDER = Path("lle_a_maps")


def main():
    rng = np.random.default_rng(SEED)
    initial = rng.uniform(*IC_RANGE, size=3)
    direction = rng.random(3)
    eps = common_epsilon(FRAC_LIST, EPS)
    for xname, yname in PAIRS:
        xs = np.linspace(*RANGES[xname], RES)
        ys = np.linspace(*RANGES[yname], RES)
        xgrid, ygrid = np.meshgrid(xs, ys, indexing="ij")
        params = np.tile(BASE_PARAMS, (xgrid.size, 1))
        params[:, PARAM_NAMES.index(xname)] = xgrid.ravel()
        params[:, PARAM_NAMES.index(yname)] = ygrid.ravel()
        fixed_label = ", ".join(
            f"{name}={value:g}" for name, value in zip(PARAM_NAMES, BASE_PARAMS)
            if name not in (xname, yname)
        )
        print(f"\n{xname} × {yname} · {len(xs)}×{len(ys)} · T={T:g}", flush=True)
        save_lle_maps(
            SAVE_FOLDER, ((xname, xs), (yname, ys)), np.full(xgrid.size, H), params,
            initial, direction, fixed_label, METHODS, FRAC_LIST, color_limits=COLOR_LIMITS,
            int_bits=INT_BITS, duration=T, window=WINDOW, transient=TRANSIENT, eps=eps,
        )


if __name__ == "__main__":
    main()
