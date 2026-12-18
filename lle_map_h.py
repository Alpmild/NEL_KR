"""Карты LLE Sprott E по a2 и шагу h, как в lab3/4.py."""

from pathlib import Path

import numpy as np

from sprott_e.bifurcation_kernel import METHODS
from sprott_e.lyapunov import FRAC_LIST, INT_BITS, common_epsilon, save_lle_maps


RES = 100
A1, A3 = 1.0, 1.0
A2_MIN, A2_MAX = 0.0, 3.0
H_MIN, H_MAX = 1e-4, 0.1
T = 2000.0
WINDOW = 0.4
TRANSIENT = 0.7
EPS = 1e-8
SEED = 12345
IC_RANGE = (0.0, 1.0)
COLOR_LIMITS = (-0.3, 0.3)
SAVE_FOLDER = Path("lle_h_maps")


def main():
    rng = np.random.default_rng(SEED)
    initial = rng.uniform(*IC_RANGE, size=3)
    direction = rng.random(3)
    eps = common_epsilon(FRAC_LIST, EPS)
    a2_values = np.linspace(A2_MIN, A2_MAX, RES)
    h_values = np.linspace(H_MIN, H_MAX, RES)
    # Вертикальная координата меняется быстрее, чтобы распределить малые h по потокам.
    a2_grid, step_grid = np.meshgrid(a2_values, h_values, indexing="ij")
    params = np.tile((A1, 0.0, A3), (a2_grid.size, 1))
    params[:, 1] = a2_grid.ravel()
    print(f"a2 × h · {len(a2_values)}×{len(h_values)} · T={T:g}", flush=True)
    save_lle_maps(
        SAVE_FOLDER, (("a2", a2_values), ("h", h_values)), step_grid.ravel(), params,
        initial, direction, f"a1={A1:g}, a3={A3:g}", METHODS, FRAC_LIST, color_limits=COLOR_LIMITS,
        int_bits=INT_BITS, duration=T, window=WINDOW, transient=TRANSIENT, eps=eps,
    )


if __name__ == "__main__":
    main()
