"""LLE Sprott E по параметрам a1, a2 и a3, по схеме lab3/1.py."""

from pathlib import Path

import numpy as np

from sprott_e.bifurcation_kernel import METHODS
from sprott_e.lyapunov import (
    FRAC_LIST, INT_BITS, REF_FRAC, common_epsilon, comparison_curves, run_methods, save_curves,
)


H = 2.0 ** -6  # При frac=8 шаг h и h/2 точны, а h/6 у RK4 не округляется к нулю.
T = 2000.0
WINDOW = 0.4
TRANSIENT = 0.7
EPS = 1e-8
SEED = 12345
IC_RANGE = (0.0, 1.0)
START_PARAMS = (1.0, 1.0, 1.0)
RES = 100
PARAMETERS = [(name, np.linspace(0.0, 5.0, RES)) for name in ("a1", "a2", "a3")]
SAVE_FOLDER = Path("lle_a_plots")


def main():
    rng = np.random.default_rng(SEED)
    eps = common_epsilon(FRAC_LIST, EPS)
    for name, grid in PARAMETERS:
        which = ("a1", "a2", "a3").index(name)
        size = len(grid)
        params = np.tile(START_PARAMS, (size, 1))
        params[:, which] = grid
        initial = rng.uniform(*IC_RANGE, size=(size, 3))
        directions = rng.random((size, 3))
        steps = np.full(size, H)
        print(f"\n{name} · h={H:g} · ε={eps:g}", flush=True)
        results = run_methods(
            steps, params, initial, directions, METHODS, (REF_FRAC, *FRAC_LIST),
            int_bits=INT_BITS, duration=T, window=WINDOW, transient=TRANSIENT, eps=eps,
        )
        for method in METHODS:
            for frac_bits in FRAC_LIST:
                path = SAVE_FOLDER / method / f"LLE_Case_E_{name}_{method}_{frac_bits}_frac.png"
                save_curves(path, grid, name, f"LLE Sprott Case E: {name}, {method}", eps, comparison_curves(results, method, frac_bits), step_range=(H, H))
        print(f"  Графики для {name} сохранены в {SAVE_FOLDER}", flush=True)


if __name__ == "__main__":
    main()
