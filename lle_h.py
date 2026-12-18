"""LLE Sprott E по шагу h на линейной сетке, как в lab3/2.py."""

from pathlib import Path

import numpy as np

from sprott_e.bifurcation_kernel import METHODS
from sprott_e.lyapunov import (
    FRAC_LIST, INT_BITS, REF_FRAC, common_epsilon, comparison_curves, run_methods, save_curves,
)


T = 2000.0
WINDOW = 0.4
TRANSIENT = 0.7
EPS = 1e-8
SEED = 12345
IC_RANGE = (0.0, 1.0)
PARAMS = (1.0, 1.0, 1.0)
MIN_H = 1e-4
MAX_H = 0.1
RES = 100
SAVE_FOLDER = Path("lle_h_plots")


def main():
    rng = np.random.default_rng(SEED)
    eps = common_epsilon(FRAC_LIST, EPS)
    steps = np.linspace(MIN_H, MAX_H, RES)
    params = np.tile(PARAMS, (RES, 1))
    initial = np.tile(rng.uniform(*IC_RANGE, size=3), (RES, 1))
    directions = np.tile(rng.random(3), (RES, 1))
    print(f"h от {MIN_H:g} до {MAX_H:g} · ε={eps:g}", flush=True)
    results = run_methods(
        steps, params, initial, directions, METHODS, (REF_FRAC, *FRAC_LIST),
        int_bits=INT_BITS, duration=T, window=WINDOW, transient=TRANSIENT, eps=eps,
    )
    step_range = (steps[0], steps[-1])
    lower = np.format_float_scientific(step_range[0], trim="-", exp_digits=1)
    step_label = f"[{lower}, {step_range[1]:g}]"
    for frac_bits in FRAC_LIST:
        for method in METHODS:
            path = SAVE_FOLDER / method / f"LLE_Case_E_h_{method}_{frac_bits}_frac.png"
            save_curves(path, steps, "h", f"LLE по h Sprott E: {method}", eps,
                        comparison_curves(results, method, frac_bits),
                        step_range=step_range, step_label=step_label)
        curves = [(results[method, frac_bits], f"{method} · frac={frac_bits}", {})
                  for method in METHODS]
        curves.append((results["rk4", REF_FRAC], f"RK4 frac={REF_FRAC}",
                       {"color": "black", "linestyle": "--"}))
        path = SAVE_FOLDER / "all_methods" / f"LLE_Case_E_h_all_methods_{frac_bits}_frac.png"
        save_curves(path, steps, "h", "Sprott Case E LLE по h все методы", eps,
                    curves, step_range=step_range, step_label=step_label)
    print(f"  Графики сохранены в {SAVE_FOLDER}", flush=True)


if __name__ == "__main__":
    main()
