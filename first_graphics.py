"""Трёхмерные фазовые портреты Sprott Case E с фиксированной точкой."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numba import njit

from sprott_e.bifurcation_kernel import (
    DIVERGED, METHODS, OK, STUCK, _compile_dynamics, _encode, _prepare_steps,
    _raw, _validate_scan, decode_peaks,
)
from sprott_e.lyapunov import FRAC_LIST, INT_BITS, REF_FRAC


PARAMS = (1.0, 1.0, 1.0)
U0 = (1.0, 1.0, 1.0)
H = 3.0 * 2.0 ** -7
T = 1000.0
TRANSIENT = 0.0
DIV_LIMIT = 100.0
FRACTIONS = (*FRAC_LIST, REF_FRAC)
SAVE_FOLDER = Path("phase_portraits")


def trajectory(method, frac_bits, *, step=H, duration=T, transient=TRANSIENT):
    """Возвращает состояние расчёта и точки фазовой траектории после переходного участка."""
    _validate_scan(INT_BITS, frac_bits, duration, transient, 1, DIV_LIMIT)
    bits = INT_BITS + frac_bits
    coefficients, shifts, negatives, invalid, effective = _prepare_steps(
        method, np.array([step]), INT_BITS, frac_bits, (PARAMS[1],),
    )
    if invalid[0] != OK:
        raise ValueError(f"Недопустимый шаг при frac={frac_bits}")
    n = round(duration / effective[0])
    cut = int(n * transient)
    constant_step = None if method == "kd" else step
    advance, diverged, _, _, decode, store, words, load_step, fixed_step = _compile_dynamics(
        method, INT_BITS, frac_bits, constant_step, DIV_LIMIT,
    )
    settings = _encode([_raw(v, INT_BITS, frac_bits) for v in (*U0, *PARAMS)], bits)

    @njit
    def run(settings, coefficients, shifts, negatives):
        state = decode(settings, 0), decode(settings, 1), decode(settings, 2)
        params = decode(settings, 3), decode(settings, 4), decode(settings, 5)
        step_data = (load_step(coefficients, shifts, negatives, 0)
                     if fixed_step is None else fixed_step)
        raw = np.empty((n - cut + 1, 3, words), dtype=np.uint64)
        for i in range(n + 1):
            if diverged(state):
                return DIVERGED, raw[:0]
            if i >= cut:
                for c in range(3):
                    store(raw[i - cut], c, state[c])
            if i == n:
                break
            next_state = advance(state, params, step_data)
            if next_state == state:
                for c in range(3):
                    store(raw[0], c, state[c])
                return STUCK, raw[:1]
            state = next_state
        return OK, raw

    status, raw = run(settings, coefficients, shifts, negatives)
    points = decode_peaks(raw.reshape(-1, words), INT_BITS, frac_bits).reshape(-1, 3)
    return status, points


def save_portrait(method, frac_bits, status, points, *, step=H):
    fig, ax = plt.subplots(figsize=(8, 6), subplot_kw={"projection": "3d"},
                           layout="constrained")
    if status == OK:
        ax.plot(*points.T, linewidth=0.55, color="tab:blue")
    elif status == STUCK:
        ax.scatter(*points[0], color="tab:blue", s=32)
        ax.text2D(0.02, 0.96, "Неподвижное состояние", transform=ax.transAxes)
    else:
        ax.text2D(0.5, 0.55, f"Достигнут порог {DIV_LIMIT:g}",
                  ha="center", transform=ax.transAxes)

    ax.set(xlabel="x", ylabel="y", zlabel="z")
    ax.set_title(f"Sprott E · фазовый портрет · {method}\n"
                 f"frac={frac_bits}, h={step:g}, НУ={U0}")
    path = SAVE_FOLDER / method / f"Case_E_phase_{method}_{frac_bits}_frac.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"  Сохранён {path}", flush=True)


def main():
    for method in METHODS:
        for frac_bits in FRACTIONS:
            status, points = trajectory(method, frac_bits)
            save_portrait(method, frac_bits, status, points)


if __name__ == "__main__":
    main()
