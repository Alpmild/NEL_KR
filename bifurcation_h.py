"""Бифуркационные диаграммы Sprott case E по шагу интегрирования.

Формула сетки взята из lab2/2.py. На оси h откладывается исходное
значение сетки, в численном методе используются квантованные h, h/2 и h/6.
Траектории считаются параллельно, максимумы отбираются по ходу интегрирования.
На каждом графике показаны выбранная разрядность и эталон того же метода.
"""
import os
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from sprott_e.bifurcation_kernel import (
    METHODS, NO_PEAKS, OK, STATUS_NAMES, STUCK, decode_peaks, integrate_steps,
)


CASE_NAME = "Case_E"
INT_BITS = 16
FRAC_LIST = (8, 12, 16, 24, 32)
REF_FRAC = 64

u0 = (1.0, 1.0, 1.0)
params = (1.0, 1.0, 1.0)

min_h = 0.001
max_h = 0.6
res = 1000

T = 1000.0
transient = 0.5
MAX_PEAKS = 2000
DIV_LIMIT = 0.99 * (2.0 ** (INT_BITS - 1) - 2.0 ** -REF_FRAC)

save_folder = "step_plots_frac"
# Одинаковое окно для эталона и всех разрядностей, как в lab2/2.py.
# Точки за его пределами исключаются при построении диаграммы.
variables = [
    (0, "x", "X", (0, 3)),
    # (1, "y", "Y", (-2, 4)),
    # (2, "z", "Z", (-2, 4)),
]

i_arr = np.arange(res)
h_values = ((max_h / min_h) ** (1.0 / (res - 1))) ** i_arr * min_h


def scan(method, frac_bits):
    """Возвращает максимумы и состояния залипания по каждой координате."""
    started = time.perf_counter()
    status, peaks, counts, stationary = integrate_steps(
        method, h_values, int_bits=INT_BITS, frac_bits=frac_bits, duration=T,
        u0=u0, params=params, transient=transient, max_peaks=MAX_PEAKS, div_limit=DIV_LIMIT,
    )
    stat = Counter(STATUS_NAMES[code] for code in status)
    print(f"  frac={frac_bits}: {dict(stat)}, {time.perf_counter() - started:.2f}s", flush=True)

    result = {}
    stuck = status == STUCK
    valid = (status == OK) | (status == NO_PEAKS)
    for c, _, _, _ in variables:
        sizes = np.where(valid, counts[:, c], 0)
        used = np.arange(MAX_PEAKS)[None, :] < sizes[:, None]
        maxima = np.repeat(h_values, sizes), decode_peaks(peaks[:, c][used], INT_BITS, frac_bits)
        fixed_points = h_values[stuck], decode_peaks(stationary[stuck, c], INT_BITS, frac_bits)
        result[c] = maxima, fixed_points
    return result


def plot_vs_step(method, var_name, folder, ylim, frac_bits, current, reference):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.grid(True, alpha=0.3, which="both")
    excluded = {}
    for data, label, color, alpha in (
            (reference, f"Эталон frac={REF_FRAC}", "red", 0.4),
            (current, f"frac={frac_bits}", "blue", 0.65)):
        excluded[label] = 0
        maxima, fixed_points = data
        for (steps, values), marker, kind, size, edge in (
                (maxima, ".", "максимумы", 1.5, 0),
                (fixed_points, "x", "залипание", 2.8, 0.7)):
            keep = np.isfinite(values)
            if ylim is not None:
                keep &= (ylim[0] <= values) & (values <= ylim[1])
            excluded[label] += values.size - np.count_nonzero(keep)
            if np.any(keep):
                ax.plot(steps[keep], values[keep], marker=marker, linestyle="none",
                        color=color, alpha=alpha, markersize=size, markeredgewidth=edge,
                        label=f"{label} · {kind}")
            elif kind == "максимумы":
                message = "максимумы вне окна" if values.size else "максимумов нет"
                ax.plot([], [], linestyle="none", label=f"{label} · {message}")
    ax.legend(loc="best", markerscale=3)

    ax.set_xscale("log")
    ax.set_xlabel("Шаг h")
    ax.set_ylabel(var_name)
    ax.set_title(f"Sprott {CASE_NAME} по шагу: {method} "
                 f"frac={frac_bits} vs ref={REF_FRAC}")
    ax.set_xlim(min_h, max_h)
    if ylim is not None:
        ax.set_ylim(*ylim)

    os.makedirs(os.path.join(save_folder, folder), exist_ok=True)
    path = os.path.join(save_folder, folder, f"{CASE_NAME}_step_{method}_{frac_bits}_frac.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}", flush=True)
    if any(excluded.values()):
        print(f"    Исключено из отображения ({var_name}): {excluded}", flush=True)


def main():
    print(f"h: {min_h} .. {max_h}, {res} точек, T={T}", flush=True)
    for method in METHODS:
        print(f"\n=== {method}, int={INT_BITS} ===", flush=True)
        reference = scan(method, REF_FRAC)
        for frac_bits in FRAC_LIST:
            current = scan(method, frac_bits)
            for idx, var_name, folder, ylim in variables:
                plot_vs_step(method, var_name, folder, ylim, frac_bits,
                             current[idx], reference[idx])


if __name__ == "__main__":
    main()
