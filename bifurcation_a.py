"""Бифуркационные диаграммы Sprott case E с фиксированной точкой.

Для каждого метода и параметра:
  1. эталон: тот же метод, frac = REF_FRAC;
  2. для каждого fb из FRAC_LIST: расчёт и график (эталон + текущий fb).
Файл: {save_folder}/{ось}/Case_E_{параметр}_{метод}_{fb}_frac.png
Всего графиков: len(METHODS) * len(parameters) * len(variables) * len(FRAC_LIST).
Траектории считаются параллельно в Numba. Первый вызов компилирует ядро.
Крестиками показаны неподвижные состояния численного метода при залипании.
"""
from collections import Counter
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from sprott_e.bifurcation_kernel import DIVERGED, STATUS_NAMES, STUCK, decode_peaks, integrate

# ============================================================
# Настройки
# ============================================================
METHODS = [
    "euler",
    "euler_kromer",
    "emp",
    "kd",
    "rk4"
]

CASE_NAME = "Case_E"
INT_BITS = 16
FRAC_LIST = [
    8,
    12,
    16,
    24,
    32
]
REF_FRAC = 64

H = 2.0 ** -8                 # одинаковый шаг для эталона и текущего расчёта
T = 2000.0                     # время интегрирования
U0 = (1.0, 1.0, 1.0)
START_PARAMS = (1.0, 1.0, 1.0)

TRANSIENT = 0.8               # доля траектории, отбрасываемая как переходный процесс
MAX_PEAKS = 2000
DIV_LIMIT = 100.0             # |x|,|y|,|z| больше этого значения: траектория расходится

a1_values = np.linspace(0, 5, 1000)
a2_values = np.linspace(0, 5, 1000)
a3_values = np.linspace(0, 5, 1000)

parameters = [
    ("a1", a1_values),
    ("a2", a2_values),
    ("a3", a3_values),
]

variables = [          # (индекс, имя, папка, ylim)
    (0, "x", "X", None),
    # (1, "y", "Y", None),
    # (2, "z", "Z", None),
]

save_folder = "bifurcation_plots_frac"


def scan(method_name, values, which, fb):
    """Возвращает пары для максимумов и неподвижных состояний по каждой координате."""
    started = time.perf_counter()
    status, axis, peaks, counts, stationary = integrate(
        method_name, values, which, int_bits=INT_BITS, frac_bits=fb, step=H,
        duration=T, u0=U0, start_params=START_PARAMS, transient=TRANSIENT,
        max_peaks=MAX_PEAKS, div_limit=DIV_LIMIT,
    )
    stat = Counter(STATUS_NAMES[code] for code in status)
    print(f"    {method_name} frac={fb}: {len(values)}/{len(values)}, "
          f"{dict(stat)}, {time.perf_counter() - started:.2f}s", flush=True)

    result = {}
    stuck = status == STUCK
    valid = (status != DIVERGED) & ~stuck
    stationary_axis = axis[stuck]
    for c in range(3):
        sizes = np.where(valid, np.minimum(counts[:, c], MAX_PEAKS), 0)
        p = np.repeat(axis, sizes)
        x = np.empty((int(sizes.sum()), peaks.shape[-1]), dtype=peaks.dtype)
        offset = 0
        for i in np.flatnonzero(sizes):
            size = sizes[i]
            start = counts[i, c] - size
            x[offset:offset + size] = peaks[i, c].take(
                np.arange(start, start + size), axis=0, mode="wrap",
            )
            offset += size
        maxima = p, decode_peaks(x, INT_BITS, fb)
        fixed_points = stationary_axis, decode_peaks(stationary[stuck, c], INT_BITS, fb)
        result[c] = maxima, fixed_points
    return result


# ============================================================
# График: эталон + текущая разрядность
# ============================================================
def plot_bifurcation(method, pname, params, vname, folder, ylim, fb, cur, ref):
    plt.figure(figsize=(10, 6))
    plt.grid(True, alpha=0.3)
    for (maxima, fixed_points), label, color, alpha in (
            (ref, f"Эталон frac={REF_FRAC}", "red", 0.4),
            (cur, f"frac={fb}", "blue", 0.7)):
        if maxima[1].size:
            plt.plot(*maxima, ".", color=color, alpha=alpha, linestyle="none",
                     markersize=1.5, markeredgewidth=0, label=f"{label} · максимумы")
        else:
            plt.plot([], [], color=color, linestyle="none", label=f"{label} · максимумов нет")
        if fixed_points[1].size:
            plt.plot(*fixed_points, "x", color=color, alpha=alpha, linestyle="none",
                     markersize=2.8, markeredgewidth=0.7, label=f"{label} · залипание")

    plt.xlabel(pname)
    plt.ylabel(vname)
    plt.title(f"Sprott {CASE_NAME}: {pname}, {method}, "
              f"frac={fb} vs ref={REF_FRAC}, переменная {vname}")
    plt.legend(loc="best", markerscale=3, fontsize=8)
    plt.xlim(min(params), max(params))
    if ylim is not None:
        plt.ylim(*ylim)

    os.makedirs(os.path.join(save_folder, folder), exist_ok=True)
    path = os.path.join(save_folder, folder,
                        f"{CASE_NAME}_{pname}_{method}_{fb}_frac.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Сохранён: {path}", flush=True)


# ============================================================
# Основной цикл
# ============================================================
def main():
    total = len(METHODS) * len(parameters) * len(variables) * len(FRAC_LIST)
    print(f"Ожидается графиков: {total}")

    for method in METHODS:
        print(f"\n=== Метод {method} ===")
        for pname, pvals in parameters:
            which = ("a1", "a2", "a3").index(pname)
            print(f"  Параметр {pname}: эталон frac={REF_FRAC}...")
            ref = scan(method, pvals, which, REF_FRAC)

            for fb in FRAC_LIST:
                print(f"  Параметр {pname}: frac={fb}...")
                cur = scan(method, pvals, which, fb)
                for idx, vname, folder, ylim in variables:
                    plot_bifurcation(method, pname, pvals, vname, folder,
                                     ylim, fb, cur[idx], ref[idx])

    print("\nГотово.")


if __name__ == "__main__":
    main()
