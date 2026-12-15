"""Бифуркационные диаграммы Sprott case E при разной разрядности дробной части.

Метод фиксирован: Euler. Целая часть всегда 16 бит, дробная перебирается:
8, 12, 16, 24, 32. Эталон — тот же Euler с 64 битами дробной части.

Оптимизация (замена numba, несовместимого с apytypes):
  * все значения параметра интегрируются ОДНОВРЕМЕННО как APyFixedArray(M, 1)
    — один C++ вызов на операцию вместо M Python-вызовов;
  * максимумы ищутся онлайн (prev/prev2), траектория не хранится;
  * расходимость отслеживается по достижению предела насыщения формата.
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import apytypes as apy

# ============================================================
# Настройки
# ============================================================

METHOD_NAME = "Euler"
CASE_NAME = "Case_E"

INT_BITS = 16
FRAC_LIST = [8, 12]
REF_FRAC = 64

h = 0.001
u0 = (0.1, 0.1, 0.1)
start_params = (1.0, 1.0, 1.0)

N = 2_000_000
transient = 0.6
MAX_PEAKS = 2000

a1_values = np.linspace(0, 5, 1000)
a2_values = np.linspace(0, 5, 1000)
a3_values = np.linspace(0, 5, 1000)

parameters = [
    ("a1", a1_values),
    ("a2", a2_values),
    ("a3", a3_values),
]

variables = [
    (0, "x", "X", (-2, 6)),
    # (1, "y", "Y", (-2, 4)),
    # (2, "z", "Z", (-2, 4)),
]

save_folder = "bifurcation_plots_frac"

QUANT = apy.QuantizationMode.TRN_ZERO
OVF = apy.OverflowMode.SAT

for _, _, folder, _ in variables:
    os.makedirs(os.path.join(save_folder, folder), exist_ok=True)


# ============================================================
# Векторизованный Euler на APyFixedArray
# ============================================================

def _cast(v, ib, fb):
    return v.cast(int_bits=ib, frac_bits=fb, quantization=QUANT, overflow=OVF)


def scan_euler(values, which, frac_bits):
    """Прогон Euler по всем значениям параметра одновременно.

    Состояние — три столбца APyFixedArray(M, 1). Коэффициенты системы
    Sprott case E:
        x' = a1*y*z
        y' = x*x - a2*y
        z' = a3 - 4*x
    Возвращает {idx: (param_values_repeated, peaks)}.
    """
    ib = INT_BITS
    fb = frac_bits
    M = len(values)

    # коэффициенты: сканируемый — массив (M,1), остальные — скаляры
    a1_arr = np.full((M, 1), start_params[0])
    a2_arr = np.full((M, 1), start_params[1])
    a3_arr = np.full((M, 1), start_params[2])
    if which == 0:
        a1_arr[:, 0] = values
    elif which == 1:
        a2_arr[:, 0] = values
    else:
        a3_arr[:, 0] = values

    a1 = apy.APyFixedArray.from_float(a1_arr, int_bits=ib, frac_bits=fb)
    a2 = apy.APyFixedArray.from_float(a2_arr, int_bits=ib, frac_bits=fb)
    a3 = apy.APyFixedArray.from_float(a3_arr, int_bits=ib, frac_bits=fb)

    hc = apy.APyFixed.from_float(h, int_bits=ib, frac_bits=fb)
    four = apy.APyFixed.from_float(4.0, int_bits=ib, frac_bits=fb)

    x = apy.APyFixedArray.from_float(np.full((M, 1), u0[0]), int_bits=ib, frac_bits=fb)
    y = apy.APyFixedArray.from_float(np.full((M, 1), u0[1]), int_bits=ib, frac_bits=fb)
    z = apy.APyFixedArray.from_float(np.full((M, 1), u0[2]), int_bits=ib, frac_bits=fb)

    cut = int(round(N * transient))
    buf = np.empty((3, M, MAX_PEAKS))
    counts = np.zeros((3, M), dtype=np.int64)
    alive = np.ones(M, dtype=bool)

    prev = [None, None, None]
    prev2 = [None, None, None]

    # порог расходимости:SAT не даёт выйти за предел формата,
    # поэтому считаем разошедшимся то, что упёрлось в потолок
    sat_limit = 2.0 ** (ib - 1) - 2.0 ** (-fb)
    div_threshold = 0.99 * sat_limit

    t_start = time.perf_counter()
    report_every = max(1, N // 10)

    for step in range(N):
        # f(u) для case E, всё батчем (M,1)
        fx = _cast(a1 * y * z, ib, fb)
        fy = _cast(x * x - a2 * y, ib, fb)
        fz = _cast(a3 - four * x, ib, fb)

        # Euler: u += h * f(u)
        nx = _cast(x + hc * fx, ib, fb)
        ny = _cast(y + hc * fy, ib, fb)
        nz = _cast(z + hc * fz, ib, fb)

        # онлайн-поиск максимумов после переходного процесса
        if step >= cut:
            for c, cur in enumerate((nx, ny, nz)):
                if prev[c] is not None and prev2[c] is not None:
                    mask = (prev[c] > prev2[c]) & (prev[c] > cur) & alive
                    idx = np.nonzero(mask[:, 0])[0]
                    if len(idx):
                        vals = prev[c].to_numpy()[idx, 0]
                        for j, v in zip(idx, vals):
                            if counts[c, j] < MAX_PEAKS:
                                buf[c, j, counts[c, j]] = v
                                counts[c, j] += 1
                prev2[c] = prev[c]
                prev[c] = cur

        # проверка расходимости каждые 1000 шагов (дёшево через to_numpy)
        if step % 1000 == 0 and step > 0:
            xn = nx.to_numpy()[:, 0]
            yn = ny.to_numpy()[:, 0]
            zn = nz.to_numpy()[:, 0]
            diverged = (np.abs(xn) > div_threshold) | \
                       (np.abs(yn) > div_threshold) | \
                       (np.abs(zn) > div_threshold)
            alive &= ~diverged

        x, y, z = nx, ny, nz

        if step % report_every == 0 and step > 0:
            elapsed = time.perf_counter() - t_start
            eta = elapsed / step * (N - step)
            print(f"    frac={fb:2d}  step {step:>8d}/{N}  "
                  f"alive={alive.sum():3d}/{M}  "
                  f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

    result = {}
    for c in range(3):
        p = np.concatenate([np.full(counts[c, k], values[k]) for k in range(M)])
        xv = np.concatenate([buf[c, k, :counts[c, k]] for k in range(M)])
        result[c] = (p, xv)
    return result


# ============================================================
# Построение графиков
# ============================================================

def plot_bifurcation(parameter_name, params, var_name, folder, ylim,
                     frac_results, ref_result):
    """Один график: все дробные разрядности + эталон 64 бит."""
    plt.figure(figsize=(12, 7))
    plt.grid(True, alpha=0.3)

    dot = dict(marker=".", linestyle="none", markersize=1.5, markeredgewidth=0)

    # эталон снизу
    rp, rx = ref_result
    if len(rx) > 0:
        plt.plot(rp, rx, color="red", alpha=0.4,
                 label=f"{METHOD_NAME} ref (frac={REF_FRAC})", **dot)

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(FRAC_LIST)))
    for (fb, res), col in zip(frac_results, colors):
        mp, mx = res
        if len(mx) > 0:
            plt.plot(mp, mx, color=col, alpha=0.7,
                     label=f"frac={fb}", **dot)

    plt.xlabel(parameter_name)
    plt.ylabel(f"Экстремумы {var_name}")
    plt.title(f"Sprott {CASE_NAME}: {parameter_name}, {METHOD_NAME}, "
              f"переменная {var_name} (int={INT_BITS})")
    plt.legend(loc="best", markerscale=6, fontsize=8)
    plt.xlim(min(params), max(params))
    plt.ylim(*ylim)

    filepath = os.path.join(save_folder, folder,
                            f"{CASE_NAME}_{parameter_name}_{METHOD_NAME}_frac.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  График сохранён: {filepath}")


# ============================================================
# Основной цикл
# ============================================================

if __name__ == "__main__":
    for which, (parameter_name, params) in enumerate(parameters):
        print(f"\n=== Параметр {parameter_name} ===")

        print(f"  Эталон {METHOD_NAME} frac={REF_FRAC}...")
        ref_all = scan_euler(params, which, REF_FRAC)

        frac_all = []
        for fb in FRAC_LIST:
            print(f"  {METHOD_NAME} frac={fb}...")
            res = scan_euler(params, which, fb)
            frac_all.append((fb, res))

        for idx, var_name, folder, ylim in variables:
            frac_results = [(fb, r[idx]) for fb, r in frac_all]
            plot_bifurcation(parameter_name, params, var_name, folder, ylim,
                             frac_results, ref_all[idx])

    print("\nПостроение всех бифуркационных диаграмм завершено.")
