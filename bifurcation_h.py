"""Бифуркационные диаграммы Sprott case E: зависимость от шага h.

Метод задаётся переменной METHOD ниже. Формат: int=16, frac=64.
Шаги h расположены в геометрической прогрессии от min_h до max_h.
Коэффициенты системы фиксированы. Без сравнения с эталоном.

Оптимизация: все значения h интегрируются одновременно как
APyFixedArray(M, 1); максимумы ищутся онлайн без хранения траектории.
Число шагов n = T/h различается для каждого h, поэтому используется
per-element маска завершения.
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
import apytypes as apy

# ============================================================
# Выбор метода: "euler" | "euler_kromer" | "emp" | "kd" | "rk4"
# ============================================================
METHOD = "euler"

CASE_NAME = "Case_E"
INT_BITS = 16
FRAC_BITS = 64

u0 = (0.1, 0.1, 0.1)
params = (1.0, 1.0, 1.0)

min_h = 0.001
max_h = 0.6
res = 1000

T = 1000.0
transient = 0.5
MAX_PEAKS = 2000

save_folder = "step_plots_frac"

variables = [
    (0, "x", "X", (-2, 4)),
    (1, "y", "Y", (-2, 4)),
    (2, "z", "Z", (-2, 4)),
]

QUANT = apy.QuantizationMode.TRN_ZERO
OVF = apy.OverflowMode.SAT

for _, _, folder, _ in variables:
    os.makedirs(os.path.join(save_folder, folder), exist_ok=True)

i_arr = np.arange(res)
h_values = ((max_h / min_h) ** (1.0 / (res - 1))) ** i_arr * min_h


# ============================================================
# Вспомогательные функции
# ============================================================

def _cast(v):
    return v.cast(int_bits=INT_BITS, frac_bits=FRAC_BITS,
                  quantization=QUANT, overflow=OVF)


def _arr(col):
    return apy.APyFixedArray.from_float(col, int_bits=INT_BITS, frac_bits=FRAC_BITS)


def _scalar(v):
    return apy.APyFixed.from_float(v, int_bits=INT_BITS, frac_bits=FRAC_BITS)


def _f(x, y, z, a1, a2, a3, four):
    """Правая часть Sprott case E, батч (M,1)."""
    fx = _cast(a1 * y * z)
    fy = _cast(x * x - a2 * y)
    fz = _cast(a3 - four * x)
    return fx, fy, fz


# ============================================================
# Шаги методов (батч по M значениям h)
# hc, h1, h2, h6 — массивы (M,1), т.к. h различается per-element
# ============================================================

def _step_euler(x, y, z, hc, a1, a2, a3, four):
    fx, fy, fz = _f(x, y, z, a1, a2, a3, four)
    return _cast(x + hc * fx), _cast(y + hc * fy), _cast(z + hc * fz)


def _step_euler_kromer(x, y, z, hc, a1, a2, a3, four):
    fx, _, _ = _f(x, y, z, a1, a2, a3, four)
    nx = _cast(x + hc * fx)
    _, fy, _ = _f(nx, y, z, a1, a2, a3, four)
    ny = _cast(y + hc * fy)
    _, _, fz = _f(nx, ny, z, a1, a2, a3, four)
    nz = _cast(z + hc * fz)
    return nx, ny, nz


def _step_emp(x, y, z, hc, h1, a1, a2, a3, four):
    fx, fy, fz = _f(x, y, z, a1, a2, a3, four)
    mx, my, mz = _cast(x + h1 * fx), _cast(y + h1 * fy), _cast(z + h1 * fz)
    fx2, fy2, fz2 = _f(mx, my, mz, a1, a2, a3, four)
    return _cast(x + hc * fx2), _cast(y + hc * fy2), _cast(z + hc * fz2)


def _step_rk4(x, y, z, hc, h2, h6, a1, a2, a3, four):
    k1x, k1y, k1z = _f(x, y, z, a1, a2, a3, four)
    k2x, k2y, k2z = _f(_cast(x + h2 * k1x), _cast(y + h2 * k1y),
                        _cast(z + h2 * k1z), a1, a2, a3, four)
    k3x, k3y, k3z = _f(_cast(x + h2 * k2x), _cast(y + h2 * k2y),
                        _cast(z + h2 * k2z), a1, a2, a3, four)
    k4x, k4y, k4z = _f(_cast(x + hc * k3x), _cast(y + hc * k3y),
                        _cast(z + hc * k3z), a1, a2, a3, four)
    nx = _cast(x + h6 * (k1x + k2x + k2x + k3x + k3x + k4x))
    ny = _cast(y + h6 * (k1y + k2y + k2y + k3y + k3y + k4y))
    nz = _cast(z + h6 * (k1z + k2z + k2z + k3z + k3z + k4z))
    return nx, ny, nz


def _step_kd(x, y, z, h1, h2, a1, a2, a3, four, one):
    fx, _, _ = _f(x, y, z, a1, a2, a3, four)
    xm = _cast(x + h1 * fx)
    _, fy, _ = _f(xm, y, z, a1, a2, a3, four)
    ym = _cast(y + h1 * fy)
    _, _, fz = _f(xm, ym, z, a1, a2, a3, four)
    zm = _cast(z + h1 * fz)
    nz = _cast(zm + h2 * (a3 - four * xm))
    ny = _cast((ym + h2 * xm * xm) / (one + h2 * a2))
    nx = _cast(xm + h2 * (a1 * ny * nz))
    return nx, ny, nz


STEP_FUNCS = {
    "euler": _step_euler,
    "euler_kromer": _step_euler_kromer,
    "emp": _step_emp,
    "kd": _step_kd,
    "rk4": _step_rk4,
}


# ============================================================
# Сканирование по шагам h
# ============================================================

def scan():
    """Прогон выбранного метода по всем значениям h одновременно.

    Возвращает {idx_переменной: (h_repeated, peaks)}.
    """
    M = len(h_values)

    # коэффициенты фиксированы — скаляры
    a1, a2, a3 = _scalar(params[0]), _scalar(params[1]), _scalar(params[2])
    four, one = _scalar(4.0), _scalar(1.0)

    # h — массив (M,1), производные тоже массивы
    hc = _arr(h_values.reshape(M, 1))
    h1 = _arr((h_values / 2).reshape(M, 1))
    h2 = h1
    h6 = _arr((h_values / 6).reshape(M, 1))

    x = _arr(np.full((M, 1), u0[0]))
    y = _arr(np.full((M, 1), u0[1]))
    z = _arr(np.full((M, 1), u0[2]))

    # per-element число шагов и порог переходного процесса
    n_steps = np.round(T / h_values).astype(np.int64)
    cuts = np.round(n_steps * transient).astype(np.int64)
    max_n = int(n_steps.max())

    buf = np.empty((3, M, MAX_PEAKS))
    counts = np.zeros((3, M), dtype=np.int64)
    alive = np.ones(M, dtype=bool)
    finished = np.zeros(M, dtype=bool)
    prev = [None, None, None]
    prev2 = [None, None, None]

    sat_limit = 2.0 ** (INT_BITS - 1) - 2.0 ** (-FRAC_BITS)
    div_threshold = 0.99 * sat_limit

    step_func = STEP_FUNCS[METHOD]
    t_start = time.perf_counter()
    report_every = max(1, max_n // 10)

    for step in range(max_n):
        # какие элементы ещё активны на этом шаге
        active = (~finished) & alive
        if not active.any():
            break

        if METHOD in ("euler", "euler_kromer"):
            nx, ny, nz = step_func(x, y, z, hc, a1, a2, a3, four)
        elif METHOD == "emp":
            nx, ny, nz = step_func(x, y, z, hc, h1, a1, a2, a3, four)
        elif METHOD == "rk4":
            nx, ny, nz = step_func(x, y, z, hc, h2, h6, a1, a2, a3, four)
        elif METHOD == "kd":
            nx, ny, nz = step_func(x, y, z, h1, h2, a1, a2, a3, four, one)

        # онлайн-поиск максимумов только для активных элементов после cut
        past_cut = active & (step >= cuts)
        if past_cut.any():
            for c, cur in enumerate((nx, ny, nz)):
                if prev[c] is not None and prev2[c] is not None:
                    mask = (prev[c] > prev2[c]) & (prev[c] > cur) & past_cut
                    idx = np.nonzero(mask[:, 0])[0]
                    if len(idx):
                        vals = prev[c].to_numpy()[idx, 0]
                        for j, v in zip(idx, vals):
                            if counts[c, j] < MAX_PEAKS:
                                buf[c, j, counts[c, j]] = v
                                counts[c, j] += 1
                prev2[c] = prev[c]
                prev[c] = cur

        # проверка расходимости каждые 1000 шагов
        if step % 1000 == 0 and step > 0:
            xn = nx.to_numpy()[:, 0]
            yn = ny.to_numpy()[:, 0]
            zn = nz.to_numpy()[:, 0]
            diverged = ((np.abs(xn) > div_threshold) |
                        (np.abs(yn) > div_threshold) |
                        (np.abs(zn) > div_threshold))
            alive &= ~diverged

        # отмечаем завершённые элементы
        finished |= (step + 1 >= n_steps)

        x, y, z = nx, ny, nz

        if step % report_every == 0 and step > 0:
            elapsed = time.perf_counter() - t_start
            eta = elapsed / step * (max_n - step)
            print(f"  {METHOD}  step {step:>8d}/{max_n}  "
                  f"alive={alive.sum():3d}/{M}  "
                  f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

    result = {}
    for c in range(3):
        hh = np.concatenate([np.full(counts[c, k], h_values[k]) for k in range(M)])
        xv = np.concatenate([buf[c, k, :counts[c, k]] for k in range(M)])
        result[c] = (hh, xv)
    return result


# ============================================================
# График
# ============================================================

def plot_vs_step(var_name, folder, ylim, mh, mx):
    plt.figure(figsize=(10, 6))
    plt.grid(True, alpha=0.3, which="both")

    if len(mx) > 0:
        plt.plot(mh, mx, color="blue", marker=".", linestyle="none",
                 markersize=1.5, markeredgewidth=0, label=METHOD)

    plt.xscale("log")
    plt.xlabel("Шаг h")
    plt.ylabel(f"Максимумы {var_name}")
    plt.title(f"Sprott {CASE_NAME}: {METHOD}, зависимость от шага h "
              f"(int={INT_BITS}, frac={FRAC_BITS}), переменная {var_name}")
    plt.legend(loc="best", markerscale=6)
    plt.xlim(min_h, max_h)
    plt.ylim(*ylim)

    filepath = os.path.join(save_folder, folder,
                            f"{CASE_NAME}_step_{METHOD}.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Сохранён: {filepath}")


# ============================================================
# Запуск
# ============================================================

if __name__ == "__main__":
    print(f"Метод: {METHOD}, int={INT_BITS}, frac={FRAC_BITS}")
    print(f"h: {min_h} .. {max_h}, {res} точек, T={T}")

    res_all = scan()
    for idx, vname, folder, ylim in variables:
        mh, mx = res_all[idx]
        plot_vs_step(vname, folder, ylim, mh, mx)

    print("\nГотово.")
