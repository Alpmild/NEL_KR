"""Бифуркационные диаграммы Sprott case E для одного выбранного метода.

Метод задаётся переменной METHOD ниже. Формат: int=16, frac=64.
Строятся 3 диаграммы (перебор a1, a2, a3), каждая по всем трём переменным x, y, z.
Без сравнения с другими методами / разрядностями.

Оптимизация: все значения параметра интегрируются одновременно как
APyFixedArray(M, 1); максимумы ищутся онлайн без хранения траектории.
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

h = 0.001
u0 = (1, 1, 1)
start_params = (1.0, 1.0, 1.0)

N = 2_000_000
transient = 0.8
MAX_PEAKS = 2000

DIV_LIMIT = 2000.0
CHECK_EVERY = 10000

a1_values = np.linspace(0, 5, 100)
a2_values = np.linspace(0, 5, 100)
a3_values = np.linspace(0, 5, 100)

parameters = [
    # ("a1", a1_values),
    ("a2", a2_values),
    # ("a3", a3_values),
]

variables = [
    (0, "x", "X", None),
    (1, "y", "Y", None),
    (2, "z", "Z", None),
]

save_folder = "bifurcation_single"

QUANT = apy.QuantizationMode.TRN_ZERO
OVF = apy.OverflowMode.SAT

for _, _, folder, _ in variables:
    os.makedirs(os.path.join(save_folder, folder), exist_ok=True)


# ============================================================
# Вспомогательные функции
# ============================================================

def _cast(v):
    return v.cast(int_bits=INT_BITS, frac_bits=FRAC_BITS,
                  quantization=QUANT, overflow=OVF)


def _arr(col):
    """numpy (M,1) -> APyFixedArray в рабочем формате."""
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
# Шаги методов (батч по M параметрам)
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
    # прямой полушаг (Эйлер-Кромер)
    fx, _, _ = _f(x, y, z, a1, a2, a3, four)
    xm = _cast(x + h1 * fx)
    _, fy, _ = _f(xm, y, z, a1, a2, a3, four)
    ym = _cast(y + h1 * fy)
    _, _, fz = _f(xm, ym, z, a1, a2, a3, four)
    zm = _cast(z + h1 * fz)
    # обратный полушаг (аналитически для case E)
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
# Сканирование
# ============================================================

def scan(values, which):
    """Прогон выбранного метода по всем значениям параметра одновременно.

    Возвращает {idx_переменной: (param_repeated, peaks)}.
    """
    M = len(values)

    a1c = np.full((M, 1), start_params[0])
    a2c = np.full((M, 1), start_params[1])
    a3c = np.full((M, 1), start_params[2])
    if which == 0:
        a1c[:, 0] = values
    elif which == 1:
        a2c[:, 0] = values
    else:
        a3c[:, 0] = values

    a1, a2, a3 = _arr(a1c), _arr(a2c), _arr(a3c)
    hc, h1, h2, h6 = _scalar(h), _scalar(h / 2), _scalar(h / 2), _scalar(h / 6)
    four, one = _scalar(4.0), _scalar(1.0)

    x = _arr(np.full((M, 1), u0[0]))
    y = _arr(np.full((M, 1), u0[1]))
    z = _arr(np.full((M, 1), u0[2]))

    cut = int(round(N * transient))
    buf = np.empty((3, M, MAX_PEAKS))
    counts = np.zeros((3, M), dtype=np.int64)
    alive = np.ones(M, dtype=bool)
    prev = [None, None, None]
    prev2 = [None, None, None]

    # sat_limit = 2.0 ** (INT_BITS - 1) - 2.0 ** (-FRAC_BITS)
    # div_threshold = 0.99 * sat_limit

    div_threshold = DIV_LIMIT

    step_func = STEP_FUNCS[METHOD]
    t_start = time.perf_counter()
    # report_every = max(1, N // 10)
    report_every = CHECK_EVERY

    for step in range(N):
        if METHOD == "euler":
            nx, ny, nz = step_func(x, y, z, hc, a1, a2, a3, four)
        elif METHOD == "euler_kromer":
            nx, ny, nz = step_func(x, y, z, hc, a1, a2, a3, four)
        elif METHOD == "emp":
            nx, ny, nz = step_func(x, y, z, hc, h1, a1, a2, a3, four)
        elif METHOD == "rk4":
            nx, ny, nz = step_func(x, y, z, hc, h2, h6, a1, a2, a3, four)
        elif METHOD == "kd":
            nx, ny, nz = step_func(x, y, z, h1, h2, a1, a2, a3, four, one)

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

        if step % 1000 == 0 and step > 0:
            xn = nx.to_numpy()[:, 0]
            yn = ny.to_numpy()[:, 0]
            zn = nz.to_numpy()[:, 0]
            diverged = ((np.abs(xn) > div_threshold) |
                        (np.abs(yn) > div_threshold) |
                        (np.abs(zn) > div_threshold))
            alive &= ~diverged

        x, y, z = nx, ny, nz

        if step % report_every == 0 and step > 0:
            elapsed = time.perf_counter() - t_start
            eta = elapsed / step * (N - step)
            print(f"  {METHOD}  step {step:>8d}/{N}  "
                  f"alive={alive.sum():3d}/{M}  "
                  f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

    result = {}
    for c in range(3):
        p = np.concatenate([np.full(counts[c, k], values[k]) for k in range(M)])
        xv = np.concatenate([buf[c, k, :counts[c, k]] for k in range(M)])
        result[c] = (p, xv)

    xn, yn, zn = (v.to_numpy()[:, 0] for v in (x, y, z))
    sel = (counts[0] == 0) & alive
    for a, xx, yy, zz in zip(values[sel], xn[sel], yn[sel], zn[sel]):
        print(f"a1={a:.4f}  x={xx:.6f}  y={yy:.6f}  z={zz:.6f}")

    # print("alive:", alive.sum(), "из", M)
    # no_peaks = values[counts[0] == 0]
    # print("a1 без пиков по x:", no_peaks)
    # print("из них живых:", values[(counts[0] == 0) & alive])

    return result


# ============================================================
# График
# ============================================================

def plot_one(parameter_name, params, var_name, folder, ylim, mp, mx):
    plt.figure(figsize=(10, 6))
    plt.grid(True, alpha=0.3)

    if len(mx) > 0:
        plt.plot(mp, mx, color="blue", marker=".", linestyle="none",
                 markersize=1.5, markeredgewidth=0, label=METHOD)

    plt.xlabel(parameter_name)
    plt.ylabel(f"Экстремумы {var_name}")
    plt.title(f"Sprott {CASE_NAME}: {parameter_name}, {METHOD} "
              f"(int={INT_BITS}, frac={FRAC_BITS}), переменная {var_name}")
    plt.legend(loc="best", markerscale=6)
    plt.xlim(min(params), max(params))
    if ylim is not None:
        plt.ylim(*ylim)

    filepath = os.path.join(save_folder, folder,
                            f"{CASE_NAME}_{parameter_name}_{METHOD}.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Сохранён: {filepath}")


# ============================================================
# Запуск
# ============================================================

if __name__ == "__main__":
    print(f"Метод: {METHOD}, int={INT_BITS}, frac={FRAC_BITS}")

    for which, (pname, pvals) in enumerate(parameters):
        print(f"\n=== Параметр {pname} ===")
        res = scan(pvals, which)
        for idx, vname, folder, ylim in variables:
            mp, mx = res[idx]
            plot_one(pname, pvals, vname, folder, ylim, mp, mx)

    print("\nГотово.")
