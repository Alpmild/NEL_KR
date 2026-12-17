"""Бифуркационные диаграммы Sprott case E в FixedNum.

Для каждого метода и параметра:
  1. эталон: тот же метод, frac = REF_FRAC;
  2. для каждого fb из FRAC_LIST: расчёт и график (эталон + текущий fb).
Файл: {save_folder}/{ось}/Case_E_{параметр}_{метод}_{fb}_frac.png
Всего графиков: len(METHODS) * len(parameters) * len(variables) * len(FRAC_LIST).
"""
import importlib
from collections import Counter
import os
import time
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Настройки
# ============================================================
# имя метода -> (модуль в пакете sprott_e, функция). Поправьте под свои файлы.
METHOD_IMPORTS = {
    "euler":        ("sprott_e.Euler",       "euler"),
    "euler_kromer": ("sprott_e.EulerKromer", "euler_kromer"),
    "emp":          ("sprott_e.EMP",         "emp"),
    "kd":           ("sprott_e.KD",          "kd"),
    "rk4":          ("sprott_e.RK4",         "rk4"),
}
METHODS = [
    # "euler",
    "euler_kromer",
    "emp",
    "kd",
    "rk4"
]

CASE_NAME = "Case_E"
INT_BITS = 16
FRAC_LIST = [8, 12, 16, 24, 32]
REF_FRAC = 64

H = 2.0 ** -8                 # одинаковый шаг для эталона и текущего расчёта
T = 2000.0                     # время счёта (см. замечание про скорость)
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
N_PROC = os.cpu_count()


# ============================================================
# Расчёт одной точки (выполняется в процессе-воркере)
# ============================================================
def _load_method(name):
    mod, func = METHOD_IMPORTS[name]
    return getattr(importlib.import_module(mod), func)


def _run_point(task):
    """Одна траектория целиком в FixedNum."""
    method_name, fb, which, k, value = task

    from sprott_e.system import set_format, num, coefs, make_f
    set_format(INT_BITS, fb)

    # шаг и параметры системы: FixedNum в формате (INT_BITS, fb)
    h = num(H)
    assert float(h) == H, f"h не представим точно при frac={fb}"

    p = list(START_PARAMS)
    p[which] = value
    P = coefs(*p)                        # (a1, a2, a3) как FixedNum
    f = make_f(P)

    method = _load_method(method_name)
    # метод принимает h числом и сам делает num(H), это то же значение, что и h выше
    _, traj = method(f, U0, 0.0, T, H)   # traj: список кортежей FixedNum

    param_q = float(P[which])            # квантованное значение параметра для оси x
    limit = num(DIV_LIMIT)

    # расходимость: сравнение в FixedNum
    if any(abs(v) >= limit for u in traj for v in u):
        return k, "diverged", param_q, [[], [], []]

    seg = traj[int(round(len(traj) * TRANSIENT)):]

    # залипание: последние состояния совпадают
    last = seg[-1]
    if all(all(a == b for a, b in zip(u, last)) for u in seg[-50:]):
        return k, "stuck", param_q, [[], [], []]

    # пики: сравнение FixedNum, во float только сохраняемое значение
    peaks = [[], [], []]
    for c in range(3):
        for i in range(1, len(seg) - 1):
            a, b, nxt = seg[i - 1][c], seg[i][c], seg[i + 1][c]
            if b > a and b >= nxt:
                peaks[c].append(float(b))
        peaks[c] = peaks[c][-MAX_PEAKS:]

    status = "ok" if peaks[0] else "no_peaks"
    return k, status, param_q, peaks


def scan(pool, method_name, values, which, fb):
    """Диаграмма для всех значений параметра -> {переменная: (param, peaks)}."""
    from collections import Counter
    tasks = [(method_name, fb, which, k, float(v)) for k, v in enumerate(values)]
    per_var = [([], []) for _ in range(3)]
    stat = Counter()
    t0 = time.perf_counter()

    for done, (k, status, param_q, peaks) in enumerate(
            pool.imap_unordered(_run_point, tasks), 1):
        stat[status] += 1
        for c in range(3):
            per_var[c][0].append(np.full(len(peaks[c]), param_q))
            per_var[c][1].append(np.asarray(peaks[c], dtype=float))
        if done % max(1, len(tasks) // 10) == 0:
            print(f"    {method_name} frac={fb}: {done}/{len(tasks)}, "
                  f"{dict(stat)}, {time.perf_counter() - t0:.0f}s", flush=True)

    result = {}
    for c in range(3):
        p, x = per_var[c]
        result[c] = (np.concatenate(p), np.concatenate(x))
    return result


# ============================================================
# График: эталон + текущая разрядность
# ============================================================
def plot_bifurcation(method, pname, params, vname, folder, ylim, fb, cur, ref):
    mp, mx = cur
    rp, rx = ref
    dot = dict(marker=".", linestyle="none", markersize=1.5, markeredgewidth=0)

    plt.figure(figsize=(10, 6))
    plt.grid(True, alpha=0.3)
    if len(rx):
        plt.plot(rp, rx, color="red", alpha=0.4,
                 label=f"{method} ref (frac={REF_FRAC})", **dot)
    if len(mx):
        plt.plot(mp, mx, color="blue", alpha=0.7,
                 label=f"{method} frac={fb}", **dot)

    plt.xlabel(pname)
    plt.ylabel(f"Экстремумы {vname}")
    plt.title(f"Sprott {CASE_NAME}: {pname}, {method}, "
              f"frac={fb} vs ref={REF_FRAC}, переменная {vname}")
    plt.legend(loc="best", markerscale=6, fontsize=8)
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
if __name__ == "__main__":
    total = len(METHODS) * len(parameters) * len(variables) * len(FRAC_LIST)
    print(f"Ожидается графиков: {total}")

    with Pool(N_PROC) as pool:
        for method in METHODS:
            print(f"\n=== Метод {method} ===")
            for which, (pname, pvals) in enumerate(parameters):
                print(f"  Параметр {pname}: эталон frac={REF_FRAC}...")
                ref = scan(pool, method, pvals, which, REF_FRAC)

                for fb in FRAC_LIST:
                    print(f"  Параметр {pname}: frac={fb}...")
                    try:
                        cur = scan(pool, method, pvals, which, fb)
                        for idx, vname, folder, ylim in variables:
                            plot_bifurcation(method, pname, pvals, vname, folder,
                                             ylim, fb, cur[idx], ref[idx])
                    except Exception as e:
                        print(f"Ошибка: {pname} frac={fb}: {e}")

    print("\nГотово.")