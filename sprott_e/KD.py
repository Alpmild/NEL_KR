import numpy as np

from .system import init, num, coefs

NAME_ERROR = 'Ошибка KD'


def kd(f, u0, t0, t1, h, s=0.5):
    """Композиционный метод: прямой явный полушаг h1 + обратный полушаг h2.

    Обратный шаг для Sprott P решается аналитически:
        z_new = z_m + h2*c*(x_m + y_m)
        y_new = (y_m - h2*x_m) / (1 - h2*a2*y_m)
        x_new = x_m + h2*(a1*y_new + z_new)
    где (x_m, y_m, z_m) — состояние после прямого полушага.
    Коэффициенты a1, a2, c извлекаются из f пробным вызовом в нуле.
    """
    n = int((t1 - t0) / h)
    t = t0 + h * np.arange(n + 1)
    h1, h2 = num(h * s), num(h * (1 - s))

    u = init(u0)

    a1, a2, a3 = coefs()
    one = num(1.0)

    traj = [u]
    for _ in range(n):
        x, y, z = u

        # прямой полушаг h1 (явный Эйлер-Кромер)
        fx, fy, fz = f(u)
        x_m = x + h1 * fx
        _, fy_m, _ = f((x_m, y, z))
        y_m = y + h1 * fy_m
        _, _, fz_m = f((x_m, y_m, z))
        z_m = z + h1 * fz_m

        # обратный полушаг h2 (аналитическое решение)
        z_new = z_m + h2 * (a3 - 4 * x_m)
        y_new = (y_m + h2 * x_m * x_m) / (one + h2 * a2)
        x_new = x_m + h2 * (a1 * y_new * z_new)

        u = (x_new, y_new, z_new)
        traj.append(u)
    return t, traj
