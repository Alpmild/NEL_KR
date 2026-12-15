import numpy as np

from .system import init, num, coefs

NAME_ERROR = 'Ошибка Эйлера-Крамера'


def euler_kromer(f, u0, t0, t1, h):
    """Эйлер-Кромер: каждая следующая компонента использует уже обновлённые.

    Правая часть берётся из f покомпонентно: f(u) = (fx, fy, fz),
    но x_new считается по старым y,z; y_new — по x_new и старому y;
    z_new — по x_new, y_new.
    """
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    hc = num(h)

    a1, a2, a3 = coefs()

    u = init(u0)
    traj = [u]

    for _ in range(n):
        x, y, z = u

        fx, _, _ = f(u)
        x_new = x + hc * fx

        _, fy_new, _ = f((x_new, y, z))
        y_new = y + hc * fy_new

        _, _, fz_new = f((x_new, y_new, z))
        z_new = z + hc * fz_new

        # x_new = x + hc * a1 * y * z
        # y_new = y + hc * (x_new * x_new + a2 * y)
        # z_new = z + hc * (a3 - 4 * x_new)

        u = (x_new, y_new, z_new)
        traj.append(u)
    return t, traj
