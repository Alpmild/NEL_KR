import numpy as np

from .system import init, num, axpy

NAME_ERROR = "Ошибка RK4 ‖u_h − u_{h/2}‖"


def rk4(f, u0, t0, t1, h):
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    hc, h2, h6 = num(h), num(h / 2), num(h / 6)

    u = init(u0)
    traj = [u]
    for _ in range(n):
        k1 = f(u)
        k2 = f(axpy(u, h2, k1))
        k3 = f(axpy(u, h2, k2))
        k4 = f(axpy(u, hc, k3))
        u = tuple(
            ui + (k1i + k2i + k2i + k3i + k3i + k4i) * h6
            for ui, k1i, k2i, k3i, k4i in zip(u, k1, k2, k3, k4)
        )
        traj.append(u)
    return t, traj
