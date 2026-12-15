import numpy as np

from .system import init, num, axpy

NAME_ERROR = 'Ошибка Эйлера'


def euler(f, u0, t0, t1, h):
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    hc = num(h)

    u = init(u0)
    traj = [u]
    for _ in range(n):
        u = axpy(u, hc, f(u))
        traj.append(u)
    return t, traj
