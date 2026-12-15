import numpy as np

from .system import init, num, axpy

NAME_ERROR = 'Ошибка EMP'


def emp(f, u0, t0, t1, h):
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    hc, h1 = num(h), num(h / 2)

    u = init(u0)
    traj = [u]
    for _ in range(n):
        mid = axpy(u, h1, f(u))
        u = axpy(u, hc, f(mid))
        traj.append(u)
    return t, traj
