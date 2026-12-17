from __future__ import annotations

import numpy as np

from .FixedNum import FixedNum

INT_BITS = 8
FRAC_BITS = 24


def set_format(int_bits: int, frac_bits: int):
    """Задать рабочий формат для всех последующих вызовов."""
    global INT_BITS, FRAC_BITS
    INT_BITS, FRAC_BITS = int_bits, frac_bits


def num(x, int_bits=None, frac_bits=None) -> FixedNum:
    return FixedNum(x, INT_BITS if int_bits is None else int_bits,
                    FRAC_BITS if frac_bits is None else frac_bits)


def init(u0, int_bits=None, frac_bits=None):
    return tuple(num(v, int_bits, frac_bits) for v in u0)


def coefs(a1=1.0, a2=1.0, a3=1.0, int_bits=None, frac_bits=None):
    return (num(a1, int_bits, frac_bits),
            num(a2, int_bits, frac_bits),
            num(a3, int_bits, frac_bits))


def make_f(p=None, int_bits=None, frac_bits=None):
    """Правая часть Sprott case E: p = (a1, a2, a3)."""
    if p is None:
        p = coefs(int_bits=int_bits, frac_bits=frac_bits)
    a1, a2, a3 = p

    def case_e(u):
        x, y, z = u
        return (a1 * y * z,
                x * x - a2 * y,
                a3 - 4 * x)

    return case_e


def axpy(u, a, k):
    return tuple(ui + ki * a for ui, ki in zip(u, k))


def to_numpy(traj) -> np.ndarray:
    return np.array([[float(v) for v in u] for u in traj])