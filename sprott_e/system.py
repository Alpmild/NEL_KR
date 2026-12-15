"""
Sprott case P в арифметике с фиксированной точкой (FixedNum).

    x' = a*y + z
    y' = b*y^2 - x
    z' = c*(x + y)

Классический хаотический режим: a = 2.7, b = 1, c = 1.
Все числа внутри системы — FixedNum одного формата.
"""

from __future__ import annotations

import numpy as np

from .FixedNum import FixedNum

INT_BITS = 8
FRAC_BITS = 24


def num(x, int_bits: int = INT_BITS, frac_bits: int = FRAC_BITS) -> FixedNum:
    """Скаляр/константа в рабочем формате."""
    return FixedNum(x, int_bits, frac_bits)


def init(u0, int_bits: int = INT_BITS, frac_bits: int = FRAC_BITS):
    """u0 = (x0, y0, z0) -> кортеж из трёх FixedNum."""
    return tuple(num(v, int_bits, frac_bits) for v in u0)


def coefs(a1=1.0, a2=1.0, a3=1.0, int_bits: int = INT_BITS, frac_bits: int = FRAC_BITS):
    """Коэффициенты системы -> кортеж FixedNum."""
    return (num(a1, int_bits, frac_bits),
            num(a2, int_bits, frac_bits),
            num(a3, int_bits, frac_bits))


def make_f(p=None, int_bits: int = INT_BITS, frac_bits: int = FRAC_BITS):
    """Правая часть f(u) для интерфейса как в lab1.

    p = (a, b, c); по умолчанию классические коэффициенты Sprott P.
    Возвращает кортеж FixedNum того же формата, что и u.
    """
    if p is None:
        p = coefs(int_bits=int_bits, frac_bits=frac_bits)
    a1, a2, a3 = p

    # def case_p(u):
    #     x, y, z = u
    #     return (y * a + z,
    #             y * y * b - x,
    #             c * (x + y))
    def case_e(u):
        x, y, z = u
        return (
            a1 * y * z,
            x * x - a2 * y,
            a3 - 4 * x)

    return case_e


def axpy(u, a, k):
    """u + a*k покомпонентно; результат наследует формат u."""
    return tuple(ui + ki * a for ui, ki in zip(u, k))


def to_numpy(traj) -> np.ndarray:
    """list[(x,y,z)] из FixedNum -> float-массив (n+1, 3) для графиков."""
    return np.array([[float(v) for v in u] for u in traj])
