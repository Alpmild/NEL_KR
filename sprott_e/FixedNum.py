from __future__ import annotations
import apytypes as apy


ROUND_MODE = apy.QuantizationMode.TRN_ZERO
OVERFLOW_MODE = apy.OverflowMode.SAT



class FixedNum:
    """
    Обёртка над APyFixed с автоматическим приведением к целевому формату
    после каждой арифметической операции.

    Параметры формата задаются один раз при создании экземпляра
    и наследуются всеми результатами операций.
    """

    __slots__ = ("_val", "_int_bits", "_frac_bits", "_mode", "_round")

    def __init__(self, value: float | int | apy.APyFixed | FixedNum, int_bits: int, frac_bits: int):
        self._int_bits = int_bits
        self._frac_bits = frac_bits

        if isinstance(value, FixedNum):
            raw = value._val
        elif isinstance(value, apy.APyFixed):
            raw = value
        else:
            raw = apy.fx(float(value), int_bits=int_bits, frac_bits=frac_bits)

        self._val: apy.APyFixed = raw.cast(
            int_bits=int_bits, frac_bits=frac_bits, quantization=ROUND_MODE, overflow=OVERFLOW_MODE
        )

    # ------------------------------------------------------------------ #
    #                       Вспомогательные методы                        #
    # ------------------------------------------------------------------ #

    def _cast(self, val: apy.APyFixed) -> FixedNum:
        """Приведение произвольного APyFixed к формату данного экземпляра."""
        result = object.__new__(FixedNum)
        result._int_bits = self._int_bits
        result._frac_bits = self._frac_bits
        result._val = val.cast(
            int_bits=self._int_bits,
            frac_bits=self._frac_bits,
            quantization=ROUND_MODE,
            overflow=OVERFLOW_MODE
        )
        return result

    def _coerce(self, other: object) -> apy.APyFixed:
        """Извлечение APyFixed из операнда или преобразование скаляра."""
        if isinstance(other, FixedNum):
            return other._val
        if isinstance(other, apy.APyFixed):
            return other
        if isinstance(other, (int, float)):
            return apy.fx(
                float(other),
                int_bits=self._int_bits,
                frac_bits=self._frac_bits,
            )
        return NotImplemented

    # ------------------------------------------------------------------ #
    #                      Арифметические операции                        #
    # ------------------------------------------------------------------ #

    def __add__(self, other: object) -> FixedNum:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return self._cast(self._val + rhs)

    def __radd__(self, other: object) -> FixedNum:
        return self.__add__(other)

    def __sub__(self, other: object) -> FixedNum:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return self._cast(self._val - rhs)

    def __rsub__(self, other: object) -> FixedNum:
        lhs = self._coerce(other)
        if lhs is NotImplemented:
            return NotImplemented
        return self._cast(lhs - self._val)

    def __mul__(self, other: object) -> FixedNum:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return self._cast(self._val * rhs)

    def __rmul__(self, other: object) -> FixedNum:
        return self.__mul__(other)

    def __truediv__(self, other: object) -> FixedNum:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return self._cast(self._val / rhs)

    def __rtruediv__(self, other: object) -> FixedNum:
        lhs = self._coerce(other)
        if lhs is NotImplemented:
            return NotImplemented
        return self._cast(lhs / self._val)

    def __neg__(self) -> FixedNum:
        return self._cast(-self._val)

    def __abs__(self) -> FixedNum:
        return self._cast(abs(self._val))

    # ------------------------------------------------------------------ #
    #                     Операции сравнения                              #
    # ------------------------------------------------------------------ #

    def __lt__(self, other: object) -> bool:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return bool(self._val < rhs)

    def __le__(self, other: object) -> bool:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return bool(self._val <= rhs)

    def __gt__(self, other: object) -> bool:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return bool(self._val > rhs)

    def __ge__(self, other: object) -> bool:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return bool(self._val >= rhs)

    def __eq__(self, other: object) -> bool:
        rhs = self._coerce(other)
        if rhs is NotImplemented:
            return NotImplemented
        return bool(self._val == rhs)

    # ------------------------------------------------------------------ #
    #                         Представление                               #
    # ------------------------------------------------------------------ #

    def to_float(self) -> float:
        """Получить вещественное значение для вывода / сравнения."""
        return float(self._val)

    @property
    def raw(self) -> apy.APyFixed:
        """Доступ к внутреннему APyFixed (для передачи в APyFixedArray и т.д.)."""
        return self._val

    def __repr__(self) -> str:
        return (
            f"FixedNum({self.to_float()}, "
            f"bits={self._int_bits + self._frac_bits}, "
            f"int={self._int_bits}, frac={self._frac_bits})"
        )

    def __float__(self) -> float:
        return self.to_float()


if __name__ == "__main__":
    a = FixedNum(2.125, 3, 3)
    b = FixedNum(0.5, 3, 3)
    print(a / b)