"""Потоковый расчёт диаграмм Sprott E с арифметикой FixedNum в Numba."""

from functools import lru_cache

import apytypes as apy
import numpy as np
from llvmlite import ir
from numba import njit, prange
from numba.extending import intrinsic


METHODS = ("euler", "euler_kromer", "emp", "kd", "rk4")
DIVERGED, STUCK, NO_PEAKS, OK, ZERO_STEP, SINGULAR = range(6)
STATUS_NAMES = ("diverged", "stuck", "no_peaks", "ok", "zero_step", "singular")
WORD_MASK = (1 << 64) - 1


def _raw(value, int_bits, frac_bits):
    """Преобразование входа совпадает с конструктором FixedNum."""
    bits = int_bits + frac_bits
    raw = apy.fx(float(value), int_bits=int_bits, frac_bits=frac_bits).to_bits()
    return raw - (1 << bits) if raw >= 1 << (bits - 1) else raw


def _words(raw):
    return raw >> 64, raw & WORD_MASK


def _pack(raw, bits):
    if bits > 63:
        hi, lo = _words(raw)
        return np.int64(hi), np.uint64(lo)
    return np.int64(raw)


def _arithmetic(bits, frac_bits, denominator):
    """Генерирует операции над целыми с насыщением после каждой операции."""
    wide = bits > 63
    minimum = -(1 << (bits - 1))
    maximum = -minimum - 1
    # Младшее слово без знака, старшее со знаком. Такой кортеж можно
    # сравнивать в Numba лексикографически, сохраняя порядок исходных чисел.
    word = ir.IntType(64)
    raw_type = ir.IntType(bits)
    high_word = ir.IntType(bits - 64) if bits > 64 else None
    scale = 1 << frac_bits
    reciprocal = None if denominator is None else (1 << (bits - 1 + frac_bits)) // denominator

    def operation(operator):
        work = ir.IntType(max(64, bits + 1 if operator in ("add", "sub") else 2 * bits))

        def fixed_op(typingctx, lhs, *types):
            def codegen(context, builder, sig, args):
                def unpack(arg):
                    if not wide:
                        return builder.sext(builder.trunc(arg, raw_type), work)
                    if bits == 64:
                        return builder.sext(builder.extract_value(arg, 1), work)
                    hi, lo = (builder.extract_value(arg, i) for i in range(2))
                    hi = builder.sext(builder.trunc(hi, high_word), work)
                    return builder.or_(builder.shl(hi, work(64)),
                                       builder.zext(lo, work))

                x = unpack(args[0])
                if operator == "add":
                    result = builder.add(x, unpack(args[1]))
                elif operator == "sub":
                    result = builder.sub(x, unpack(args[1]))
                elif operator == "mul":
                    product = builder.mul(x, unpack(args[1]))
                    negative = builder.icmp_signed("<", product, work(0))
                    bias = builder.select(negative, work(scale - 1), work(0))
                    result = builder.ashr(builder.add(product, bias), work(frac_bits))
                else:
                    # Один делитель на траекторию. Оценку частного по
                    # предвычисленной обратной величине уточняем по остатку.
                    if denominator is None:
                        mask = work((1 << bits) - 1)
                        divisor = builder.and_(unpack(args[1]), mask)
                        inverse = builder.and_(unpack(args[2]), mask)
                        shift = builder.zext(args[3], work) if work.width > 64 else args[3]
                    else:
                        divisor = work(denominator)
                        inverse = work(reciprocal)
                        shift = work(bits - 1)
                    negative = builder.icmp_signed("<", x, work(0))
                    magnitude = builder.select(negative, builder.neg(x), x)
                    numerator = builder.shl(magnitude, work(frac_bits))
                    quotient = builder.lshr(builder.mul(magnitude, inverse), shift)
                    remainder = builder.sub(numerator, builder.mul(quotient, divisor))
                    correction = builder.icmp_unsigned(">=", remainder, divisor)
                    quotient = builder.add(quotient, builder.zext(correction, work))
                    if denominator is None:
                        # Для частного, попадающего в формат, ошибка оценки
                        # меньше единицы. Вне формата сразу применяем насыщение.
                        bound = builder.shl(divisor, work(bits - 1))
                        saturated = builder.icmp_unsigned(">=", numerator, bound)
                        quotient = builder.select(saturated, work(-minimum), quotient)
                        negative = builder.xor(negative, args[4])
                    result = builder.select(negative, builder.neg(quotient), quotient)

                result = builder.select(builder.icmp_signed("<", result, work(minimum)),
                                        work(minimum), result)
                result = builder.select(builder.icmp_signed(">", result, work(maximum)),
                                        work(maximum), result)
                if not wide:
                    return builder.trunc(result, word) if work != word else result
                hi = builder.trunc(builder.ashr(result, work(64)), word)
                lo = builder.trunc(result, word)
                return context.make_tuple(builder, sig.return_type, (hi, lo))

            return lhs(lhs, *types), codegen

        if operator == "div":
            if denominator is None:
                @intrinsic
                def divide_for_step(typingctx, value, divisor, inverse, shift, negative):
                    return fixed_op(typingctx, value, divisor, inverse, shift, negative)

                return divide_for_step

            @intrinsic
            def divide(typingctx, value):
                return fixed_op(typingctx, value)

            return divide

        @intrinsic
        def binary(typingctx, lhs, rhs):
            return fixed_op(typingctx, lhs, rhs)

        return binary
    return tuple(operation(op) for op in ("add", "sub", "mul", "div"))


def _compile_dynamics(method, int_bits, frac_bits, step, div_limit):
    bits = int_bits + frac_bits
    scale = 1 << frac_bits

    def encode(v):
        return _pack(_raw(v, int_bits, frac_bits), bits)

    by_step = step is None
    one, four = map(encode, (1, 4))
    limit = _raw(div_limit, int_bits, frac_bits)
    upper, lower = _pack(limit, bits), _pack(-limit, bits)
    # В sprott_e.KD обратный полушаг использует coefs() со значениями (1, 1, 1).
    if by_step:
        denominator = None
        fixed_step = None
    else:
        h, half, sixth = map(encode, (step, step / 2, step / 6))
        fixed_step = h, half, sixth, ()
        denominator = min(scale + _raw(step / 2, int_bits, frac_bits),
                          (1 << (bits - 1)) - 1)
    add, sub, mul, div = _arithmetic(bits, frac_bits, denominator)

    if bits > 63:
        word_count = 2

        @njit(inline="always")
        def decode(values, index):
            return np.int64(values[index, 0]), values[index, 1]

        @njit(inline="always")
        def store(words, index, value):
            words[index, 0] = np.uint64(value[0])
            words[index, 1] = value[1]
    else:
        word_count = 1

        @njit(inline="always")
        def decode(values, index):
            return values[index]

        @njit(inline="always")
        def store(words, index, value):
            words[index, 0] = np.uint64(value)

    @njit(inline="always")
    def fx(y, z, p):
        return mul(mul(p[0], y), z)

    @njit(inline="always")
    def fy(x, y, p):
        return sub(mul(x, x), mul(p[1], y))

    @njit(inline="always")
    def fz(x, p):
        return sub(p[2], mul(four, x))

    @njit(inline="always")
    def rhs(u, p):
        x, y, z = u
        return fx(y, z, p), fy(x, y, p), fz(x, p)

    @njit(inline="always")
    def axpy(u, h, k):
        return (add(u[0], mul(h, k[0])),
                add(u[1], mul(h, k[1])),
                add(u[2], mul(h, k[2])))

    @njit(inline="always")
    def euler(u, p, step_data):
        return axpy(u, step_data[0], rhs(u, p))

    @njit(inline="always")
    def kromer(u, p, dt):
        x, y, z = u
        nx = add(x, mul(dt, fx(y, z, p)))
        ny = add(y, mul(dt, fy(nx, y, p)))
        nz = add(z, mul(dt, fz(nx, p)))
        return nx, ny, nz

    @njit(inline="always")
    def euler_kromer(u, p, step_data):
        return kromer(u, p, step_data[0])

    @njit(inline="always")
    def emp(u, p, step_data):
        h, half, _, _ = step_data
        mid = axpy(u, half, rhs(u, p))
        return axpy(u, h, rhs(mid, p))

    @njit(inline="always")
    def kd(u, p, step_data):
        _, half, _, division = step_data
        x, y, z = kromer(u, p, half)
        inverse_params = p if by_step else (one, one, one)
        nz = add(z, mul(half, fz(x, inverse_params)))
        numerator = add(y, mul(mul(half, x), x))
        if by_step:
            divisor, inverse, shift, negative = division
            ny = div(numerator, divisor, inverse, shift, negative)
        else:
            ny = div(numerator)
        nx = add(x, mul(half, fx(ny, nz, inverse_params)))
        return nx, ny, nz

    @njit(inline="always")
    def rk_sum(k1, k2, k3, k4):
        return add(add(add(add(add(k1, k2), k2), k3), k3), k4)

    @njit(inline="always")
    def rk4(u, p, step_data):
        h, half, sixth, _ = step_data
        k1 = rhs(u, p)
        k2 = rhs(axpy(u, half, k1), p)
        k3 = rhs(axpy(u, half, k2), p)
        k4 = rhs(axpy(u, h, k3), p)
        k = (rk_sum(k1[0], k2[0], k3[0], k4[0]),
             rk_sum(k1[1], k2[1], k3[1], k4[1]),
             rk_sum(k1[2], k2[2], k3[2], k4[2]))
        return axpy(u, sixth, k)

    advance = dict(zip(METHODS, (euler, euler_kromer, emp, kd, rk4)))[method]

    @njit(inline="always")
    def diverged(u):
        return (u[0] >= upper or u[0] <= lower or u[1] >= upper or u[1] <= lower
                or u[2] >= upper or u[2] <= lower)

    @njit(inline="always")
    def load_step(coefficients, shifts, negatives, i):
        division = (decode(coefficients[3], i), decode(coefficients[4], i),
                    shifts[i], negatives[i])
        return (decode(coefficients[0], i), decode(coefficients[1], i),
                decode(coefficients[2], i), division)

    return advance, diverged, add, sub, decode, store, word_count, load_step, fixed_step


@lru_cache(maxsize=32)
def _compile_scan(method, int_bits, frac_bits, step, u0, start_params, div_limit):
    (advance, diverged, _, _, decode, store, word_count,
     load_step, fixed_step) = _compile_dynamics(method, int_bits, frac_bits, step, div_limit)
    by_step = step is None
    bits = int_bits + frac_bits
    initial = tuple(_pack(_raw(v, int_bits, frac_bits), bits) for v in u0)
    a1, a2, a3 = (_pack(_raw(v, int_bits, frac_bits), bits) for v in start_params)

    @njit
    def trajectory(p, n, cut, peaks, counts, stationary, step_data):
        if diverged(initial):
            return DIVERGED
        prev, cur = initial, initial
        capacity = peaks.shape[1]
        tail_start = max(cut, n - 49)
        for i in range(1, n + 1):
            nxt = advance(cur, p, step_data)
            if diverged(nxt):
                return DIVERGED
            if i - 1 <= tail_start and nxt == cur:
                # Для автономной системы следующее состояние тоже совпадёт.
                for c in range(3):
                    store(stationary, c, nxt[c])
                return STUCK
            if i >= cut + 2:
                for c in range(3):
                    if (cur[c] > prev[c]
                            and (cur[c] > nxt[c] if by_step else cur[c] >= nxt[c])
                            and (not by_step or counts[c] < capacity)):
                        store(peaks[c], counts[c] % capacity, cur[c])
                        counts[c] += 1
            prev, cur = cur, nxt
        return OK if counts[0] else NO_PEAKS

    @njit(parallel=True)
    def run(values, which, n, cut, capacity):
        size = len(values)
        peaks = np.empty((size, 3, capacity, word_count), dtype=np.uint64)
        stationary = np.empty((size, 3, word_count), dtype=np.uint64)
        counts = np.zeros((size, 3), dtype=np.int64)
        status = np.empty(size, dtype=np.int8)
        for i in prange(size):
            param = decode(values, i)
            p = (param if which == 0 else a1, param if which == 1 else a2,
                 param if which == 2 else a3)
            status[i] = trajectory(p, n, cut, peaks[i], counts[i], stationary[i], fixed_step)
        return status, peaks, counts, stationary

    @njit
    def run_step(i, coefficients, shifts, negatives, invalid, lengths, cuts,
                 peaks, counts, stationary):
        if invalid[i] != OK:
            return invalid[i]
        step_data = load_step(coefficients, shifts, negatives, i)
        return trajectory((a1, a2, a3), lengths[i], cuts[i], peaks, counts,
                          stationary, step_data)

    @njit(parallel=True)
    def run_steps(coefficients, shifts, negatives, invalid, lengths, cuts, capacity):
        size = len(lengths)
        peaks = np.empty((size, 3, capacity, word_count), dtype=np.uint64)
        stationary = np.empty((size, 3, word_count), dtype=np.uint64)
        counts = np.zeros((size, 3), dtype=np.int64)
        status = np.empty(size, dtype=np.int8)
        for i in prange(size):
            status[i] = run_step(i, coefficients, shifts, negatives, invalid, lengths,
                                 cuts, peaks[i], counts[i], stationary[i])
        return status, peaks, counts, stationary

    if by_step:
        return run_steps
    return run


def _validate_scan(int_bits, frac_bits, duration, transient, max_peaks, div_limit):
    if not (int_bits >= 4 and 0 <= frac_bits <= 64 and int_bits + frac_bits <= 80):
        raise ValueError("Требуются int_bits >= 4, frac_bits от 0 до 64 и не более 80 бит всего")
    if not np.isfinite(duration) or duration < 0 or not 0 <= transient < 1 or max_peaks < 1:
        raise ValueError("Требуются duration >= 0, 0 <= transient < 1 и max_peaks >= 1")
    if not 0 < div_limit < 2 ** (int_bits - 1) or _raw(div_limit, int_bits, frac_bits) <= 0:
        raise ValueError("DIV_LIMIT должен представляться положительным числом в рабочем формате")


def _encode(raw, bits):
    if bits > 63:
        return np.array([(hi & WORD_MASK, lo) for hi, lo in map(_words, raw)],
                        dtype=np.uint64).reshape(-1, 2)
    return np.asarray(raw, dtype=np.int64)


def integrate(method, values, which, *, int_bits, frac_bits, step, duration,
              u0, start_params, transient, max_peaks, div_limit):
    """Возвращает статусы, параметр, максимумы, их счётчики и состояния залипания.

    Состояния залипания заполнены только для траекторий со статусом STUCK.
    """
    _validate_scan(int_bits, frac_bits, duration, transient, max_peaks, div_limit)
    if step <= 0 or _raw(step, int_bits, frac_bits) * 2.0 ** -frac_bits != step:
        raise ValueError(f"h={step} не представим точно при frac={frac_bits}")
    n = int(duration / step) if method == "kd" else round(duration / step)
    cut = min(n, round((n + 1) * transient))
    raw = [_raw(v, int_bits, frac_bits) for v in values]
    encoded = _encode(raw, int_bits + frac_bits)
    run = _compile_scan(method, int_bits, frac_bits, step, tuple(u0),
                        tuple(start_params), div_limit)
    status, peaks, counts, stationary = run(encoded, which, n, cut, max_peaks)
    axis = _to_float(raw, int_bits, frac_bits)
    return status, axis, peaks, counts, stationary


def _prepare_steps(method, steps, int_bits, frac_bits, a2_values):
    steps = np.asarray(steps, dtype=float)
    if steps.ndim != 1 or not np.all(np.isfinite(steps) & (steps > 0) & (steps < 2 ** (int_bits - 1))):
        raise ValueError("Шаги должны быть положительными и лежать в диапазоне рабочего формата")

    bits = int_bits + frac_bits
    scale = 1 << frac_bits
    bound = 1 << (bits - 1)

    def quantize(values):
        return [_raw(v, int_bits, frac_bits) for v in values]

    h, half, sixth = map(quantize, (steps, steps / 2, steps / 6))
    invalid = np.array([ZERO_STEP if value <= 0 else OK for value in h], dtype=np.int8)
    shifts = np.zeros(len(steps), dtype=np.int64)
    negatives = np.zeros(len(steps), dtype=np.bool_)
    divisors, inverses = [0] * len(steps), [0] * len(steps)
    if method == "kd":
        for i, (dt, a2_value) in enumerate(zip(half, a2_values)):
            a2 = _raw(a2_value, int_bits, frac_bits)
            product = abs(dt * a2) // scale
            if a2 < 0:
                product = -product
            product = max(-bound, min(bound - 1, product))
            divisor = min(bound - 1, scale + product)
            if divisor == 0:
                invalid[i] = SINGULAR
                continue
            magnitude = abs(divisor)
            exponent = bits - 1 + (magnitude - 1).bit_length()
            inverse = (1 << exponent) // magnitude
            # Слова хранят биты модуля и обратной величины. При упаковке
            # в знаковый формат верхний бит переносится в знак.
            divisors[i] = magnitude - 2 * bound if magnitude >= bound else magnitude
            inverses[i] = inverse - 2 * bound if inverse >= bound else inverse
            shifts[i] = exponent - frac_bits
            negatives[i] = divisor < 0

    coefficients = np.stack([_encode(row, bits) for row in (h, half, sixth, divisors, inverses)])
    effective_steps = np.array([value / scale for value in h])
    return coefficients, shifts, negatives, invalid, effective_steps


def integrate_steps(method, steps, *, int_bits, frac_bits, duration,
                    u0, params, transient, max_peaks, div_limit):
    """Считает траектории с разными шагами и фиксированными коэффициентами."""
    _validate_scan(int_bits, frac_bits, duration, transient, max_peaks, div_limit)
    steps = np.asarray(steps, dtype=float)
    coefficients, shifts, negatives, invalid, _ = _prepare_steps(
        method, steps, int_bits, frac_bits, (params[1],) * steps.size,
    )
    lengths_float = np.rint(duration / steps)
    if np.any(lengths_float >= 2 ** 63):
        raise ValueError("Слишком много шагов интегрирования")
    lengths = lengths_float.astype(np.int64)
    cuts = np.minimum(lengths, np.rint((lengths + 1.0) * transient)).astype(np.int64)
    run = _compile_scan(method, int_bits, frac_bits, None, tuple(u0), tuple(params), div_limit)
    return run(coefficients, shifts, negatives, invalid, lengths, cuts, max_peaks)


def _to_float(raw, int_bits, frac_bits):
    mask = (1 << (int_bits + frac_bits)) - 1
    data = [v & mask for v in raw]
    return apy.APyFixedArray(data, int_bits=int_bits, frac_bits=frac_bits).to_numpy()


def decode_peaks(words, int_bits, frac_bits):
    """Преобразует только сохранённые максимумы, с тем же округлением, что и FixedNum."""
    if words.shape[1] == 1:
        raw = words[:, 0].view(np.int64)
        if int_bits + frac_bits <= 53:
            return raw * (2.0 ** -frac_bits)
        return _to_float(raw.tolist(), int_bits, frac_bits)
    return _to_float(((hi << 64) | lo for hi, lo in words.tolist()), int_bits, frac_bits)
