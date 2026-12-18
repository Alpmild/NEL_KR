"""Оценка старшего показателя Ляпунова по двум траекториям Sprott E."""

from collections import Counter
from functools import lru_cache

import numpy as np
from numba import njit, prange

from .bifurcation_kernel import (
    DIVERGED, OK, STATUS_NAMES, _compile_dynamics, _encode, _prepare_steps,
    _raw, _validate_scan,
)


INT_BITS = 16
FRAC_LIST = (8, 12, 16, 24, 32)
REF_FRAC = 64
COALESCED = len(STATUS_NAMES)
LLE_STATUS_NAMES = (*STATUS_NAMES, "coalesced")


def common_epsilon(frac_list, nominal_eps):
    """Общий масштаб возмущения, различимый даже в самом грубом формате."""
    return max(nominal_eps, 8 * 2.0 ** -min(frac_list))


@lru_cache(maxsize=32)
def _compile_lle(method, int_bits, frac_bits, div_limit):
    advance, diverged, add, sub, decode, _, words, load_step, _ = _compile_dynamics(
        method, int_bits, frac_bits, None, div_limit,
    )
    scale = 2.0 ** frac_bits
    inv_scale = 1.0 / scale

    @njit(inline="always")
    def offset_raw(delta):
        magnitude = abs(delta) * scale
        raw = np.int64(magnitude)
        if magnitude - raw >= 0.5:
            raw += 1
        return -raw if delta < 0 else raw

    if words == 2:
        @njit(inline="always")
        def offset(value, delta):
            raw = offset_raw(delta)
            return add(value, (np.int64(-1 if raw < 0 else 0), np.uint64(raw)))

        @njit(inline="always")
        def to_float(value):
            hi, lo = value
            if hi < 0:
                # Сначала берём модуль, чтобы не вычитать близкие float.
                hi = -hi - 1 + (lo == 0)
                lo = np.uint64(0) - lo
                return -(float(hi) * 2.0 ** 64 + float(lo)) * inv_scale
            return (float(hi) * 2.0 ** 64 + float(lo)) * inv_scale
    else:
        @njit(inline="always")
        def offset(value, delta):
            return add(value, offset_raw(delta))

        @njit(inline="always")
        def to_float(value):
            return float(value) * inv_scale

    @njit(inline="always")
    def displacement(base, nearby):
        return (to_float(sub(nearby[0], base[0])),
                to_float(sub(nearby[1], base[1])),
                to_float(sub(nearby[2], base[2])))

    @njit(inline="always")
    def norm(v):
        return np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)

    @njit(inline="always")
    def perturb(base, direction, factor):
        return (offset(base[0], direction[0] * factor),
                offset(base[1], direction[1] * factor),
                offset(base[2], direction[2] * factor))

    @njit
    def lle_one(i, parameters, initial, directions, coefficients, shifts, negatives,
                invalid, lengths, window_times, windows, skip, eps):
        if invalid[i] != OK:
            return np.nan, invalid[i]
        p = decode(parameters[0], i), decode(parameters[1], i), decode(parameters[2], i)
        base = decode(initial[0], i), decode(initial[1], i), decode(initial[2], i)
        step_data = load_step(coefficients, shifts, negatives, i)
        nearby = perturb(base, directions[i], eps)
        log_growth = 0.0
        for w in range(windows):
            if diverged(base) or diverged(nearby):
                return np.nan, DIVERGED
            # Фактическое расстояние после квантования может отличаться от eps.
            before = norm(displacement(base, nearby))
            if before == 0.0:
                return np.nan, COALESCED
            for _ in range(lengths[i]):
                base = advance(base, p, step_data)
                nearby = advance(nearby, p, step_data)
                if diverged(base) or diverged(nearby):
                    return np.nan, DIVERGED
            diff = displacement(base, nearby)
            after = norm(diff)
            if after == 0.0:
                return np.nan, COALESCED
            if w >= skip:
                log_growth += np.log(after / before)
            nearby = perturb(base, diff, eps / after)
        return log_growth / ((windows - skip) * window_times[i]), OK

    @njit(parallel=True)
    def scan(parameters, initial, directions, coefficients, shifts, negatives,
             invalid, lengths, window_times, windows, skip, eps):
        size = len(lengths)
        values = np.empty(size)
        status = np.empty(size, dtype=np.int8)
        for i in prange(size):
            values[i], status[i] = lle_one(
                i, parameters, initial, directions, coefficients, shifts, negatives,
                invalid, lengths, window_times, windows, skip, eps,
            )
        return values, status

    return scan


def estimate_lle(method, steps, params, initial, directions, *, frac_bits,
                 int_bits=INT_BITS, duration, window, transient, eps, div_limit=100.0):
    """Каждая строка задаёт шаг, коэффициенты, начальное состояние и направление."""
    _validate_scan(int_bits, frac_bits, duration, transient, 1, div_limit)
    steps = np.asarray(steps, dtype=float)
    params, initial, directions = (np.asarray(data, dtype=float)
                                   for data in (params, initial, directions))
    for data in (params, initial, directions):
        if data.shape != (steps.size, 3) or not np.isfinite(data).all():
            raise ValueError("Коэффициенты, состояния и направления должны иметь форму (len(steps), 3)")
    if not np.isfinite(window) or window <= 0 or not 0 < eps < 0.5:
        raise ValueError("Требуются положительное окно и 0 < eps < 0.5")
    windows = round(duration / window)
    skip = round(transient * windows)
    if not 0 <= skip < windows:
        raise ValueError("После переходного участка должно остаться хотя бы одно окно")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        raise ValueError("Начальные направления возмущения должны иметь ненулевую норму")
    directions = directions / norms[:, None]

    coefficients, shifts, negatives, invalid, effective = _prepare_steps(
        method, steps, int_bits, frac_bits, params[:, 1],
    )
    usable_steps = np.where(invalid == OK, effective, window)
    lengths_float = np.maximum(1, np.rint(window / usable_steps))
    if np.any(lengths_float >= 2 ** 63):
        raise ValueError("Слишком много шагов интегрирования в окне")
    lengths = lengths_float.astype(np.int64)
    window_times = lengths * usable_steps

    def encode_columns(data):
        return np.stack([
            _encode([_raw(v, int_bits, frac_bits) for v in column], int_bits + frac_bits)
            for column in data.T
        ])

    scan = _compile_lle(method, int_bits, frac_bits, div_limit)
    return scan(encode_columns(params), encode_columns(initial), directions, coefficients,
                shifts, negatives, invalid, lengths, window_times, windows, skip, eps)


def run_methods(steps, params, initial, directions, methods, fractions, **settings):
    results = {}
    for method in methods:
        for frac_bits in fractions:
            lle, status = estimate_lle(method, steps, params, initial, directions,
                                       frac_bits=frac_bits, **settings)
            stat = Counter(LLE_STATUS_NAMES[code] for code in status)
            print(f"  {method} frac={frac_bits} · {dict(stat)}", flush=True)
            results[method, frac_bits] = lle
    return results


def _power_of_two(value):
    exponent = f"{np.log2(value):.4f}".rstrip("0").rstrip(".")
    return f"2^{{{exponent}}}"


def _settings_label(eps, step_range, *, step_label=None):
    if step_label is not None:
        return rf"$\varepsilon={_power_of_two(eps)}$ {step_label}"
    min_h, max_h = step_range
    step = (f"h={_power_of_two(min_h)}" if min_h == max_h
            else rf"h\in[{min_h},\,{max_h}]")
    return rf"$\varepsilon={_power_of_two(eps)}$ ${step}$"


def save_curves(path, axis, xlabel, title, eps, curves, *, step_range, step_label=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.8)
    valid = False
    for values, label, style in curves:
        count = np.count_nonzero(np.isfinite(values))
        valid |= count > 0
        label = f"{label} · нет оценок" if not count else label
        ax.plot(axis, values, linewidth=1.0, marker=".", markersize=3, label=label, **style)
    if not valid:
        ax.text(0.5, 0.55, "Нет определённых оценок", transform=ax.transAxes, ha="center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("LLE")
    ax.set_title(f"{title} {_settings_label(eps, step_range, step_label=step_label)}")
    if len(axis) > 1:
        ax.set_xlim(axis[0], axis[-1])
    ax.legend(loc="best")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def comparison_curves(results, method, frac_bits):
    curves = [
        (results[method, REF_FRAC], f"{method} frac={REF_FRAC}", {"color": "tab:red"}),
        (results[method, frac_bits], f"{method} frac={frac_bits}", {"color": "tab:blue"}),
    ]
    if method != "rk4":
        curves.insert(0, (results["rk4", REF_FRAC], f"RK4 frac={REF_FRAC}",
                          {"color": "0.35", "linestyle": "--", "alpha": 0.6}))
    return curves


def save_lle_maps(folder, axes, steps, params, initial, direction, fixed_label,
                  methods, fractions, *, color_limits, **settings):
    """Сохраняет отдельную карту каждой разрядности, включая 64 дробных бита."""
    (xname, xs), (yname, ys) = axes
    shape = len(xs), len(ys)
    size = shape[0] * shape[1]
    initial = np.broadcast_to(initial, (size, 3))
    directions = np.broadcast_to(direction, (size, 3))
    step_range = min(steps), max(steps)
    fractions = tuple(dict.fromkeys((*fractions, REF_FRAC)))
    for method in methods:
        results = run_methods(
            steps, params, initial, directions, (method,), fractions, **settings,
        )
        for frac_bits in fractions:
            data = results[method, frac_bits].reshape(shape).T
            path = folder / method / (
                f"LLE_map_Case_E_{xname}_{yname}_{method}_{frac_bits}_frac_"
                f"{shape[0]}x{shape[1]}.png"
            )
            _save_map(
                path, axes, data, method, frac_bits, fixed_label,
                settings["eps"], step_range, color_limits,
            )
        print(f"  Карты сохранены в {folder / method}", flush=True)


def _save_map(path, axes, data, method, frac_bits, fixed_label, eps, step_range, color_limits):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    (xname, xs), (yname, ys) = axes
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    cmap = plt.get_cmap("jet").with_extremes(bad="lightgray")
    image = ax.pcolormesh(xs, ys, np.ma.masked_invalid(data), shading="nearest",
                          cmap=cmap, vmin=color_limits[0], vmax=color_limits[1])
    ax.set(xlabel=xname, ylabel=yname, xlim=(xs[0], xs[-1]), ylim=(ys[0], ys[-1]))
    fig.colorbar(image, ax=ax, label="LLE", extend="both")
    if not np.isfinite(data).all():
        fig.legend(handles=[Patch(facecolor="lightgray", label="Нет оценки")],
                   loc="outside lower center", frameon=False)
    fig.suptitle(f"LLE Sprott Case E: {xname} и {yname}, {method}, frac={frac_bits},\n"
                 f"{fixed_label}, {_settings_label(eps, step_range)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
