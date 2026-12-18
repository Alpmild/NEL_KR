"""Карты числа кластеров локальных максимумов Sprott Case E по a1 и a2."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from numba import njit, prange

from sprott_e.bifurcation_kernel import (
    METHODS, OK, _compile_dynamics, _encode, _prepare_steps, _raw, _validate_scan,
)
from sprott_e.lyapunov import FRAC_LIST, INT_BITS, REF_FRAC


RES = 100
H = 3.0 / 128  # h, h/2 и h/6 точно представимы даже при 8 дробных битах.
T_TOTAL = 3000.0
T_DISCARD = 2850.0
A3 = 1.0
U0 = (0.1, 0.1, 0.1)
A1_RANGE, A2_RANGE = (0.0, 3.0), (0.0, 3.0)
CLUSTER_TOL = 1e-3
MAX_PEAKS = 20000
DIV_LIMIT = 100.0
VMAX = 60
NO_RESULT = -1
FRACTIONS = (*FRAC_LIST, REF_FRAC)
SAVE_FOLDER = Path(__file__).resolve().with_name("bifurcation_a_maps")


@njit
def count_clusters(peaks, tolerance):
    """Группирует отсортированные максимумы по разрывам между соседями."""
    if not len(peaks):
        return 0
    ordered = np.sort(peaks)
    count = 1
    for i in range(1, len(ordered)):
        if ordered[i] - ordered[i - 1] > tolerance:
            count += 1
    return count


def scan(method, frac_bits, a1_values, a2_values):
    """Возвращает массив с осями (координата, a2, a1)."""
    if not 0 <= T_DISCARD < T_TOTAL:
        raise ValueError("Требуется 0 <= T_DISCARD < T_TOTAL")
    _validate_scan(INT_BITS, frac_bits, T_TOTAL, T_DISCARD / T_TOTAL, MAX_PEAKS, DIV_LIMIT)
    bits = INT_BITS + frac_bits
    scale = 2.0 ** -frac_bits
    coefficients, shifts, negatives, invalid, effective = _prepare_steps(
        method, np.full(len(a2_values), H), INT_BITS, frac_bits, a2_values,
    )
    if np.any(invalid != OK):
        raise ValueError(f"Недопустимый шаг или нулевой знаменатель КД при frac={frac_bits}")
    h = effective[0]
    n = round(T_TOTAL / h)
    cut = round(T_DISCARD / h)
    capacity = min(MAX_PEAKS, max(0, (n - cut) // 2))
    constant_step = None if method == "kd" else H
    advance, diverged, _, _, decode, _, words, load_step, fixed_step = _compile_dynamics(
        method, INT_BITS, frac_bits, constant_step, DIV_LIMIT,
    )

    def encode(values):
        return _encode([_raw(v, INT_BITS, frac_bits) for v in values], bits)

    if words == 2:
        @njit(inline="always")
        def as_float(value):
            hi, lo = value
            if hi < 0:
                hi = -hi - 1 + (lo == 0)
                lo = np.uint64(0) - lo
                return -(float(hi) * 2.0 ** 64 + float(lo)) * scale
            return (float(hi) * 2.0 ** 64 + float(lo)) * scale
    else:
        @njit(inline="always")
        def as_float(value):
            return float(value) * scale

    @njit
    def scan_cell(i, j, a1_raw, a2_raw, constants, coefficients, shifts, negatives):
        params = decode(a1_raw, j), decode(a2_raw, i), decode(constants, 3)
        step_data = (load_step(coefficients, shifts, negatives, i)
                     if fixed_step is None else fixed_step)
        cur = decode(constants, 0), decode(constants, 1), decode(constants, 2)
        if diverged(cur):
            return NO_RESULT, NO_RESULT, NO_RESULT
        prev = cur
        peaks = np.empty((3, capacity))
        sizes = np.zeros(3, dtype=np.int64)
        for k in range(1, n + 1):
            nxt = advance(cur, params, step_data)
            if diverged(nxt):
                return NO_RESULT, NO_RESULT, NO_RESULT
            if nxt == cur:
                break
            if k >= cut + 2:
                for c in range(3):
                    if sizes[c] < capacity and prev[c] < cur[c] and cur[c] > nxt[c]:
                        peaks[c, sizes[c]] = as_float(cur[c])
                        sizes[c] += 1
            prev, cur = cur, nxt
        return (count_clusters(peaks[0, :sizes[0]], CLUSTER_TOL),
                count_clusters(peaks[1, :sizes[1]], CLUSTER_TOL),
                count_clusters(peaks[2, :sizes[2]], CLUSTER_TOL))

    @njit(parallel=True)
    def grid(a1_raw, a2_raw, constants, coefficients, shifts, negatives):
        nx, ny = len(a1_raw), len(a2_raw)
        out = np.empty((3, ny, nx), dtype=np.int64)
        for flat in prange(nx * ny):
            i, j = flat // nx, flat % nx
            x, y, z = scan_cell(i, j, a1_raw, a2_raw, constants,
                                coefficients, shifts, negatives)
            out[0, i, j], out[1, i, j], out[2, i, j] = x, y, z
        return out

    return grid(encode(a1_values), encode(a2_values), encode((*U0, A3)),
                coefficients, shifts, negatives)


def plot_map(method, frac_bits, name, xs, ys, data):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    cmap = plt.get_cmap("jet").with_extremes(bad="lightgray")
    image = ax.pcolormesh(xs, ys, np.ma.masked_equal(data, NO_RESULT),
                          shading="nearest", cmap=cmap, vmin=0, vmax=VMAX)
    fig.colorbar(image, ax=ax, label="Число кластеров максимумов",
                 extend="max" if VMAX is not None else "neither")
    if np.any(data == NO_RESULT):
        ax.legend(handles=[Patch(color="lightgray", label=f"Достигнут порог {DIV_LIMIT:g}")],
                  loc="upper right")
    ax.set(xlabel="$a_1$", ylabel="$a_2$", xlim=(xs[0], xs[-1]), ylim=(ys[0], ys[-1]),
           title=f"Sprott Case E: максимумы {name}, {method}, frac={frac_bits}\n"
                 f"$a_3$={A3:g}, $h$={H:g}, $T$={T_TOTAL:g}, отброшено {T_DISCARD:g}")
    path = SAVE_FOLDER / method / f"Case_E_clusters_{name}_{frac_bits}_frac_{len(xs)}x{len(ys)}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main(fractions=FRACTIONS, resolution=RES):
    if resolution < 2:
        raise ValueError("Требуется сетка хотя бы 2×2")
    xs = np.linspace(*A1_RANGE, resolution)
    ys = np.linspace(*A2_RANGE, resolution)
    for method in METHODS:
        for frac_bits in fractions:
            data = scan(method, frac_bits, xs, ys)
            for name, values in zip(("x", "y", "z"), data):
                plot_map(method, frac_bits, name, xs, ys, values)
            escaped = np.count_nonzero(data[0] == NO_RESULT)
            print(f"{method} frac={frac_bits} · достигли порога {escaped}/{xs.size * ys.size} · "
                  f"{SAVE_FOLDER / method}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res", type=int, default=RES, help="число узлов по каждой оси")
    parser.add_argument("--frac", type=int, nargs="+", choices=FRACTIONS, default=FRACTIONS,
                        help="дробные разрядности (по умолчанию все)")
    args = parser.parse_args()
    main(args.frac, args.res)
