"""Бассейны притяжения Sprott E по методике lab4/5.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch
from numba import njit, prange

from sprott_e.bifurcation_kernel import (
    DIVERGED, METHODS, NO_PEAKS, OK, STUCK, _compile_dynamics, _encode,
    _prepare_steps, _raw, _validate_scan,
)
from sprott_e.basin_search import continuation
from sprott_e.lyapunov import FRAC_LIST, INT_BITS, REF_FRAC


PARAMS = (1.0, 0.955, 1.0)
Z0 = 2.5
X_RANGE, Y_RANGE = (-2, 2), (0.0, 4)
RES = 100
H = 3.0 * 2.0 ** -9
H_EULER = H / 2
T = 1400.0
TRANSIENT = 0.75
DIV_LIMIT = 100.0
REFERENCE_STARTS = ((0.2, 1.2, Z0), (0.25, 1.45, Z0))
FEATURE_SCALE = np.array([0.035, 0.20])
SAVE_FOLDER = Path("basin_case_e_refined")

ESCAPED, NO_MAXIMA, FIXED, UNASSIGNED = -1, 2, 3, 4
INVALID_COLOR = "lightgray"


def step_for(method, frac_bits):
    """Берёт шаг, для которого h, h/2 и h/6 лежат на сетке формата."""
    preferred = H_EULER if method == "euler" else H
    return max(preferred, 6 * 2.0 ** -frac_bits)


def scan(method, frac_bits, xs, ys, *, step, duration=T, transient=TRANSIENT):
    """Карты признаков на хвосте траектории и статуса каждой клетки."""
    _validate_scan(INT_BITS, frac_bits, duration, transient, 1, DIV_LIMIT)
    bits = INT_BITS + frac_bits
    scale = 2.0 ** -frac_bits
    # У КД делитель зависит от a2. Для остальных методов шаг известен при компиляции.
    constant_step = None if method == "kd" else step
    advance, diverged, _, _, decode, _, words, load_step, fixed_step = _compile_dynamics(
        method, INT_BITS, frac_bits, constant_step, DIV_LIMIT,
    )
    coefficients, shifts, negatives, invalid, effective = _prepare_steps(
        method, np.array([step]), INT_BITS, frac_bits, (PARAMS[1],),
    )
    if invalid[0] != OK:
        raise ValueError(f"Недопустимый шаг при frac={frac_bits}")
    h = effective[0]
    n = round(duration / h)
    cut = max(1, int(n * transient))
    if n <= cut:
        raise ValueError("Для поиска максимумов нужен непустой хвост траектории")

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
    def features(i, j, x_raw, y_raw, constants, coefficients, shifts, negatives):
        p = decode(constants, 0), decode(constants, 1), decode(constants, 2)
        step_data = (load_step(coefficients, shifts, negatives, 0)
                     if fixed_step is None else fixed_step)
        cur = decode(x_raw, j), decode(y_raw, i), decode(constants, 3)
        if diverged(cur):
            return np.nan, np.nan, DIVERGED
        peak_sum = first = last = 0.0
        count = 0
        rising = False
        top_start = 0
        for k in range(1, n + 1):
            nxt = advance(cur, p, step_data)
            if diverged(nxt):
                return np.nan, np.nan, DIVERGED
            if nxt == cur:
                return np.nan, np.nan, STUCK
            if nxt[0] > cur[0]:
                rising = True
                top_start = k
            elif nxt[0] < cur[0]:
                peak_at = (top_start + k - 1) / 2
                if rising and peak_at >= cut:
                    if count == 0:
                        first = peak_at
                    last = peak_at
                    peak_sum += as_float(cur[0])
                    count += 1
                rising = False
            cur = nxt
        amplitude = peak_sum / count if count else np.nan
        if count < 2:
            return amplitude, np.nan, NO_PEAKS
        return amplitude, (last - first) * h / (count - 1), OK

    @njit(parallel=True)
    def grid(x_raw, y_raw, constants, coefficients, shifts, negatives):
        nx, ny = len(x_raw), len(y_raw)
        amp, intervals = np.empty((ny, nx)), np.empty((ny, nx))
        statuses = np.empty((ny, nx), dtype=np.int8)
        for k in prange(nx * ny):
            i, j = k // nx, k % nx
            amp[i, j], intervals[i, j], statuses[i, j] = features(
                i, j, x_raw, y_raw, constants, coefficients, shifts, negatives,
            )
        return amp, intervals, statuses

    return grid(encode(xs), encode(ys), encode((*PARAMS, Z0)), coefficients, shifts, negatives)


def cluster(amplitude, intervals, statuses):
    """Двумерная кластеризация по плотности в пространстве (средний пик, интервал)."""
    labels = np.full(amplitude.shape, ESCAPED, dtype=int)
    labels[statuses == STUCK] = FIXED
    labels[statuses == NO_PEAKS] = NO_MAXIMA
    oscillating = statuses == OK
    labels[oscillating] = UNASSIGNED
    features = np.column_stack((amplitude[oscillating], intervals[oscillating]))
    if not len(features):
        return labels, np.empty((0, 2))
    scaled = features / FEATURE_SCALE
    cells, counts = np.unique(np.rint(scaled).astype(int), axis=0, return_counts=True)
    histogram = dict(zip(map(tuple, cells), counts))
    minimum_size = min(len(scaled), max(3, int(np.ceil(0.02 * len(scaled)))))
    support = np.array([
        sum(histogram.get((a + da, p + dp), 0)
            for da in (-1, 0, 1) for dp in (-1, 0, 1))
        for a, p in cells
    ])
    centers = []
    for cell in cells[np.argsort(-support, kind="stable")]:
        if any(np.linalg.norm(cell - center) < 3.5 for center in centers):
            continue
        neighbors = scaled[np.linalg.norm(scaled - cell, axis=1) <= 1.65]
        if len(neighbors) < minimum_size:
            continue
        center = neighbors.mean(axis=0)
        if any(np.linalg.norm(center - previous) < 3.5 for previous in centers):
            continue
        centers.append(center)
        if len(centers) == 2:
            break
    if not centers:
        return labels, np.empty((0, 2))
    centers = np.array(sorted(centers, key=lambda center: center[0]))
    distances = np.linalg.norm(scaled[:, None] - centers, axis=2)
    labels[oscillating] = np.where(
        distances.min(axis=1) <= 2.75, distances.argmin(axis=1), UNASSIGNED,
    )
    return labels, centers * FEATURE_SCALE


def plot_map(path, xs, ys, data, heading, cmap, norm, *, colorbar=None, legend=()):
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    image = ax.pcolormesh(xs, ys, data, shading="nearest", cmap=cmap, norm=norm)
    ax.set(xlabel="$x_0$", ylabel="$y_0$", title=heading,
           xlim=(xs[0], xs[-1]), ylim=(ys[0], ys[-1]))
    if colorbar:
        fig.colorbar(image, ax=ax, label=colorbar, extend="both")
    if legend:
        ax.legend(handles=legend, loc="upper right", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_basins(method, frac_bits, h, xs, ys, amplitude, intervals, statuses):
    path = SAVE_FOLDER / f"frac{frac_bits}" / method
    parameters = ", ".join(f"$a_{i}$={v:g}" for i, v in enumerate(PARAMS, 1))
    subtitle = f"{parameters}, $z_0$={Z0:g}, $h$={h:g}, frac={frac_bits}"
    for data, name, label, palette in (
            (amplitude, "amplitude", "Средний пик x", "viridis"),
            (intervals, "interval", "Средний межпиковый интервал", "plasma")):
        finite = data[np.isfinite(data)]
        lower, upper = np.percentile(finite, [1, 99]) if len(finite) else (0.0, 1.0)
        if upper <= lower:
            upper = lower + 1.0
        cmap = plt.get_cmap(palette).with_extremes(bad=INVALID_COLOR)
        legend = [Patch(color=INVALID_COLOR, label="Нет значения")] if np.isnan(data).any() else []
        plot_map(path / f"{name}.png", xs, ys, np.ma.masked_invalid(data),
                 f"Sprott E · {method} · {label}\n{subtitle}",
                 cmap, Normalize(lower, upper), colorbar=label, legend=legend)

    labels, centers = cluster(amplitude, intervals, statuses)
    colors = ("tab:blue", "tab:orange", "tan", "tab:purple", "lightsteelblue")
    legend = [
        Patch(color=colors[i], label=f"Кластер {i + 1} · A={a:.3f}, I={p:.3f}")
        for i, (a, p) in enumerate(centers)
    ]
    for code, label in ((NO_MAXIMA, "Менее двух пиков"), (FIXED, "Залипание"),
                        (UNASSIGNED, "Вне плотных групп")):
        if np.any(labels == code):
            legend.append(Patch(color=colors[code], label=label))
    if np.any(labels == ESCAPED):
        legend.append(Patch(color=INVALID_COLOR, label=f"Достигнут порог {DIV_LIMIT:g}"))
    cmap = ListedColormap(colors).with_extremes(bad=INVALID_COLOR)
    plot_map(path / "clusters.png", xs, ys, np.ma.masked_equal(labels, ESCAPED),
             f"Sprott Case E: {method}, бассейны притяжения\n{subtitle}",
             cmap, BoundaryNorm(np.arange(len(colors) + 1) - 0.5, len(colors)), legend=legend)
    print(f"{method} frac={frac_bits} · центры {centers.round(4).tolist()} · "
          f"разметка {dict(zip(*np.unique(labels, return_counts=True)))}", flush=True)


def plot_parameter_selection():
    """Строит прямое и обратное продолжение с переносом состояния."""
    values = PARAMS[1] + np.linspace(-0.014, 0.014, 57)
    fig, (ax, intervals) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                       layout="constrained")
    selected = []
    for grid, initial, color, label in (
            (values, REFERENCE_STARTS[0], "tab:blue", "Прямой проход"),
            (values[::-1].copy(), REFERENCE_STARTS[1], "tab:orange", "Обратный проход")):
        peaks, counts, features = continuation(
            grid, initial, PARAMS[0], PARAMS[2], H, 1000.0, TRANSIENT, DIV_LIMIT,
        )
        sizes = np.minimum(counts, peaks.shape[1])
        present = np.arange(peaks.shape[1]) < sizes[:, None]
        ax.plot(np.repeat(grid, sizes), peaks[present], ".", color=color,
                markersize=2, alpha=0.5, label=f"{label}, НУ {initial}")
        intervals.plot(grid, features[:, 1], ".-", color=color, markersize=3, linewidth=1)
        i = np.argmin(np.abs(grid - PARAMS[1]))
        selected.append(features[i])
        print(f"{label} при a2={grid[i]:g} · (пик, интервал) {features[i].round(4)}",
              flush=True)
    for panel in (ax, intervals):
        panel.axvline(PARAMS[1], color="black", linestyle="--")
        panel.grid(alpha=0.25)
    ax.set(ylabel="Максимумы x", title=f"Sprott E · продолжение RK4, float64 · $z_0={Z0:g}$")
    ax.legend(loc="best")
    intervals.set(xlabel="$a_2$", ylabel="Средний интервал")
    SAVE_FOLDER.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAVE_FOLDER / "Continuation_selection.png", dpi=300)
    plt.close(fig)
    return np.array(selected)


def report_candidates():
    from sprott_e.basin_search import candidates, scout

    initial = np.array([(x, y, 0.1) for y in np.linspace(-1.5, 3.5, 14)
                        for x in np.linspace(-2, 2, 13)])
    values = np.linspace(0.25, 1.75, 301)
    observations = scout(values, initial, PARAMS[0], PARAMS[2], 0.02, 800.0, DIV_LIMIT)
    for support, value, _ in candidates(values, observations, tolerance=(0.028, 0.13),
                                         min_support=4)[:10]:
        print(f"a2={value:g} · минимум {support} стартов на группу", flush=True)
    for z, xr, yr in ((0.6, (-2, 2), (-1, 3)), (Z0, X_RANGE, Y_RANGE)):
        xs, ys = np.linspace(*xr, 64), np.linspace(*yr, 64)
        starts = np.array([(x, y, z) for y in ys for x in xs])
        features = scout(np.array([PARAMS[1]]), starts, PARAMS[0], PARAMS[2],
                         3 / 256, 1000.0, DIV_LIMIT)[0].mean(axis=1)
        amp, interval = features.T
        labels, _ = cluster(amp, interval, np.where(np.isfinite(amp), OK, DIVERGED))
        print(f"z0={z:g} · без оценки {np.mean(labels == ESCAPED):.2%} · "
              f"вторая группа {np.mean(labels == 1):.2%}", flush=True)
    shifts = np.array([(0, 0, 0), (0.0001, 0, 0), (0, 0.0001, 0)])
    nearby = (np.array(REFERENCE_STARTS)[:, None] + shifts).reshape(-1, 3)
    for h in (H, H / 2):
        features = scout(np.array([PARAMS[1]]), nearby, PARAMS[0], PARAMS[2],
                         h, 5000.0, DIV_LIMIT)[0]
        print(f"a2={PARAMS[1]:g}, z0={Z0:g}, h={h:g} · поздние (A, интервал) "
              f"{features[:, -1].round(5).tolist()}", flush=True)


def main(fractions=(REF_FRAC,), resolution=RES):
    if resolution < 2:
        raise ValueError("Требуется сетка хотя бы 2×2")
    plot_parameter_selection()
    xs, ys = np.linspace(*X_RANGE, resolution), np.linspace(*Y_RANGE, resolution)
    coarsest = min(fractions)
    for frac_bits in fractions:
        for method in METHODS:
            h = step_for(method, coarsest)
            features = scan(method, frac_bits, xs, ys, step=h)
            plot_basins(method, frac_bits, h, xs, ys, *features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frac", type=int, nargs="+", choices=(*FRAC_LIST, REF_FRAC),
                        default=(REF_FRAC,),
                        help="дробные разрядности с общим шагом внутри метода (по умолчанию 64)")
    parser.add_argument("--res", type=int, default=RES, help="число узлов по каждой оси")
    parser.add_argument("--search", action="store_true", help="повторить поиск и проверку параметра")
    args = parser.parse_args()
    if args.search:
        report_candidates()
        plot_parameter_selection()
    else:
        main(args.frac, args.res)
