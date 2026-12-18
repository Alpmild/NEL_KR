"""Поиск сосуществующих режимов Sprott E на срезе начальных условий."""

import numpy as np
from numba import njit, prange


@njit(inline="always")
def _rhs(u, a1, a2, a3):
    x, y, z = u
    return a1 * y * z, x * x - a2 * y, a3 - 4.0 * x


@njit(inline="always")
def _axpy(u, dt, k):
    return u[0] + dt * k[0], u[1] + dt * k[1], u[2] + dt * k[2]


@njit(inline="always")
def _rk4(u, h, a1, a2, a3):
    k1 = _rhs(u, a1, a2, a3)
    k2 = _rhs(_axpy(u, h / 2, k1), a1, a2, a3)
    k3 = _rhs(_axpy(u, h / 2, k2), a1, a2, a3)
    k4 = _rhs(_axpy(u, h, k3), a1, a2, a3)
    r = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0],
         k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1],
         k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return _axpy(u, h / 6, r)


@njit(parallel=True)
def scout(a2_values, initial, a1, a3, h, duration, limit):
    """Признаки в двух последних четвертях траектории для отбора кандидатов."""
    seeds = len(initial)
    observations = np.full((len(a2_values), seeds, 2, 2), np.nan)
    n = round(duration / h)
    for flat in prange(len(a2_values) * seeds):
        i, j = flat // seeds, flat % seeds
        x, y, z = initial[j]
        cur = (x, y, z)
        prev = cur
        a2 = a2_values[i]
        counts = np.zeros(2, dtype=np.int64)
        totals = np.zeros(2)
        first = np.zeros(2, dtype=np.int64)
        last = np.zeros(2, dtype=np.int64)
        bounded = True
        for k in range(1, n + 1):
            nxt = _rk4(cur, h, a1, a2, a3)
            if not (abs(nxt[0]) < limit and abs(nxt[1]) < limit and abs(nxt[2]) < limit):
                bounded = False
                break
            if k > n // 2 and cur[0] > prev[0] and cur[0] > nxt[0]:
                w = int(k > 3 * n // 4)
                if counts[w] == 0:
                    first[w] = k
                last[w] = k
                counts[w] += 1
                totals[w] += cur[0]
            prev, cur = cur, nxt
        if bounded:
            for w in range(2):
                if counts[w] >= 2:
                    observations[i, j, w, 0] = totals[w] / counts[w]
                    observations[i, j, w, 1] = h * (last[w] - first[w]) / (counts[w] - 1)
    return observations


def candidates(a2_values, observations, *, tolerance=(0.035, 0.20), min_support=3):
    """Ранжирует точки с двумя населёнными и разнесёнными группами признаков."""
    tolerance = np.asarray(tolerance)
    ranked = []
    for a2, windows in zip(a2_values, observations):
        valid = np.isfinite(windows).all(axis=(1, 2))
        valid &= (np.abs(windows[:, 0] - windows[:, 1]) <= tolerance).all(axis=1)
        indices = np.flatnonzero(valid)
        if len(indices) < 2 * min_support:
            continue
        features = windows[indices].mean(axis=1)
        distances = np.max(np.abs(features[:, None] - features) / tolerance, axis=2)
        nearby = distances <= 1
        support = nearby.sum(axis=1)
        pairs = np.argwhere(
            (distances >= 4) & (support[:, None] >= min_support) & (support >= min_support)
        )
        if len(pairs):
            weights = np.minimum(support[pairs[:, 0]], support[pairs[:, 1]])
            best = pairs[np.argmax(weights)]
            ranked.append((int(weights.max()), float(a2), indices[best]))
    return sorted(ranked, key=lambda row: row[0], reverse=True)


@njit
def continuation(values, initial, a1, a3, h, duration, transient, limit, max_peaks=192):
    """Сохраняет конечное состояние и использует его на следующем значении a2."""
    n = round(duration / h)
    cut = int(n * transient)
    peaks = np.full((len(values), max_peaks), np.nan)
    counts = np.zeros(len(values), dtype=np.int64)
    features = np.full((len(values), 2), np.nan)
    cur = initial
    if not (abs(cur[0]) < limit and abs(cur[1]) < limit and abs(cur[2]) < limit):
        return peaks, counts, features
    for i, a2 in enumerate(values):
        prev = cur
        total = 0.0
        first = last = count = 0
        for k in range(1, n + 1):
            nxt = _rk4(cur, h, a1, a2, a3)
            if not (abs(nxt[0]) < limit and abs(nxt[1]) < limit and abs(nxt[2]) < limit):
                return peaks, counts, features
            if k > cut and prev[0] < cur[0] and cur[0] > nxt[0]:
                if count == 0:
                    first = k
                last = k
                peaks[i, count % max_peaks] = cur[0]
                total += cur[0]
                count += 1
            prev, cur = cur, nxt
        counts[i] = count
        if count >= 2:
            features[i, 0] = total / count
            features[i, 1] = h * (last - first) / (count - 1)
    return peaks, counts, features
