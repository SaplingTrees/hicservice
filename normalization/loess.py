"""A small, vectorised local-linear LOESS implementation.

The R code uses ``stats::loess`` with ``degree = 1`` and tricube weights.  We
only need the fitted values, and for cyclic loess the x values are integer
distances with many duplicate observations.  Duplicates are collapsed to
weighted group means, which is exact for local linear regression because the
tricube weight depends on x only.

Sub-sampling target points (``max_targets``) and binning the explanatory
variable for fastlo (``fit_loess_binned``) keep the cost independent of the
number of Hi-C pixels; the fitted curve is smooth in x by construction.
"""

from __future__ import annotations

import numpy as np


def _tricube(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return (1.0 - u**3) ** 3


def _collapse_duplicates(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse repeated x values to (x, weighted mean y, total weight)."""
    if len(x) > 1 and np.all(x[1:] >= x[:-1]):
        xs, ys, ws = x, y, weights
    else:
        order = np.argsort(x, kind="mergesort")
        xs = x[order]
        ys = y[order]
        ws = weights[order]

    if len(xs) == 0:
        return xs, ys, ws

    # Group boundaries for sorted x.
    boundary = np.r_[True, xs[1:] != xs[:-1]]
    starts = np.flatnonzero(boundary)
    group = np.cumsum(boundary) - 1

    sum_w = np.bincount(group, weights=ws, minlength=len(starts))
    sum_wy = np.bincount(group, weights=ws * ys, minlength=len(starts))
    gx = xs[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        gy = np.divide(sum_wy, sum_w, out=np.zeros_like(sum_wy), where=sum_w > 0)
    keep = sum_w > 0
    return gx[keep], gy[keep], sum_w[keep]


def _local_fit_at_targets(
    gx: np.ndarray,
    gy: np.ndarray,
    gw: np.ndarray,
    targets: np.ndarray,
    span: float,
) -> np.ndarray:
    """Fit degree-1 LOESS at each target using observation-weighted neighborhoods."""
    n = len(gx)
    if n == 0:
        return np.zeros_like(targets, dtype=np.float64)

    xmin = float(gx[0])
    xmax = float(gx[-1])
    scale = xmax - xmin
    if scale <= 0.0:
        # Every observation shares the same x: the fit is just the weighted mean.
        mean = float(np.sum(gw * gy) / np.sum(gw))
        return np.full_like(targets, mean, dtype=np.float64)

    xn = (gx - xmin) / scale
    tn = (targets - xmin) / scale

    total_weight = float(np.sum(gw))
    q = max(1.0, float(span) * total_weight)
    cum = np.r_[0.0, np.cumsum(gw)]
    fitted = np.empty(len(targets), dtype=np.float64)

    for ti, t in enumerate(tn):
        # Start from the nearest group, then grow a symmetric neighborhood until
        # it contains at least q observation-weight.  This mirrors loess' "span
        # is a fraction of the observations", including duplicated distances.
        pos = int(np.searchsorted(xn, t, side="left"))
        lo = pos
        hi = pos
        weight = 0.0
        while weight < q and (lo > 0 or hi < n):
            if lo == 0:
                weight += gw[hi]
                hi += 1
            elif hi == n:
                lo -= 1
                weight += gw[lo]
            else:
                dl = t - xn[lo - 1]
                dr = xn[hi] - t
                if dl <= dr:
                    lo -= 1
                    weight += gw[lo]
                else:
                    weight += gw[hi]
                    hi += 1
        if hi <= lo:
            hi = min(lo + 1, n)

        d = np.abs(xn[lo:hi] - t)
        dmax = float(d.max())
        if dmax > 0.0:
            w = _tricube(d / dmax) * gw[lo:hi]
        else:
            w = gw[lo:hi].copy()

        sw = float(w.sum())
        if sw <= 1e-300:
            fitted[ti] = 0.0
            continue
        xw = xn[lo:hi]
        swx = float(np.sum(w * xw))
        swxx = float(np.sum(w * xw * xw))
        swy = float(np.sum(w * gy[lo:hi]))
        swxy = float(np.sum(w * xw * gy[lo:hi]))
        det = sw * swxx - swx * swx
        if abs(det) <= 1e-12 * max(1.0, sw * swxx):
            beta1 = 0.0
            beta0 = swy / sw
        else:
            beta1 = (sw * swxy - swx * swy) / det
            beta0 = (swy - beta1 * swx) / sw
        fitted[ti] = beta0 + beta1 * t

    return fitted


def fit_loess(
    x,
    y,
    weights=None,
    span: float = 0.7,
    targets=None,
    max_targets: int = 4096,
) -> np.ndarray:
    """Return LOESS fitted values at ``targets`` (default: each x).

    ``weights`` are observation weights (e.g. number of pixels at an integer
    distance).  ``span`` is the fraction of total observation weight in each
    local neighborhood.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if weights is None:
        weights = np.ones_like(x)
    else:
        weights = np.asarray(weights, dtype=np.float64)

    if len(x) == 0:
        if targets is None:
            return np.empty(0)
        return np.zeros(len(targets), dtype=np.float64)

    if not (0.0 < span <= 1.0):
        raise ValueError("span must be in (0, 1]")

    gx, gy, gw = _collapse_duplicates(x, y, weights)

    if targets is None:
        target_arr = gx
    else:
        target_arr = np.asarray(targets, dtype=np.float64)

    # Fit on a bounded set of target locations and interpolate the smooth curve
    # to every requested location.  np.unique also sorts, which np.interp needs.
    # Distances are already sorted and unique, so avoid re-sorting millions of
    # entries on every pair/iteration.
    already_increasing = len(target_arr) > 1 and bool(
        np.all(target_arr[1:] > target_arr[:-1])
    )
    if already_increasing:
        unique_targets = target_arr
    else:
        unique_targets = np.unique(target_arr)

    if len(unique_targets) <= max_targets:
        fit_targets = unique_targets
    else:
        positions = np.linspace(0, len(unique_targets) - 1, max_targets)
        fit_targets = unique_targets[np.unique(positions.astype(np.int64))]

    fitted_fit = _local_fit_at_targets(gx, gy, gw, fit_targets, span)

    if len(fit_targets) == len(unique_targets):
        # Map unique targets back to the original ordering.
        if already_increasing:
            return fitted_fit
        order = np.searchsorted(unique_targets, target_arr)
        return fitted_fit[order]

    return np.interp(target_arr, fit_targets, fitted_fit)


def fit_loess_binned(
    x,
    y,
    span: float = 0.7,
    n_bins: int = 512,
    weights=None,
) -> np.ndarray:
    """LOESS fit for many unique x values (fastlo's A values).

    x is binned into quantile bins, one weighted (x, y) point per bin is
    produced, the smoother is fit on those points, and the result is linearly
    interpolated back to every input point.  With 512+ bins this is visually and
    numerically indistinguishable from fitting every pixel, at a fraction of
    the cost.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if weights is None:
        weights = np.ones_like(x)
    else:
        weights = np.asarray(weights, dtype=np.float64)

    if len(x) == 0:
        return np.empty(0)

    if n_bins <= 0 or len(x) <= n_bins:
        return fit_loess(x, y, weights, span, targets=x)

    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    # np.searchsorted on repeated edges puts all ties into one bin.
    bin_id = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)

    count = np.bincount(bin_id, weights=weights, minlength=n_bins)
    sum_x = np.bincount(bin_id, weights=weights * x, minlength=n_bins)
    sum_y = np.bincount(bin_id, weights=weights * y, minlength=n_bins)
    keep = count > 0

    bx = sum_x[keep] / count[keep]
    by = sum_y[keep] / count[keep]
    bw = count[keep]

    order = np.argsort(bx, kind="mergesort")
    bx, by, bw = bx[order], by[order], bw[order]

    fitted = fit_loess(bx, by, bw, span, targets=bx)
    return np.interp(x, bx, fitted)
