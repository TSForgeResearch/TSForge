"""
# Adapted from https://github.com/Nixtla/datasetsforecast/blob/main/datasetsforecast/losses.py
"""

import numpy as np


def mae(
    preds:   np.ndarray,               # [B, T, H, C]
    targets: np.ndarray,               # [B, T, H, C]
    mask:    np.ndarray | None = None, # [B, T, H, C]
) -> float:
    """
    Mean absolute error.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.

    Returns
    -------
    float
    """
    err = np.abs(preds - targets)
    if mask is not None:
        return (err * mask).sum() / max(mask.sum(), 1)
    return err.mean()


def mse(
    preds:   np.ndarray,               # [B, T, H, C]
    targets: np.ndarray,               # [B, T, H, C]
    mask:    np.ndarray | None = None,
) -> float:
    """
    Mean squared error.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.

    Returns
    -------
    float
    """
    err = (preds - targets) ** 2
    if mask is not None:
        return (err * mask).sum() / max(mask.sum(), 1)
    return err.mean()


def rmse(
    preds:   np.ndarray,
    targets: np.ndarray,
    mask:    np.ndarray | None = None,
) -> float:
    """
    Root mean squared error: the square root of `mse`.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.

    Returns
    -------
    float
    """
    return np.sqrt(mse(preds, targets, mask))


def mape(
    preds:   np.ndarray,               # [B, T, H, C]
    targets: np.ndarray,               # [B, T, H, C]
    mask:    np.ndarray | None = None,
    eps:     float = 1e-8,
) -> float:
    """
    Mean absolute percentage error, as a fraction: 0.1 means 10%.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    eps : float
        Added to the denominator to avoid dividing by zero.

    Returns
    -------
    float
    """
    err = np.abs((targets - preds) / (np.abs(targets) + eps))
    if mask is not None:
        return (err * mask).sum() / max(mask.sum(), 1)
    return err.mean()


def smape(
    preds:   np.ndarray,               # [B, T, H, C]
    targets: np.ndarray,               # [B, T, H, C]
    mask:    np.ndarray | None = None,
    eps:     float = 1e-8,
) -> float:
    """
    Symmetric mean absolute percentage error, as a fraction between 0 and 2.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    eps : float
        Added to the denominator to avoid dividing by zero.

    Returns
    -------
    float
    """
    err = 2 * np.abs(targets - preds) / (np.abs(targets) + np.abs(preds) + eps)
    if mask is not None:
        return (err * mask).sum() / max(mask.sum(), 1)
    return err.mean()


def quantile_loss(
    preds, 
    targets, 
    quantiles, 
    mask=None,
    aggregate='mean',
) -> float:
    """
    Mean quantile (pinball) loss over the quantile levels.

    For level q, the loss is `q * (y - ŷ)` when the forecast is too low and
    `(1 - q) * (ŷ - y)` when it is too high.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C, Q]
        Quantile forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values. May also have a quantile axis, [B, T, H, C, Q], to compare
        two sets of quantiles level by level.
    quantiles : list[float]
        The Q quantile levels, e.g. [0.1, 0.5, 0.9].
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    aggregate : str or None
        "mean" returns the average. None returns the loss of every element.

    Returns
    -------
    float, or np.ndarray [B, T, H, C, Q] if aggregate is None
    """

    if targets.ndim < preds.ndim:
        errors = targets[..., np.newaxis] - preds # point target
    else:
        errors = targets - preds # per-quantile pairing
 
    q = np.array(quantiles, dtype=preds.dtype)
    loss = np.maximum(q * errors, (q - 1) * errors)
 
    if mask is not None:
        mask = np.broadcast_to(mask[..., np.newaxis], loss.shape)
        loss = loss * mask
    if aggregate == 'mean':
        return loss.sum() / max(mask.sum(), 1) if mask is not None else loss.mean()
    return loss  # aggregate=None, return per-element


def coverage(
    preds:     np.ndarray,             # [B, T, H, C, Q]
    targets:   np.ndarray,             # [B, T, H, C]
    quantiles: list[float],
    lo_idx:    int = 0,
    hi_idx:    int = -1,
    mask:      np.ndarray | None = None,
) -> float:
    """
    Share of actual values that fall inside a prediction interval.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C, Q]
        Quantile forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    quantiles : list[float]
        The Q quantile levels, e.g. [0.1, 0.5, 0.9].
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    lo_idx : int
        Position in the quantile axis of the interval's lower bound.
    hi_idx : int
        Position of the upper bound. The defaults use the first and last quantiles.

    Returns
    -------
    float
    """
    lo   = preds[..., lo_idx]                                          # [B, T, H, C]
    hi   = preds[..., hi_idx]                                          # [B, T, H, C]
    hits = ((targets >= lo) & (targets <= hi)).astype(np.float32)

    if mask is not None:
        return (hits * mask).sum() / max(mask.sum(), 1)
    return hits.mean()


def crps(
    preds:     np.ndarray,             # [B, T, H, C, Q]
    targets:   np.ndarray,             # [B, T, H, C]
    quantiles: list[float],
    mask:      np.ndarray | None = None,
    scale:     bool = False,
    eps:       float = 1e-8,
) -> float:
    """
    Continuous ranked probability score, approximated by twice the mean quantile loss.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C, Q]
        Quantile forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    quantiles : list[float]
        The Q quantile levels, e.g. [0.1, 0.5, 0.9].
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    scale : bool
        If True, divide by the mean absolute actual value (sCRPS), with one denominator
        for all series. `wql` scales each window separately.
    eps : float
        Added to the denominator to avoid dividing by zero.

    Returns
    -------
    float
    """
    errors = targets[..., np.newaxis] - preds              # [B, T, H, C, Q]
    q      = np.array(quantiles, dtype=preds.dtype)
    loss   = 2 * np.maximum(q * errors, (q - 1) * errors) # [B, T, H, C, Q]

    if mask is not None:
        mask_q = np.broadcast_to(mask[..., np.newaxis], loss.shape)
        score  = (loss * mask_q).sum() / max(mask_q.sum(), 1)
    else:
        score = loss.mean()

    if scale:
        denom = ((np.abs(targets) * mask).sum() / max(mask.sum(), 1)
                 if mask is not None else np.abs(targets).mean())
        score = score / (denom + eps)

    return score


def mase(
    preds:    np.ndarray,               # [B, T, H, C]
    targets:  np.ndarray,               # [B, T, H, C]
    insample: np.ndarray,               # [B, L, C] or [B, T, L, C]
    seasonality: int = 1,
    mask:     np.ndarray | None = None, # [B, T, H, C]
    eps:      float = 1e-8,
) -> float:
    """
    Mean absolute scaled error.

    The absolute error is divided by the in-sample error of a seasonal naive forecast,
    computed per series and channel. NaNs in `insample` are ignored.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C]
        Point forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    insample : np.ndarray [B, L, C] or [B, T, L, C]
        History used for the scale. The second form gives each forecast date its own.
    seasonality : int
        Season length of the naive forecast, e.g. 24 for hourly data with a daily cycle.
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    eps : float
        Added to the denominator to avoid dividing by zero.

    Returns
    -------
    float
        With a mask, each window is averaged over its scored steps, and windows then
        count equally.
    """
    scale = np.nanmean(np.abs(insample[..., seasonality:, :] - insample[..., :-seasonality, :]),
                       axis=-2)                                # [B, C] or [B, T, C]
    if scale.ndim == 2:
        scale = scale[:, np.newaxis, :]                        # [B, 1, C]
    scale = scale[..., np.newaxis, :]                          # [B, T|1, 1, C]

    err = np.abs(preds - targets) / (scale + eps)              # [B, T, H, C]
    if mask is None:
        return err.mean()

    # Per-series MASE over valid horizon steps, then equal-weight mean (M4 / NF style)
    n     = mask.sum(axis=2)                                   # [B, T, C]
    valid = n > 0
    score = (err * mask).sum(axis=2)[valid] / n[valid]
    return score.mean() if valid.any() else 0.0


def wql(
    preds:     np.ndarray,             # [B, T, H, C, Q]
    targets:   np.ndarray,             # [B, T, H, C]
    quantiles: list[float],
    mask:      np.ndarray | None = None,
    eps:       float = 1e-8,
) -> float:
    """
    Weighted quantile loss.

    Twice the quantile loss divided by the sum of absolute actual values. It is computed
    per window and channel, then averaged, so each window counts equally. For one
    denominator over the whole dataset, use `crps` with `scale=True`.

    Parameters
    ----------
    preds : np.ndarray [B, T, H, C, Q]
        Quantile forecasts.
    targets : np.ndarray [B, T, H, C]
        Actual values.
    quantiles : list[float]
        The Q quantile levels, e.g. [0.1, 0.5, 0.9].
    mask : np.ndarray [B, T, H, C], optional
        1 = scored, 0 = left out.
    eps : float
        Added to the denominator to avoid dividing by zero.

    Returns
    -------
    float
    """
    errors = targets[..., np.newaxis] - preds                  # [B, T, H, C, Q]
    q      = np.array(quantiles, dtype=preds.dtype)
    loss   = np.maximum(q * errors, (q - 1) * errors).mean(-1) # [B, T, H, C]
    absy   = np.abs(targets)

    if mask is not None:
        loss, absy = loss * mask, absy * mask
        valid = mask.sum(axis=2) > 0                           # [B, T, C]
    else:
        valid = np.ones(loss.shape[:2] + loss.shape[3:], dtype=bool)

    score = 2 * loss.sum(axis=2) / (absy.sum(axis=2) + eps)   # [B, T, C]
    return score[valid].mean() if valid.any() else 0.0
