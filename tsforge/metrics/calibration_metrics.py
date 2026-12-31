import numpy as np


def ace(
    preds:     np.ndarray,             # [B, T, H, C, Q]
    targets:   np.ndarray,             # [B, T, H, C]
    quantiles: np.ndarray,             # [Q]  e.g. [0.1, 0.25, 0.5, 0.75, 0.9]
    mask:      np.ndarray | None = None,
) -> float:
    """
    Average coverage error.

    For each quantile level q, takes the share of actual values at or below that
    quantile's forecast and its distance from q, then averages over the levels.
    0 is perfectly calibrated.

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

    Returns
    -------
    float
    """
    errors = []
    for i, q in enumerate(quantiles):
        pred_q = preds[..., i]                          # [B, T, H, C]
        covered = (targets <= pred_q).astype(float)     # [B, T, H, C]

        if mask is not None:
            empirical = (covered * mask).sum() / max(mask.sum(), 1)
        else:
            empirical = covered.mean()

        errors.append(abs(empirical - q))

    return float(np.mean(errors))