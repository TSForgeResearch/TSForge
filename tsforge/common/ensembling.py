import numpy as np

class Ensembler:
    """
    Combine overlapping forecasts of the same target date to make them more stable.

    Each forecast is replaced by a combination of itself and the earlier forecasts of its
    date. Later forecasts are never used.

    Parameters
    ----------
    ensemble_method : str
        "mean", "median", "ewm" (exponentially weighted mean) or "identity" (no change).
    stride : int
        Time steps between consecutive forecast dates. Must be smaller than the horizon.

    Other Parameters
    ----------------
    alpha : float
        For "ewm": the forecast made k dates earlier gets weight `(1 - alpha)**k`.
        In (0, 1], 0.5 by default. Higher values rely more on the newest forecast.
    window_size : int, optional
        The most forecasts to combine, counting the current one. All by default.
    """
    def __init__(self, ensemble_method='mean', stride=1, **kwargs):
        self.kwargs = kwargs
        self.stride = stride
        methods = {
            'mean':     self._cumulative_mean,
            'median':   self._cumulative_median,
            'ewm':      self._cumulative_ewm,
            'identity': self._identity,
        }
        if ensemble_method not in methods:
            raise ValueError(f"ensemble_method must be one of {list(methods.keys())}")
        self.ensembler = methods[ensemble_method]

    def ensemble(self, preds, mask=None):
        """
        Ensemble a set of forecasts.

        Parameters
        ----------
        preds : np.ndarray [B, T, H, C, Q]
            Forecasts from T consecutive dates.
        mask : np.ndarray [B, T, H, C], optional
            1 = valid, 0 = left out.

        Returns
        -------
        np.ndarray [B, T, H, C, Q]
            A masked or NaN forecast stays NaN.
        """
        B, T, H, C, Q = preds.shape

        stride = self.stride
        
        if stride == H:
            raise ValueError(
                f"stride={stride} equals H={H}: windows are non-overlapping so each "
                "target date has exactly one forecast. Ensembling has no effect — "
                "use ensemble_method='identity' instead."
            )
        elif stride > H:
            raise ValueError(
                f"stride={stride} > H={H}: some target dates will have no forecast coverage. "
                "Please review the selected stride parameter used in your experiment."
            )

        # fold Q into C → (B, T, H, C*Q) so all internal logic is unchanged
        preds_flat = preds.reshape(B, T, H, C * Q)

        # expand mask to cover C*Q channels
        mask_flat = (
            np.repeat(mask, Q, axis=-1)   # (B, T, H, C*Q)
            if mask is not None else None
        )

        masked_preds = self._reshape_windows_by_date(
            x=preds_flat, 
            mask=mask_flat
        )  # (B, S, H, C*Q)

        B_, S_, H_, CQ_ = masked_preds.shape
        flat      = masked_preds.reshape(B_ * S_, H_, CQ_)                       # (B*S, H, C*Q)

        # For a shared target date a larger h holds an OLDER forecast, so the causal
        # pool for horizon h is h..H-1 (this FCD and earlier), not 0..h. The kernels
        # below all accumulate over 0..i, so reverse the horizon axis around them.
        flat      = flat[:, ::-1, :]
        ensembled = self.ensembler(flat, **self.kwargs)                           # (B*S, H, C*Q)
        ensembled = ensembled[:, ::-1, :]

        ensembled = ensembled.reshape(B_, S_, H_, CQ_)                           # (B, S, H, C*Q)

        out = self.ensembled_preds_reshape_for_windows(ensembled)                # (B, T, H, C*Q)

        # a forecast that is masked or missing at its own FCD stays NaN; it is
        # already left out of the other FCDs' pools
        missing = np.isnan(preds_flat)
        if mask_flat is not None:
            missing |= mask_flat == 0
        out = np.where(missing, np.nan, out)

        return out.reshape(B, T, H, C, Q)

    def _reshape_windows_by_date(self, x, mask=None):
        """
        Rearranges overlapping forecast windows from [B, T, H, C] into
        [B, (T-1)*stride + H, H, C], grouping predictions by their target date.

        In a rolling forecast setup, multiple windows overlap on the same target date — e.g.
        the 1-step-ahead prediction from window t and the 2-step-ahead from window t-1 both
        target date t. This function collects those predictions into a single row, enabling
        direct comparison of forecasts that share the same target.

        The output has (T-1)*stride + H rows (one per unique target date) and H columns
        (one per forecast horizon that could predict that date). Edge dates are partially
        observed and will contain NaNs for horizons that don't reach that date.

        Parameters
        ----------
        x : np.ndarray [B, T, H, C]
        mask : np.ndarray [B, T, H, C] or None
            If provided, masked positions (mask == 0) are set to NaN before rearranging.

        Returns
        -------
        np.ndarray [B, (T-1)*stride + H, H, C]
        """
        B, T, H, C = x.shape
        S = (T - 1) * self.stride + H
        
        if mask is not None:
            x = np.where(mask == 0, np.nan, x.copy())

        t_grid, h_grid = np.meshgrid(np.arange(T), np.arange(H), indexing='ij')
        d_grid = t_grid * self.stride + h_grid  # (T, H): target date for each (t, h) 
        out = np.full((B, S, H, C), np.nan)
        out[:, d_grid, h_grid, :] = x       # scatter (B, T, H, C) → (B, S, H, C)
        return out

    def ensembled_preds_reshape_for_windows(self, ensembled_preds):
        """unchanged — operates on (B, S, H, C*Q)"""
        B, S, H, C = ensembled_preds.shape
        T = (S - H) // self.stride + 1

        t_grid, h_grid = np.meshgrid(np.arange(T), np.arange(H), indexing='ij')
        d_grid = t_grid * self.stride + h_grid  # same index grid as scatter 
        return ensembled_preds[:, d_grid, h_grid, :]  # gather → (B, T, H, C)

    def _steps(self, window_size):
        """window_size counts FCDs, which sit `stride` horizon steps apart."""
        return None if window_size is None else (window_size - 1) * self.stride + 1

    def _cumulative_mean(self, preds, window_size=None, **kwargs):
        _, H, _ = preds.shape
        window_size = self._steps(window_size)
        if window_size is None:
            cumsum = np.nancumsum(preds, axis=1)
            counts = np.cumsum(~np.isnan(preds), axis=1)
        else:
            cumsum = np.stack([np.nansum(preds[:, max(0, h-window_size+1):h+1, :], axis=1) for h in range(H)], axis=1)
            counts = np.stack([np.sum(~np.isnan(preds[:, max(0, h-window_size+1):h+1, :]), axis=1) for h in range(H)], axis=1)
        ensemble = cumsum / counts
        ensemble[counts == 0] = np.nan
        return ensemble

    def _cumulative_median(self, preds, window_size=None, **kwargs):
        _, H, _ = preds.shape
        window_size = self._steps(window_size)
        return np.stack([
            np.nanmedian(preds[:, max(0, h-window_size+1) if window_size else 0:h+1, :], axis=1)
            for h in range(H)
        ], axis=1)

    def _cumulative_ewm(self, preds, alpha=0.5, window_size=None, **kwargs):
        # weight (1 - alpha)**k for the forecast k FCDs back, as in pandas ewm(alpha=);
        # FCDs sit `stride` horizon steps apart, so the per-step decay is the stride-th root
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha={alpha} must be in (0, 1].")
        B, H, C = preds.shape
        W      = self._steps(window_size) or H
        decay  = (1 - alpha) ** (1 / self.stride)
        h_idx  = np.arange(H)
        lag    = h_idx[:, None] - h_idx[None, :]  # (current, pooled)
        weight_matrix = np.where((lag >= 0) & (lag < W), decay ** np.abs(lag), 0.0)
        valid         = ~np.isnan(preds)
        preds_clean   = np.nan_to_num(preds)
        weighted_sum  = np.einsum('hi,bic->bhc', weight_matrix, valid * preds_clean)
        w_sum         = np.einsum('hi,bic->bhc', weight_matrix, valid.astype(float))
        return np.where(w_sum > 0, weighted_sum / w_sum, np.nan)

    def _identity(self, preds, **kwargs):
        return preds
