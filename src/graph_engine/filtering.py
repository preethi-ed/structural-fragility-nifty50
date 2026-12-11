"""Random matrix theory (RMT) filtering of correlation matrices.

For N stocks and T days of pure noise, eigenvalues of the correlation matrix
fall below lambda_plus = (1 + sqrt(N/T))^2 (Marchenko-Pastur). Eigenvalues
below that bound are treated as noise: they are replaced by their average
(so the trace is kept), and the matrix is rebuilt with a unit diagonal.
"""
import numpy as np
import pandas as pd


def marchenko_pastur_upper(n_assets, n_days):
    return (1 + np.sqrt(n_assets / n_days)) ** 2


def rmt_filter(corr, n_days):
    """Return the RMT-filtered correlation matrix and the number of signal eigenvalues."""
    values = corr.values
    eigval, eigvec = np.linalg.eigh(values)
    lam_plus = marchenko_pastur_upper(values.shape[0], n_days)

    noise = eigval < lam_plus
    if noise.any():
        eigval = eigval.copy()
        eigval[noise] = eigval[noise].mean()

    filtered = eigvec @ np.diag(eigval) @ eigvec.T
    d = np.sqrt(np.diag(filtered))
    filtered = filtered / np.outer(d, d)                 # unit diagonal again
    np.fill_diagonal(filtered, 1.0)

    out = pd.DataFrame(filtered, index=corr.index, columns=corr.columns)
    return out, int((~noise).sum())


def filter_all(matrices, n_days):
    """Filter every window; also return the number of signal eigenvalues per window."""
    filtered, n_signal = {}, {}
    for date, corr in matrices.items():
        filtered[date], n_signal[date] = rmt_filter(corr, n_days)
    return filtered, pd.Series(n_signal, name="n_signal_eigenvalues").sort_index()