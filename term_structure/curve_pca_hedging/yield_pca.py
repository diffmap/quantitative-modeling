"""Principal component analysis (PCA) of daily yield changes.

The input is a table of daily yield changes in bp: one row for each day, one column for each tenor.
PCA finds the directions in which the curve moves most. For Treasury yields, the first 3 directions
are usually level, slope, and curvature (Litterman and Scheinkman, 1991).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COMPONENT_NAMES = ["PC1", "PC2", "PC3"]


@dataclass(frozen=True)
class YieldPCA:
    """The result of one PCA.

    loadings: one row for each tenor, one column for each component. Each column has unit length.
    variance_share: the share of the total variance that each component explains.
    """

    loadings: pd.DataFrame
    variance_share: pd.Series

    def exposures(self, weights: pd.Series) -> pd.Series:
        """Return the exposure of a position to each component. `weights` is the DV01 by tenor."""
        return self.loadings.loc[weights.index].T @ weights


def _orient(vectors: np.ndarray) -> np.ndarray:
    """Give the components a fixed sign, so that results from different windows can be compared.

    PC1 has a positive average (all yields go up). PC2 is higher at the long end than at the short
    end (the curve steepens). PC3 is higher in the middle than at the 2 ends (the belly goes up).
    """
    out = vectors.copy()
    n = out.shape[0]
    middle = slice(n // 3, n - n // 3)
    checks = [out[:, 0].mean(), out[-1, 1] - out[0, 1],
              out[middle, 2].mean() - 0.5 * (out[0, 2] + out[-1, 2])]
    for k, value in enumerate(checks[: out.shape[1]]):
        if value < 0:
            out[:, k] = -out[:, k]
    return out


def fit_pca(changes: pd.DataFrame, components: int = 3) -> YieldPCA:
    """Run PCA on the covariance matrix of the yield changes."""
    values, vectors = np.linalg.eigh(np.cov(changes.to_numpy().T))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], _orient(vectors[:, order][:, :components])
    names = COMPONENT_NAMES[:components]
    return YieldPCA(
        loadings=pd.DataFrame(vectors, index=changes.columns, columns=names),
        variance_share=pd.Series(values[:components] / values.sum(), index=names),
    )


def rolling_pca(changes: pd.DataFrame, window: int, step: int) -> list[tuple[pd.Timestamp, YieldPCA]]:
    """Run PCA on each trailing window of `window` days, every `step` days."""
    return [(changes.index[end - 1], fit_pca(changes.iloc[end - window:end]))
            for end in range(window, len(changes) + 1, step)]


def subspace_angle(first: YieldPCA, second: YieldPCA, components: int = 3) -> float:
    """Return the largest principal angle, in degrees, between the spaces of the first components.

    0 degrees means that the 2 PCAs find the same space of curve movements.
    """
    a = first.loadings.iloc[:, :components].to_numpy()
    b = second.loadings.loc[first.loadings.index].iloc[:, :components].to_numpy()
    cosines = np.linalg.svd(a.T @ b, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(cosines.min(), -1.0, 1.0))))
