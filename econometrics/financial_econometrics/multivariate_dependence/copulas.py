"""Copulas for d assets: Gaussian, Student-t, Clayton, Gumbel, and a C-vine.

The input is an n x d matrix U of pseudo-observations, values in (0, 1) with uniform margins.

  * Gaussian: one correlation matrix R. No tail dependence.
  * Student-t: R and one degree-of-freedom parameter nu. All pairs have tail dependence, and the same amount in the
    lower and the upper tail. R comes from Kendall's tau, R_ij = sin(pi tau_ij / 2), and nu from maximum likelihood.
  * Clayton and Gumbel: Archimedean copulas with one parameter for all pairs. Clayton has lower tail dependence only,
    Gumbel upper tail dependence only. The d-dimensional Gumbel density uses the formula of Hofert, Maechler, and
    McNeil (2012).
  * C-vine: d(d - 1)/2 pair copulas in d - 1 trees. Tree 1 joins a root asset with each other asset. Tree k joins
    the next root with each remaining asset, conditional on the earlier roots. Each pair copula has its own family
    (from `pair_copulas`), chosen by AIC. In each tree, the root is the asset with the largest sum of |tau| to the
    others (Czado, 2019). A C-vine is one class of R-vine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, stirling2
from scipy.stats import kendalltau, norm, t as student

from econometrics.financial_econometrics.multivariate_dependence import pair_copulas
from econometrics.financial_econometrics.multivariate_dependence.pair_copulas import EPS, PairCopula


def kendall_matrix(u: np.ndarray) -> np.ndarray:
    d = u.shape[1]
    tau = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            tau[i, j] = tau[j, i] = kendalltau(u[:, i], u[:, j])[0]
    return tau


def _nearest_correlation(r: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(r)
    r = vectors @ np.diag(np.maximum(values, 1e-6)) @ vectors.T
    root = np.sqrt(np.diag(r))
    return r / np.outer(root, root)


@dataclass(frozen=True)
class Gaussian:
    corr: np.ndarray
    name = "Gaussian"
    parameters = property(lambda self: self.corr.shape[0] * (self.corr.shape[0] - 1) // 2)

    @classmethod
    def fit(cls, u):
        return cls(np.corrcoef(norm.ppf(np.clip(u, EPS, 1 - EPS)), rowvar=False))

    def log_density(self, u):
        x = norm.ppf(np.clip(u, EPS, 1 - EPS))
        inverse = np.linalg.inv(self.corr)
        quad = np.einsum("ni,ij,nj->n", x, inverse - np.eye(len(inverse)), x)
        return -0.5 * np.linalg.slogdet(self.corr)[1] - 0.5 * quad

    def simulate(self, n, rng):
        return norm.cdf(rng.multivariate_normal(np.zeros(len(self.corr)), self.corr, n))


@dataclass(frozen=True)
class StudentT:
    corr: np.ndarray
    nu: float
    name = "Student-t"
    parameters = property(lambda self: self.corr.shape[0] * (self.corr.shape[0] - 1) // 2 + 1)

    @classmethod
    def fit(cls, u):
        corr = _nearest_correlation(np.sin(np.pi * kendall_matrix(u) / 2))
        result = minimize_scalar(lambda nu: -np.sum(cls(corr, nu).log_density(u)), bounds=(2.1, 60), method="bounded")
        return cls(corr, float(result.x))

    def log_density(self, u):
        d, nu = len(self.corr), self.nu
        x = student.ppf(np.clip(u, EPS, 1 - EPS), nu)
        quad = np.einsum("ni,ij,nj->n", x, np.linalg.inv(self.corr), x)
        return (gammaln((nu + d) / 2) + (d - 1) * gammaln(nu / 2) - d * gammaln((nu + 1) / 2)
                - 0.5 * np.linalg.slogdet(self.corr)[1] - (nu + d) / 2 * np.log1p(quad / nu)
                + (nu + 1) / 2 * np.sum(np.log1p(x**2 / nu), axis=1))

    def simulate(self, n, rng):
        z = rng.multivariate_normal(np.zeros(len(self.corr)), self.corr, n)
        return student.cdf(z / np.sqrt(rng.chisquare(self.nu, (n, 1)) / self.nu), self.nu)


@dataclass(frozen=True)
class Clayton:
    theta: float
    dimension: int
    name = "Clayton"
    parameters = 1

    @classmethod
    def fit(cls, u):
        d = u.shape[1]
        result = minimize_scalar(lambda th: -np.sum(cls(th, d).log_density(u)), bounds=(1e-3, 30), method="bounded")
        return cls(float(result.x), d)

    def log_density(self, u):
        u, th, d = np.clip(u, EPS, 1 - EPS), self.theta, u.shape[1]
        return (np.sum(np.log1p(th * np.arange(d))) - (1 + th) * np.sum(np.log(u), axis=1)
                - (d + 1 / th) * np.log(np.sum(u**-th, axis=1) - d + 1))

    def simulate(self, n, rng):
        """Marshall-Olkin: U_i = (1 + E_i / V)^(-1/theta) with V ~ Gamma(1/theta)."""
        v = rng.gamma(1 / self.theta, size=(n, 1))
        return (1 + rng.exponential(size=(n, self.dimension)) / v) ** (-1 / self.theta)


@dataclass(frozen=True)
class Gumbel:
    theta: float
    dimension: int
    name = "Gumbel"
    parameters = 1

    @classmethod
    def fit(cls, u):
        d = u.shape[1]
        result = minimize_scalar(lambda th: -np.sum(cls(th, d).log_density(u)), bounds=(1.0, 30), method="bounded")
        return cls(float(result.x), d)

    def log_density(self, u):
        """c = theta^d C(u) prod((-ln u_j)^(theta-1) / u_j) t^-d P_d(t^alpha), t = sum (-ln u_j)^theta, alpha = 1/theta,
        P_d(x) = sum_k a_dk x^k, a_dk = (-1)^(d-k) sum_{j=k}^d alpha^j s(d, j) S(j, k)."""
        u, th, d = np.clip(u, EPS, 1 - EPS), self.theta, u.shape[1]
        alpha = 1 / th
        x = -np.log(u)
        t = np.sum(x**th, axis=1)
        first = _stirling_first(d)
        a = [(-1) ** (d - k) * sum(alpha**j * first[j] * stirling2(j, k, exact=True) for j in range(k, d + 1))
             for k in range(1, d + 1)]
        p = sum(a[k - 1] * t ** (alpha * k) for k in range(1, d + 1))
        return (d * np.log(th) - t**alpha + np.sum((th - 1) * np.log(x) - np.log(u), axis=1) - d * np.log(t)
                + np.log(p))

    def simulate(self, n, rng):
        """Marshall-Olkin with a positive stable V (Chambers-Mallows-Stuck): U_i = exp(-(E_i / V)^(1/theta))."""
        alpha = 1 / self.theta
        angle, e = rng.uniform(0, np.pi, (n, 1)), rng.exponential(size=(n, 1))
        v = (np.sin(alpha * angle) / np.sin(angle) ** (1 / alpha)
             * (np.sin((1 - alpha) * angle) / e) ** ((1 - alpha) / alpha)) if alpha < 1 else np.ones((n, 1))
        return np.exp(-(rng.exponential(size=(n, self.dimension)) / v) ** alpha)


def _stirling_first(d: int) -> list[float]:
    """Signed Stirling numbers of the first kind s(d, j), j = 0..d."""
    row = [1.0]
    for m in range(d):
        row = [(row[j - 1] if j >= 1 else 0.0) - m * (row[j] if j < len(row) else 0.0) for j in range(m + 2)]
    return row


@dataclass
class CVine:
    order: list[int]  # the root of tree k is order[k]
    pairs: list[dict[int, PairCopula]]  # pairs[k][i]: copula of (asset i, root k) given roots 0..k-1
    name = "C-vine"

    @classmethod
    def fit(cls, u):
        remaining, data, order, pairs = list(range(u.shape[1])), {i: u[:, i] for i in range(u.shape[1])}, [], []
        while len(remaining) > 1:
            tau = kendall_matrix(np.column_stack([data[i] for i in remaining]))
            root = remaining[int(np.argmax(np.abs(tau).sum(axis=0)))]
            tree = {i: pair_copulas.select(data[i], data[root]) for i in remaining if i != root}
            data = {i: c.h(data[i], data[root]) for i, c in tree.items()}
            order.append(root)
            pairs.append(tree)
            remaining.remove(root)
        return cls(order + remaining, pairs)

    @property
    def parameters(self):
        return sum(c.parameters for tree in self.pairs for c in tree.values())

    def log_density(self, u):
        data, total = {i: u[:, i] for i in range(u.shape[1])}, np.zeros(len(u))
        for root, tree in zip(self.order, self.pairs):
            total += sum(c.log_density(data[i], data[root]) for i, c in tree.items())
            data = {i: c.h(data[i], data[root]) for i, c in tree.items()}
        return total

    def simulate(self, n, rng):
        """w_k = u_{order[k] | order[0..k-1]} is uniform. Invert the h-functions from tree k-1 back to tree 0."""
        w = rng.uniform(size=(n, len(self.order)))
        out = np.empty_like(w)
        for p, asset in enumerate(self.order):
            value = w[:, p]
            for k in range(p - 1, -1, -1):
                value = self.pairs[k][asset].h_inverse(value, w[:, k])
            out[:, asset] = value
        return out


def fit_all(u: np.ndarray) -> dict:
    return {"Gaussian": Gaussian.fit(u), "Student-t": StudentT.fit(u), "Clayton": Clayton.fit(u),
            "Gumbel": Gumbel.fit(u), "C-vine": CVine.fit(u)}


def aic(copula, u: np.ndarray) -> tuple[float, float]:
    """(log-likelihood, AIC)."""
    ll = float(np.sum(copula.log_density(u)))
    return ll, 2 * copula.parameters - 2 * ll
