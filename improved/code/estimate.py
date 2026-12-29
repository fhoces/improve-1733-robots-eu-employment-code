"""Equation 3 by OLS and 2SLS, errors clustered by country (p. 10); wild cluster bootstrap with Webb 6-point weights
(p. 10) and the wild restricted efficient bootstrap of Davidson and MacKinnon (2010) for 2SLS intervals (p. 11)."""
import numpy as np

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def _mx(X):
    """Residual maker of X, as a function."""
    Q, _ = np.linalg.qr(X)
    return lambda A: A - Q @ (Q.T @ A)


def _cluster_sum(v, gid, G):
    """Sum rows of v (n or n x B) within clusters."""
    out = np.zeros((G,) + v.shape[1:])
    np.add.at(out, gid, v)
    return out


def _adj(n, k, G):
    return G / (G - 1) * (n - 1) / (n - k)


def ols(y, d, X, gid, w=None):
    """Coefficient on d and its cluster-robust standard error. w: regression weights (None = unweighted)."""
    if w is not None:
        sw = np.sqrt(w)
        y, d, X = y * sw, d * sw, X * sw[:, None]
    G = gid.max() + 1
    M = _mx(X)
    dt, yt = M(d), M(y)
    b = dt @ yt / (dt @ dt)
    u = yt - dt * b
    s = _cluster_sum(dt * u, gid, G)
    se = np.sqrt(_adj(len(y), X.shape[1] + 1, G) * (s @ s)) / (dt @ dt)
    full = np.column_stack([d, X])
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return {"b": b, "se": se, "u": u, "dt": dt, "r2": r2, "n": len(y), "k": full.shape[1]}


def wild_se_ols(y, d, X, gid, reps, seed, w=None):
    """Wild cluster bootstrap standard error (unrestricted residuals, Webb weights)."""
    r = ols(y, d, X, gid, w)
    G = gid.max() + 1
    rng = np.random.default_rng(seed)
    e = WEBB[rng.integers(0, 6, size=(G, reps))][gid]
    bs = r["b"] + (r["dt"][:, None] * (r["u"][:, None] * e)).sum(0) / (r["dt"] @ r["dt"])
    return float(np.std(bs, ddof=1))


class IV:
    """2SLS with one endogenous regressor d, excluded instruments Z, exogenous X (with constant)."""

    def __init__(self, y, d, X, Z, gid, w=None):
        if w is not None:
            sw = np.sqrt(w)
            y, d, X, Z = y * sw, d * sw, X * sw[:, None], Z * sw[:, None]
        self.y, self.d, self.X, self.Z, self.gid = y, d, X, Z, gid
        self.G = gid.max() + 1
        self.n = len(y)
        self.k = X.shape[1] + 1
        self.M = _mx(X)
        Zt = self.M(Z)
        self.Qz, _ = np.linalg.qr(Zt)
        self.W = np.column_stack([Z, X])

    def fit(self, y, d):
        """Vectorised over columns of y and d (n x B). Returns b, se."""
        yt, dt = self.M(y), self.M(d)
        a = self.Qz.T @ dt
        c = self.Qz.T @ yt
        den = (a * a).sum(0)
        b = (a * c).sum(0) / den
        zh = self.Qz @ a
        u = yt - dt * b
        s = _cluster_sum(zh * u, self.gid, self.G)
        se = np.sqrt(_adj(self.n, self.k, self.G) * (s * s).sum(0)) / den
        return b, se

    def estimate(self):
        b, se = self.fit(self.y[:, None], self.d[:, None])
        yt, dt = self.M(self.y), self.M(self.d)
        u = yt - dt * b[0]
        r2 = 1 - (u @ u) / ((self.y - self.y.mean()) @ (self.y - self.y.mean()))
        return float(b[0]), float(se[0]), float(r2)

    def wre_p(self, b0, E):
        """WRE bootstrap p-value of H0: beta = b0, symmetric, with cluster weight draws E (G x B)."""
        b, se = self.fit(self.y[:, None], self.d[:, None])
        t0 = (b[0] - b0) / se[0]
        ut = self.M(self.y - self.d * b0)  # restricted structural residuals
        A = np.column_stack([self.W, ut])
        pi, *_ = np.linalg.lstsq(A, self.d, rcond=None)
        dhat = self.W @ pi[:-1]
        vt = self.d - dhat  # efficient reduced form residuals
        e = E[self.gid]
        ds = dhat[:, None] + vt[:, None] * e
        ys = ds * b0 + ut[:, None] * e
        bs, ses = self.fit(ys, ds)
        ts = (bs - b0) / ses
        return float(np.mean(np.abs(ts) >= abs(t0)))

    def wre_interval(self, level, reps, seed, max_steps=400, iters=30):
        b, se, _ = self.estimate()
        rng = np.random.default_rng(seed)
        E = WEBB[rng.integers(0, 6, size=(self.G, reps))]
        alpha = 1 - level
        ends = []
        for sign in (-1, 1):
            inside, step = b, 0.25 * se
            outside = None
            for i in range(1, max_steps + 1):
                cand = b + sign * i * step
                if self.wre_p(cand, E) < alpha:
                    outside = cand
                    break
                inside = cand
            if outside is None:
                ends.append(sign * np.inf)
                continue
            for _ in range(iters):
                mid = (inside + outside) / 2
                if self.wre_p(mid, E) < alpha:
                    outside = mid
                else:
                    inside = mid
            ends.append(inside)
        return ends[0], ends[1]


def first_stage_F(d, X, Z, gid):
    """Cluster-robust Wald F of the excluded instruments in the first stage (a diagnostic, not in the paper's tables)."""
    G = gid.max() + 1
    M = _mx(X)
    Zt, dt = M(Z), M(d)
    pi, *_ = np.linalg.lstsq(Zt, dt, rcond=None)
    u = dt - Zt @ pi
    H = np.linalg.inv(Zt.T @ Zt)
    S = _cluster_sum(Zt * u[:, None], gid, G)
    V = _adj(len(d), X.shape[1] + Z.shape[1], G) * H @ (S.T @ S) @ H
    try:
        return float(pi @ np.linalg.solve(V, pi) / Z.shape[1])
    except np.linalg.LinAlgError:
        return float("nan")
