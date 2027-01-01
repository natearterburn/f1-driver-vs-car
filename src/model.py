"""Driver pace from teammate gaps: a small Gaussian model with a closed-form fit.

For teammates a and b in season t:

    gap = pace[a, t] - pace[b, t] + gamma_new*(new_a - new_b)
                                  + gamma_rookie*(rookie_a - rookie_b) + noise

pace[d, t] = skill[d] + form[d, t]
    skill ~ N(0, tau^2)          how good a driver is over a career
    form  ~ N(0, phi^2)          how much one season departs from that
    noise ~ N(0, sigma^2 / n)    race-to-race scatter averaged over n sessions

The car never enters: teammates share it, so it cancels. Variances come from maximum
marginal likelihood, and the predictions are the usual conditional normal formulas.
sigma is measured directly from race-to-race scatter within a season. Estimating it
alongside phi does not work: nearly every pair has about 20 races, so the two trade off.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


class TeammateModel:
    def __init__(self, fixed=("new", "rookie")):
        self.fixed = list(fixed)

    # --- covariance of gaps implied by the model -------------------------------------
    @staticmethod
    def _incidence(A, B):
        """+1/-1 matrix of shared drivers between two sets of pairs, and same-season mask."""
        def sh(x, y):
            return (x[:, None] == y[None, :]).astype(float)
        a1, b1 = A["a"].to_numpy(), A["b"].to_numpy()
        a2, b2 = B["a"].to_numpy(), B["b"].to_numpy()
        S = sh(a1, a2) + sh(b1, b2) - sh(a1, b2) - sh(b1, a2)
        same_year = A["year"].to_numpy()[:, None] == B["year"].to_numpy()[None, :]
        return S, S * same_year

    def _design(self, df):
        return np.column_stack([df[f"{f}_a"].astype(float) - df[f"{f}_b"].astype(float)
                                for f in self.fixed]) if self.fixed else np.zeros((len(df), 0))

    def _V(self, logpar):
        tau2, phi2 = np.exp(2 * np.asarray(logpar))
        return tau2 * self.S + phi2 * self.F + np.diag(self.sigma**2 / self.train["n"].to_numpy())

    def _gls(self, V):
        L = np.linalg.cholesky(V)
        Xw, yw = np.linalg.solve(L, self.X), np.linalg.solve(L, self.y)
        XtX = Xw.T @ Xw
        beta = np.linalg.solve(XtX, Xw.T @ yw) if self.X.shape[1] else np.zeros(0)
        r = yw - Xw @ beta
        return L, beta, XtX, r

    def _nll(self, logpar):
        L, _, XtX, r = self._gls(self._V(logpar))
        reml = 0.5 * np.linalg.slogdet(XtX)[1] if self.X.shape[1] else 0.0
        return np.log(np.diag(L)).sum() + 0.5 * r @ r + reml

    def fit(self, df):
        self.train = df.reset_index(drop=True)
        self.y = self.train["gap"].to_numpy()
        self.X = self._design(self.train)
        self.S, self.F = self._incidence(self.train, self.train)
        dof = self.train["n"] - 1
        self.sigma = np.sqrt((self.train["sd"]**2 * dof).sum() / dof.sum())
        opt = minimize(self._nll, np.log([0.2, 0.1]), method="L-BFGS-B",
                       bounds=[(np.log(1e-3), np.log(5))] * 2)
        self.logpar = opt.x
        self.tau, self.phi = np.exp(opt.x)
        V = self._V(opt.x)
        _, self.beta, XtX, _ = self._gls(V)
        self.beta_cov = np.linalg.inv(XtX) if self.X.shape[1] else np.zeros((0, 0))
        self.Vinv = np.linalg.inv(V)
        self.alpha = self.Vinv @ (self.y - self.X @ self.beta)
        return self

    def predict(self, df):
        """Mean and sd of the season gap for pairs in df (sd includes form and noise)."""
        S, F = self._incidence(df, self.train)
        C = self.tau**2 * S + self.phi**2 * F
        X = self._design(df)
        mean = X @ self.beta + C @ self.alpha
        H = X - C @ self.Vinv @ self.X
        prior = 2 * (self.tau**2 + self.phi**2) + self.sigma**2 / df["n"].to_numpy()
        var = prior - np.einsum("ij,jk,ik->i", C, self.Vinv, C)
        if X.shape[1]:
            var = var + np.einsum("ij,jk,ik->i", H, self.beta_cov, H)
        return mean, np.sqrt(var)

    def skills(self):
        """Career skill per driver (negative = faster). Zero is the average driver in the data."""
        d = np.array(sorted(set(self.train["a"]) | set(self.train["b"])))
        C = self.tau**2 * ((d[:, None] == self.train["a"].to_numpy()).astype(float)
                           - (d[:, None] == self.train["b"].to_numpy()))
        var = self.tau**2 - np.einsum("ij,jk,ik->i", C, self.Vinv, C)
        return pd.DataFrame({"driverId": d, "skill": C @ self.alpha, "sd": np.sqrt(var)}
                            ).sort_values("skill").reset_index(drop=True)

    def pace(self, driver_year):
        """Season pace (skill + form) for rows with driverId and year."""
        d, y = driver_year["driverId"].to_numpy(), driver_year["year"].to_numpy()
        inc = ((d[:, None] == self.train["a"].to_numpy()).astype(float)
               - (d[:, None] == self.train["b"].to_numpy()))
        same = y[:, None] == self.train["year"].to_numpy()[None, :]
        return (self.tau**2 * inc + self.phi**2 * inc * same) @ self.alpha
