import numpy as np

class PriceSimulator:
    def __init__(self, S0, mu, sigma, T, n, m, model, jump_intensity=0.0, jump_mean=0.0, jump_std=0.0):
        """GBM path generator, optionally with Merton (lognormal) jumps.

        n is the number of grid points including t = 0 and t = T.
        With jump_intensity > 0, jumps arrive as a Poisson process with that
        rate per unit time, and each jump multiplies the price by exp(Y),
        Y ~ Normal(jump_mean, jump_std**2). The drift is compensated so the
        expected growth rate of the price is still mu.
        """
        if S0 <= 0:
            raise ValueError(f"S0 must be greater than 0, got {S0}")
        if sigma <= 0:
            raise ValueError(f"sigma must be greater than 0, got {sigma}")
        if T <= 0:
            raise ValueError(f"T must be greater than 0, got {T}")
        if jump_intensity < 0 or jump_std < 0:
            raise ValueError("jump_intensity and jump_std must be >= 0")
        if n < 2:
            raise ValueError(f"n must be at least 2 (t = 0 and t = T), got {n}")
        if m < 1:
            raise ValueError(f"m must be at least 1, got {m}")
        if model not in ("GBM", "Merton"):
            raise ValueError(f"model must be 'GBM' or 'Merton', got {model!r}")
        if model == "GBM" and jump_intensity > 0:
            raise ValueError("model 'GBM' takes no jumps; use model='Merton' with jump_intensity > 0")
        
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.time = T
        self.n = n # Number of data points
        self.paths = m
        self.model = model
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std

    def simulate(self, seed=None):
        rng = np.random.default_rng(seed)
        dt = self.time / (self.n - 1)
        W0 = np.zeros((self.paths, 1))
        t = np.linspace(0, self.time, self.n)
        w = np.cumsum(rng.normal(0, np.sqrt(dt), size=(self.paths, self.n - 1)), axis=1)
        W = np.hstack([W0, w]) # cumulative sum of the Brownian increments
        # GBM closed form solution S_t = S0 * exp((mu - 0.5 * sigma^2) * t + sigma * Wt)
        S = self.S0 * np.exp((self.mu - 0.5 * self.sigma ** 2) * t + self.sigma * W)
        if self.jump_intensity > 0:
            lam = self.jump_intensity
            # mean relative jump size, E[exp(Y)] - 1, used to compensate the drift
            k = np.exp(self.jump_mean + 0.5 * self.jump_std ** 2) - 1
            counts = rng.poisson(lam * dt, size=(self.paths, self.n - 1))
            # sum of `counts` iid Normal(jump_mean, jump_std^2) jumps in each step
            jump_sums = counts * self.jump_mean + np.sqrt(counts) * self.jump_std * rng.standard_normal(counts.shape)
            J = np.hstack([W0, np.cumsum(jump_sums, axis=1)])
            S = S * np.exp(J - lam * k * t)
        return S