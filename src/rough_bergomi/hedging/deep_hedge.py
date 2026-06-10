r"""Deep hedging of a European option under rough Bergomi dynamics.

We sell one at-the-money European call and hedge it by trading the underlying on
a discrete grid. For a hedging strategy ``{\delta_t}`` the terminal P&L is

    PnL = p_0 + \sum_t \delta_t (S_{t+1} - S_t) - (S_T - K)^+ - cost

where ``p_0`` is the Monte-Carlo option premium and trading the hedge incurs
**proportional transaction costs** ``cost = c \sum_t |\delta_t - \delta_{t-1}| S_t``.
Under the **deep hedging** paradigm (Buehler et al. 2019) we do not assume a
pricing model for the hedge: an LSTM maps the *observable* history — log-moneyness,
time-to-maturity and a causal realised-vol proxy — to the hedge ratio
``\delta_t`` and is trained to minimise the risk (variance) of the terminal P&L
*net of costs* over simulated rough-Bergomi paths.

This friction is the crux. With *no* costs and frequent rebalancing the
constant-vol Black-Scholes delta is already near-optimal and very hard to beat —
a sanity check, not a weakness. Add realistic transaction costs and the picture
inverts: a delta hedge churns the position every time the rough, autocorrelated
volatility moves and bleeds turnover cost, whereas the recurrent deep hedger
learns to *under-react* to transient vol and economise on trading, attaining a
lower-variance net P&L.

Two model-based benchmarks (which pay the same costs but do not optimise for
them) are provided:

* **BS delta** — Black-Scholes delta at a *constant* volatility ``sqrt(xi0)``.
* **Model delta** — Black-Scholes delta re-evaluated each step at the
  *instantaneous* volatility ``sqrt(v_t)``; a stochastic-vol-aware hedge that
  reacts to every vol move and so trades (and pays) the most.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from ..rbergomi.model import RBergomiParams, simulate_rbergomi


def _bs_delta(S, K, tau, vol):
    """Black-Scholes call delta (forward measure, zero rate)."""
    S = np.asarray(S, float)
    tau = np.maximum(np.asarray(tau, float), 1e-8)
    vol = np.maximum(np.asarray(vol, float), 1e-8)
    d1 = (np.log(S / K) + 0.5 * vol ** 2 * tau) / (vol * np.sqrt(tau))
    return norm.cdf(d1)


def _net_pnl(deltas, dS, S_dec, payoff, premium, cost):
    """Terminal P&L net of proportional transaction costs for a delta schedule.

    ``deltas`` and ``dS`` are ``(n_paths, n_steps)``; ``S_dec`` is the spot at the
    decision times. Trades occur at each step relative to the previous holding
    (initial holding 0) and the final inventory is unwound at ``S_T``.
    """
    hedge_pnl = (deltas * dS).sum(axis=1)
    prev = np.zeros((deltas.shape[0], 1))
    turns = np.abs(np.diff(np.concatenate([prev, deltas], axis=1), axis=1))
    liquidation = np.abs(deltas[:, -1:])  # unwind final holding
    tc = cost * ((turns * S_dec).sum(axis=1) + (liquidation[:, 0] * S_dec[:, -1]))
    return premium + hedge_pnl - payoff - tc


@dataclass
class HedgeComparison:
    premium: float
    cost: float
    pnl_deep: np.ndarray
    pnl_bs: np.ndarray
    pnl_model: np.ndarray

    def variances(self) -> dict[str, float]:
        return {
            "deep": float(np.var(self.pnl_deep)),
            "model": float(np.var(self.pnl_model)),
            "bs": float(np.var(self.pnl_bs)),
        }

    def means(self) -> dict[str, float]:
        return {
            "deep": float(np.mean(self.pnl_deep)),
            "model": float(np.mean(self.pnl_model)),
            "bs": float(np.mean(self.pnl_bs)),
        }

    def cvar(self, alpha: float = 0.05) -> dict[str, float]:
        def _cv(x):
            q = np.quantile(x, alpha)
            tail = x[x <= q]
            return float(-tail.mean()) if tail.size else float(-q)
        return {"deep": _cv(self.pnl_deep), "model": _cv(self.pnl_model), "bs": _cv(self.pnl_bs)}


def _features(S, t, K, T):
    """Causal observation features for each path and step (n_paths, n_steps, 3)."""
    n_paths, n1 = S.shape
    n_steps = n1 - 1
    tau = (T - t[:-1]) / T
    logm = np.log(S[:, :-1] / K)
    logret = np.diff(np.log(S), axis=1)
    rv = np.zeros((n_paths, n_steps))
    csum = np.cumsum(logret ** 2, axis=1)
    counts = np.arange(1, n_steps + 1)
    rv[:, 1:] = np.sqrt(csum[:, :-1] / counts[:-1] * n_steps / T)
    rv[:, 0] = rv[:, 1] if n_steps > 1 else 0.2
    feat = np.stack([logm, np.broadcast_to(tau, (n_paths, n_steps)), rv], axis=-1)
    return feat.astype(np.float32)


def train_deep_hedge(
    params: RBergomiParams | None = None,
    *,
    K: float = 1.0,
    T: float = 0.25,
    n_steps: int = 30,
    n_paths: int = 4000,
    epochs: int = 200,
    hidden: int = 32,
    lr: float = 1e-2,
    cost: float = 5e-3,
    seed: int = 42,
) -> HedgeComparison:
    """Train an LSTM deep hedger and compare against BS- and model-delta hedges.

    ``cost`` is the proportional transaction cost (e.g. ``5e-3`` = 50 bps of
    traded notional). Training is deterministic (fixed seed and fixed simulated
    training set) and runs in a few seconds on CPU.
    """
    import torch

    params = params or RBergomiParams(H=0.1, eta=1.9, rho=-0.9, xi0=0.04)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    S, v, t = simulate_rbergomi(params, T, n_steps, n_paths, S0=1.0, rng=rng)
    dS = np.diff(S, axis=1).astype(np.float32)
    S_dec = S[:, :-1].astype(np.float32)
    payoff = np.maximum(S[:, -1] - K, 0.0).astype(np.float32)
    premium = float(payoff.mean())

    feat = _features(S, t, K, T)
    feat_t = torch.from_numpy(feat)
    dS_t = torch.from_numpy(dS)
    S_dec_t = torch.from_numpy(S_dec)
    payoff_t = torch.from_numpy(payoff)

    class LSTMHedger(torch.nn.Module):
        def __init__(self, n_in=3, hidden=hidden):
            super().__init__()
            self.lstm = torch.nn.LSTM(n_in, hidden, batch_first=True)
            self.head = torch.nn.Linear(hidden, 1)

        def forward(self, x):
            h, _ = self.lstm(x)
            return torch.sigmoid(self.head(h)).squeeze(-1)

    model = LSTMHedger()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.5)
    zeros = torch.zeros((n_paths, 1))

    for _ in range(epochs):
        opt.zero_grad()
        deltas = model(feat_t)
        hedge_pnl = (deltas * dS_t).sum(dim=1)
        turns = torch.abs(torch.diff(torch.cat([zeros, deltas], dim=1), dim=1))
        tc = cost * ((turns * S_dec_t).sum(dim=1) + torch.abs(deltas[:, -1]) * S_dec_t[:, -1])
        pnl = premium + hedge_pnl - payoff_t - tc
        loss = pnl.var()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        deltas = model(feat_t).numpy()
    pnl_deep = _net_pnl(deltas, dS, S_dec, payoff, premium, cost)

    tau_grid = (T - t[:-1])
    bs_delta = _bs_delta(S[:, :-1], K, tau_grid[None, :], np.sqrt(params.xi0))
    pnl_bs = _net_pnl(bs_delta, dS, S_dec, payoff, premium, cost)

    inst_vol = np.sqrt(np.maximum(v[:, :-1], 1e-8))
    model_delta = _bs_delta(S[:, :-1], K, tau_grid[None, :], inst_vol)
    pnl_model = _net_pnl(model_delta, dS, S_dec, payoff, premium, cost)

    return HedgeComparison(
        premium=premium, cost=cost,
        pnl_deep=pnl_deep, pnl_bs=pnl_bs, pnl_model=pnl_model,
    )
