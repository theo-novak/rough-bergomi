# Rough Volatility & Deep Hedging — The Rough Bergomi Model

Classical stochastic-volatility models (Heston, SABR) drive variance with
Brownian motion. Empirically the volatility process is far **rougher** than that
— realised-vol time series have a Hurst exponent `H ≈ 0.1`, not `0.5`. The
**rough Bergomi** model (Bayer, Friz & Gatheral 2016) drives variance with a
fractional kernel and reproduces the steep `T^(H-1/2)` ATM-skew term structure
that Heston cannot. This project simulates rough Bergomi, calibrates it to a skew
term structure by simulation-based gradient descent, and trains an LSTM
**deep-hedging** agent that beats Black-Scholes and model deltas once transaction
costs are paid.

## What it does

- **Exact fractional Brownian motion** via the Davies-Harte circulant-embedding
  FFT (`O(n log n)`), with a Cholesky fallback and a Hurst-exponent estimator.
- **The rough Bergomi model** — a Riemann-Liouville (Volterra) variance process
  with variance-matched kernel weights (`Var[Y_t] = t^(2H)` exactly), a
  martingale-corrected lognormal variance, and a correlated spot.
- **ATM skew term structure** computed by Monte-Carlo implied vol, verified to
  scale as `T^(H-1/2)` and contrasted with Heston's bounded short-end skew.
- **Simulation-based calibration** of `(H, eta, rho)` under common random numbers
  (the objective is only available through simulation — there is no closed form).
- **Deep hedging** — a PyTorch LSTM trained to minimise the variance of the
  net-of-cost terminal P&L, benchmarked against constant-vol BS delta and an
  instantaneous-vol "model" delta.
- **Truncated path signatures** in pure NumPy (no `signatory`) as an alternative
  rough-path feature map, with the universal-approximation motivation.

## Install

```bash
pip install -e ".[dev]"
```

Python 3.11+. Core stack: `numpy`, `scipy`, `torch`, `pandas`, `duckdb`,
`pydantic`, `plotly`, `streamlit`, `typer`. The optional `[full]` extra adds
`signatory`, but the package ships a pure-NumPy signature so it is not required.

## CLI

```bash
rbergomi simulate --h 0.1 --eta 1.9 --rho -0.9      # paths + Hurst re-estimation
rbergomi skew --h 0.1                                # ATM skew term structure, power-law fit
rbergomi calibrate                                   # fit (H, eta, rho) to a synthetic SPX skew
rbergomi hedge --maturity 0.25                       # train deep hedge vs BS/model delta
rbergomi dashboard                                   # launch the Streamlit dashboard
python scripts/download_data.py --ticker ^SPX        # skew term structure → DuckDB
```

## Layout

```
src/rough_bergomi/
├── fbm/            davies_harte.py, cholesky.py, volterra.py, hurst.py
├── rbergomi/       model.py  (simulate, mc_smile, atm_skew_term_structure, heston compare)
├── calibration/    calibrate.py  (CRN least squares)
├── hedging/        deep_hedge.py  (LSTM + BS/model-delta benchmarks)
├── signature/      signature.py  (pure-NumPy truncated signatures)
├── data/           schemas.py, fetchers.py, store.py
├── report/         plots.py
├── cli.py          app.py
tests/              test_fbm, test_rbergomi, test_calibration, test_hedging, test_signature
```

## Tests

```bash
pytest -q          # 22 tests, offline, seed 42
```

The suite checks the Davies-Harte variance scaling and fGN autocovariance, the
Volterra `t^(2H)` variance, Hurst recovery, the spot martingale and `xi0`
variance level, the downside skew sign, the `T^(H-1/2)` skew scaling, that
calibration reduces the objective, that the deep hedge lowers net-P&L variance
under costs, and the signature shuffle/Levy-area identities.
