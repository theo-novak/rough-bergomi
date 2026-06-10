"""Typer CLI for the rough Bergomi / deep hedging package."""

from __future__ import annotations

import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import print as rprint
from rich.table import Table

load_dotenv()
app = typer.Typer(help="Rough Bergomi: rough volatility simulation, calibration, and deep hedging.")


@app.command()
def simulate(
    h: float = typer.Option(0.1, help="Hurst exponent"),
    eta: float = typer.Option(1.9, help="Vol-of-vol"),
    rho: float = typer.Option(-0.9, help="Spot-vol correlation"),
    xi0: float = typer.Option(0.04, help="Forward variance"),
    maturity: float = typer.Option(1.0, help="Horizon in years"),
    n_paths: int = typer.Option(5, help="Paths to summarise"),
    hurst_check: bool = typer.Option(True, help="Estimate H back from a variance path"),
) -> None:
    """Simulate rough Bergomi paths and (optionally) re-estimate the Hurst exponent."""
    import numpy as np

    from .fbm.hurst import estimate_hurst
    from .rbergomi.model import RBergomiParams, simulate_rbergomi

    params = RBergomiParams(H=h, eta=eta, rho=rho, xi0=xi0)
    S, v, t = simulate_rbergomi(params, maturity, 400, max(n_paths, 200),
                                rng=np.random.default_rng(42))
    table = Table(title="Rough Bergomi simulation")
    table.add_column("Quantity", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("E[S_T]", f"{S[:, -1].mean():.4f}")
    table.add_row("E[v_T]", f"{v[:, -1].mean():.4f}  (xi0={xi0})")
    table.add_row("realised vol", f"{np.sqrt(np.mean(np.diff(np.log(S), axis=1) ** 2) * 400):.4f}")
    if hurst_check:
        logv = np.log(v[0])
        table.add_row("H (estimated)", f"{estimate_hurst(logv):.3f}  (true {h})")
    rprint(table)


@app.command()
def skew(
    h: float = typer.Option(0.1, help="Hurst exponent"),
    eta: float = typer.Option(1.9, help="Vol-of-vol"),
    rho: float = typer.Option(-0.9, help="Spot-vol correlation"),
    n_paths: int = typer.Option(40000, help="MC paths per maturity"),
) -> None:
    """Compute the ATM skew term structure and its power-law exponent (~ H-1/2)."""
    import numpy as np

    from .rbergomi.model import (RBergomiParams, atm_skew_term_structure,
                                 heston_atm_skew, power_law_exponent)

    params = RBergomiParams(H=h, eta=eta, rho=rho)
    mats = np.array([1, 2, 3, 6, 12, 24]) / 12.0
    mats, skews = atm_skew_term_structure(params, mats, n_paths=n_paths)
    a = power_law_exponent(mats, skews)

    table = Table(title="ATM skew term structure")
    table.add_column("Maturity (y)", justify="right")
    table.add_column("rBergomi skew", justify="right")
    table.add_column("Heston skew", justify="right")
    for T, sk in zip(mats, skews):
        table.add_row(f"{T:.3f}", f"{sk:.4f}", f"{heston_atm_skew(T):.4f}")
    rprint(table)
    rprint(f"[green]Fitted power-law exponent a = {a:.3f}  (theory H-1/2 = {h - 0.5:.3f})[/green]")


@app.command()
def calibrate(
    n_paths: int = typer.Option(30000, help="MC paths per skew evaluation"),
    db: str = typer.Option(os.getenv("DB_PATH", "data/rbergomi.duckdb"), help="DuckDB path"),
) -> None:
    """Calibrate (H, eta, rho) to a synthetic SPX-like skew term structure."""
    from datetime import date

    import pandas as pd

    from .calibration.calibrate import calibrate as run_calibrate
    from .data.fetchers import synthetic_spx_skew
    from .data.store import init_db, upsert_calibration

    target = synthetic_spx_skew()
    rprint("[cyan]Calibrating (H, eta, rho) under common random numbers…[/cyan]")
    res = run_calibrate(target["maturity"].to_numpy(), target["atm_skew"].to_numpy(),
                        n_paths=n_paths)
    table = Table(title="Calibrated rough Bergomi")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("H", f"{res.H:.3f}")
    table.add_row("eta", f"{res.eta:.3f}")
    table.add_row("rho", f"{res.rho:.3f}")
    table.add_row("RMSE", f"{res.rmse:.5f}")
    table.add_row("evaluations", str(res.n_eval))
    rprint(table)

    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = init_db(db)
    upsert_calibration(con, pd.DataFrame([{
        "underlying": "SPX", "date": date.today(), "H": res.H, "eta": res.eta,
        "rho": res.rho, "xi0": 0.04, "rmse": res.rmse, "n_eval": res.n_eval,
    }]))
    con.close()
    rprint(f"[green]Stored calibration to {db}[/green]")


@app.command()
def hedge(
    maturity: float = typer.Option(0.25, help="Option maturity in years"),
    n_paths: int = typer.Option(4000, help="Training/eval paths"),
    epochs: int = typer.Option(40, help="LSTM training epochs"),
) -> None:
    """Train the LSTM deep hedger and compare against BS- and model-delta hedges."""
    from .hedging.deep_hedge import train_deep_hedge

    rprint("[cyan]Training LSTM deep hedger on rough Bergomi paths…[/cyan]")
    cmp = train_deep_hedge(T=maturity, n_paths=n_paths, epochs=epochs)
    var = cmp.variances()
    cvar = cmp.cvar()
    table = Table(title="Hedging error (lower is better)")
    table.add_column("Strategy", style="cyan")
    table.add_column("P&L variance", justify="right")
    table.add_column("95% CVaR", justify="right")
    for name in ("deep", "model", "bs"):
        table.add_row(name, f"{var[name]:.2e}", f"{cvar[name]:.4f}")
    rprint(table)
    best = min(var, key=var.get)
    rprint(f"[green]Lowest variance: {best} hedge[/green]")


@app.command()
def dashboard() -> None:
    """Launch the Streamlit server-side dashboard."""
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "streamlit", "run",
                    str(Path(__file__).parent / "app.py")])


if __name__ == "__main__":
    app()
