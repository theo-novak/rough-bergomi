"""Server-side Streamlit dashboard for the rough Bergomi project.

Run with ``streamlit run src/rough_bergomi/app.py`` (or ``rbergomi dashboard``).
Mirrors the in-browser stlite dashboard but uses the full package (including the
torch deep hedger) rather than synthetic stand-ins.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from rough_bergomi.rbergomi.model import (
    RBergomiParams,
    simulate_rbergomi,
    atm_skew_term_structure,
    power_law_exponent,
    heston_atm_skew,
)
from rough_bergomi.report.plots import (
    variance_paths_figure,
    skew_term_structure_figure,
    hedging_error_figure,
)

st.set_page_config(layout="wide", page_title="Rough Bergomi & Deep Hedging")
st.title("Rough Volatility & Deep Hedging — The Rough Bergomi Model")

with st.sidebar:
    st.header("Parameters")
    H = st.slider("H — Hurst (roughness)", 0.05, 0.50, 0.10, 0.01)
    eta = st.slider("eta — vol-of-vol", 0.5, 3.0, 1.9, 0.1)
    rho = st.slider("rho — spot-vol correlation", -0.99, 0.0, -0.90, 0.01)
    xi0 = st.slider("xi0 — forward variance", 0.01, 0.16, 0.04, 0.01)

params = RBergomiParams(H=H, eta=eta, rho=rho, xi0=xi0)
tab1, tab2, tab3 = st.tabs(["Rough Paths", "Skew Term Structure", "Deep Hedge"])

with tab1:
    S, v, t = simulate_rbergomi(params, 1.0, 250, 60, rng=np.random.default_rng(42))
    st.plotly_chart(variance_paths_figure(t, v), width="stretch")
    st.caption(f"Realised roughness shrinks with H; here H = {H:.2f}.")

with tab2:
    mats = np.array([1, 2, 3, 6, 12, 24]) / 12.0
    mats, skews = atm_skew_term_structure(params, mats, n_paths=40000)
    heston = np.array([heston_atm_skew(T) for T in mats])
    st.plotly_chart(
        skew_term_structure_figure(mats, skews, heston_skew=heston),
        width="stretch",
    )
    st.metric("Fitted power-law exponent", f"{power_law_exponent(mats, skews):.3f}",
              delta=f"theory H-1/2 = {H - 0.5:.2f}")

with tab3:
    if st.button("Train LSTM deep hedger (≈10s)"):
        from rough_bergomi.hedging.deep_hedge import train_deep_hedge

        cmp = train_deep_hedge(params=params, T=0.25, n_paths=4000, epochs=200)
        st.plotly_chart(hedging_error_figure(cmp), width="stretch")
        var = cmp.variances()
        c1, c2, c3 = st.columns(3)
        c1.metric("Deep hedge var", f"{var['deep']:.2e}")
        c2.metric("Model delta var", f"{var['model']:.2e}")
        c3.metric("BS delta var", f"{var['bs']:.2e}")
    else:
        st.info("Click to train the deep hedger on simulated rough Bergomi paths.")
