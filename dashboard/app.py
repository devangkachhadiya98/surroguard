"""Streamlit interactive cockpit for SurroGuard (strict HTTP client only)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SurroGuard Cockpit",
    page_icon="🛡️",
    layout="wide",
)

DEFAULT_API_URL = os.environ.get("SURROGUARD_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_get(base_url: str, path: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(f"{base_url}{path}", params=params)
        try:
            data = resp.json()
        except Exception:
            data = {"detail": resp.text}
        return resp.status_code, data


def _api_post(base_url: str, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{base_url}{path}", json=payload)
        try:
            data = resp.json()
        except Exception:
            data = {"detail": resp.text}
        return resp.status_code, data


st.title("SurroGuard - Risk-Gated Neural PDE Surrogate Serving")
st.caption(
    "Zero-label Physics Residual + Ensemble Uncertainty + Split Conformal Verification "
    "with Automatic Exact Numerical Solver Fallback"
)

with st.sidebar:
    st.header("Service Connection")
    api_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL).rstrip("/")
    try:
        h_code, h_data = _api_get(api_url, "/health")
        r_code, r_data = _api_get(api_url, "/ready")
        if h_code == 200:
            st.success(f"Liveness: OK ({h_data.get('status')})")
        else:
            st.error(f"Liveness failed: HTTP {h_code}")
        if r_code == 200 and r_data.get("ready"):
            st.success(f"Readiness: READY ({r_data.get('model_version')})")
        else:
            st.warning(f"Readiness: HTTP {r_code} - {r_data.get('detail')}")
    except Exception as exc:
        st.error(f"Cannot reach API at {api_url}: {exc}")

    st.divider()
    st.markdown(
        "**Scientific Note:** Split conformal coverage ($1-\\alpha$) holds theoretically under "
        "exchangeability (ID). Under severe OOD shift, the risk proxy + residual + UQ signals "
        "drive fallback rates upward while empirical coverage is monitored across regimes."
    )

tab_live, tab_bench, tab_audit = st.tabs(
    ["Live Risk-Gated Inspector", "Benchmark & Ablation Explorer", "Audit Log & OOD Queue"]
)

with tab_live:
    col_ctrl, col_viz = st.columns([1.0, 2.2], gap="large")
    with col_ctrl:
        st.subheader("Physics & Gate Controls")
        regime = st.selectbox("Regime Preset", ["id", "near_ood", "far_ood", "custom"], index=0)
        policy = st.selectbox(
            "Routing Policy",
            ["surroguard", "residual_only", "uq_only", "surrogate_only", "solver_only"],
            index=0,
        )
        tolerance_eps = st.slider(
            "Engineering Error Tolerance (ε_tol)",
            min_value=0.005,
            max_value=0.25,
            value=0.05,
            step=0.005,
        )
        alpha = st.slider(
            "Conformal Miscoverage (α)",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01,
        )

        with st.expander("Conductivity & OOD Shift Overrides", expanded=(regime == "custom")):
            use_overrides = st.checkbox("Apply custom field overrides", value=(regime == "custom"))
            contrast_ratio = st.slider("Conductivity Contrast (max K / min K)", 2.0, 250.0, 10.0)
            inclusion_type = st.selectbox(
                "Geometric Inclusion", ["none", "circle", "channel", "barrier", "mixed"]
            )
            inclusion_strength = st.slider("Inclusion Jump Factor", 2.0, 120.0, 40.0)
            forcing_freq = st.slider("Forcing Spatial Frequency", 1.0, 8.0, 2.0, step=0.5)
            bc_gradient = st.slider("Boundary Gradient Amplitude", 0.1, 4.0, 0.5, step=0.1)
        seed = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)
        run_btn = st.button("Run Risk-Gated Inference", type="primary", use_container_width=True)

    with col_viz:
        if run_btn or "last_prediction" not in st.session_state:
            parametric: dict[str, Any] = {"regime": regime, "seed": int(seed)}
            if use_overrides:
                parametric.update(
                    {
                        "contrast_ratio": float(contrast_ratio),
                        "inclusion_type": inclusion_type,
                        "inclusion_strength": float(inclusion_strength),
                        "forcing_freq": float(forcing_freq),
                        "bc_gradient": float(bc_gradient),
                    }
                )
            req_payload = {
                "parametric": parametric,
                "tolerance_eps": float(tolerance_eps),
                "alpha": float(alpha),
                "policy": policy,
                "include_fields": True,
            }
            try:
                code, res = _api_post(api_url, "/api/v1/predict", req_payload)
                if code == 200:
                    st.session_state["last_prediction"] = res
                else:
                    st.error(f"Prediction failed (HTTP {code}): {res}")
            except Exception as exc:
                st.error(f"API request failed: {exc}")

        pred = st.session_state.get("last_prediction")
        if pred:
            route = pred["route_taken"]
            if route == "FAST_PATH":
                st.success(f"ROUTE: FAST_PATH (Neural Surrogate Accepted) - {pred['reason']}")
            else:
                st.warning(f"ROUTE: FALLBACK_PATH (Exact SciPy Solver Executed) - {pred['reason']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Conformal Bound Û",
                f"{pred['conformal_bound']:.4f}",
                f"tol={pred['tolerance_eps']:.3f}",
            )
            res_val = pred["pde_residual"]
            m2.metric("PDE Residual r_pde", f"{res_val:.4e}" if res_val is not None else "N/A")
            uq_val = pred["uq_mean"]
            m3.metric("Ensemble UQ Mean", f"{uq_val:.4e}" if uq_val is not None else "N/A")
            lat = pred["latency"]
            m4.metric(
                "Total Latency",
                f"{lat['total_ms']:.2f} ms",
                f"surr={lat['surrogate_ms']:.2f}ms | solv={lat['solver_ms']:.2f}ms",
            )

            # Conformal bound vs tolerance gauge bar
            fig_bar = go.Figure()
            fig_bar.add_trace(
                go.Bar(
                    x=[pred["conformal_bound"]],
                    y=["Error Bound"],
                    orientation="h",
                    name="Conformal Bound Û",
                    marker_color="#16a34a" if route == "FAST_PATH" else "#dc2626",
                )
            )
            fig_bar.add_vline(
                x=pred["tolerance_eps"],
                line_dash="dash",
                line_color="#111827",
                annotation_text=f"ε_tol = {pred['tolerance_eps']:.3f}",
            )
            fig_bar.update_layout(
                height=130,
                margin=dict(l=20, r=20, t=25, b=20),
                xaxis_title="Relative L2 Error Scale",
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            fields = pred.get("fields") or {}
            if fields:
                f_cols = st.columns(3)
                log_k = np.log10(np.asarray(fields["K"], dtype=np.float64))
                served = np.asarray(fields["served_field"], dtype=np.float64)

                f_cols[0].plotly_chart(
                    px.imshow(
                        log_k,
                        origin="lower",
                        color_continuous_scale="Viridis",
                        title="log10 Conductivity K(x,y)",
                    ),
                    use_container_width=True,
                )
                f_cols[1].plotly_chart(
                    px.imshow(
                        served,
                        origin="lower",
                        color_continuous_scale="RdBu_r",
                        title=f"Served Field u ({route})",
                    ),
                    use_container_width=True,
                )
                if fields.get("residual_map") is not None:
                    res_map = np.log10(np.asarray(fields["residual_map"], dtype=np.float64) + 1e-10)
                    f_cols[2].plotly_chart(
                        px.imshow(
                            res_map,
                            origin="lower",
                            color_continuous_scale="Magma",
                            title="Surrogate log10 |Aû - b|",
                        ),
                        use_container_width=True,
                    )

with tab_bench:
    st.subheader("Offline 6-Policy Ablation Benchmark")
    try:
        b_code, bench = _api_get(api_url, "/api/v1/benchmarks")
        if b_code != 200:
            st.info(f"Benchmarks unavailable (HTTP {b_code}): {bench.get('detail')}")
        else:
            rows = bench.get("policy_results", [])
            df = pd.DataFrame(rows)
            if not df.empty:
                unique_tols = sorted(df["tolerance_eps"].unique())
                tol_sel = st.selectbox(
                    "Filter Tolerance ε_tol",
                    unique_tols,
                    index=1 if len(unique_tols) > 1 else 0,
                )
                df_tol = df[df["tolerance_eps"] == tol_sel]

                fig_pareto = px.scatter(
                    df_tol,
                    x="effective_speedup",
                    y="sla_violation_rate",
                    color="policy",
                    facet_col="regime",
                    hover_data=["fallback_rate", "p50_ms", "p95_ms", "empirical_coverage"],
                    title=f"SLA Violation Rate vs Effective Speedup (ε_tol={tol_sel})",
                )
                fig_pareto.update_traces(marker=dict(size=12))
                st.plotly_chart(fig_pareto, use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    df_cov = df_tol[df_tol["policy"] == "surroguard"]
                    fig_cov = px.bar(
                        df_cov,
                        x="regime",
                        y="empirical_coverage",
                        title="SurroGuard Empirical Conformal Coverage vs 95% Target",
                        range_y=[0, 1.05],
                    )
                    fig_cov.add_hline(y=0.95, line_dash="dash", line_color="red")
                    st.plotly_chart(fig_cov, use_container_width=True)

                with c2:
                    diag = bench.get("residual_error_scatter", [])
                    if diag:
                        df_diag = pd.DataFrame(diag)
                        x_col = (
                            "preconditioned_residual"
                            if "preconditioned_residual" in df_diag.columns
                            else "pde_residual"
                        )
                        x_lbl = (
                            "Preconditioned Residual r_jac"
                            if x_col == "preconditioned_residual"
                            else "PDE Residual r_pde"
                        )
                        fig_sc = px.scatter(
                            df_diag,
                            x=x_col,
                            y="true_rel_l2",
                            color="regime",
                            log_x=True,
                            log_y=True,
                            title=f"{x_lbl} vs True Relative L2 Error",
                        )
                        st.plotly_chart(fig_sc, use_container_width=True)

                st.dataframe(df_tol, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not fetch benchmarks: {exc}")

with tab_audit:
    st.subheader("Persisted Audit History & OOD Capture Queue")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Recent Inference Requests")
        try:
            _, req_data = _api_get(api_url, "/api/v1/requests", params={"limit": 30})
            req_items = req_data.get("items", [])
            if req_items:
                st.dataframe(pd.DataFrame(req_items), use_container_width=True)
            else:
                st.info("No requests recorded yet.")
        except Exception as exc:
            st.error(f"Failed to load requests: {exc}")

    with col_b:
        st.markdown("#### OOD Fallback Queue")
        status_filter = st.selectbox(
            "Filter Queue Status", ["ALL", "PENDING", "CONSUMED", "ARCHIVED"]
        )
        params = {"limit": 50}
        if status_filter != "ALL":
            params["status"] = status_filter
        try:
            _, ood_data = _api_get(api_url, "/api/v1/ood-queue", params=params)
            st.metric("Matching Queue Records", ood_data.get("total", 0))
            ood_items = ood_data.get("items", [])
            if ood_items:
                st.dataframe(pd.DataFrame(ood_items), use_container_width=True)
            else:
                st.info("No OOD queue records matching filter.")
        except Exception as exc:
            st.error(f"Failed to load OOD queue: {exc}")

    st.markdown("#### Registered Models")
    try:
        _, mdl_data = _api_get(api_url, "/api/v1/models")
        mdl_items = mdl_data.get("items", [])
        if mdl_items:
            st.dataframe(pd.DataFrame(mdl_items), use_container_width=True)
    except Exception as exc:
        st.error(f"Failed to load models: {exc}")
