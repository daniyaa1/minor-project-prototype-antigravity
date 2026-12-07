"""Stage 2: Orient Component (Monte Carlo Dropout Uncertainty Estimation)."""

import pandas as pd
import streamlit as st

from components.visualization import plot_mc_dropout_variability
from services.pipeline_service import OrientResult


def render_orient_stage(orient: OrientResult) -> None:
    """Displays actual MC Dropout predictive variance and class-wise variability."""
    st.markdown("#### Stage 2: Orient — Monte Carlo Dropout Uncertainty Estimation")

    if not orient.executed:
        st.error(f"Orient stage did not execute: {orient.error}")
        return

    col_left, col_right = st.columns([1.1, 1.4])
    with col_left:
        st.metric(
            "Predictive Class Variance (sigma2_MC)",
            f"{orient.sigma2_mc:.6f}",
        )
        st.metric("Stochastic Forward Passes (T)", f"{orient.num_passes}")
        st.caption(
            f"Dropout probability p = {orient.dropout_p:.2f} | "
            f"Mean predictive entropy = {orient.entropy:.6f}"
        )
        st.markdown(
            "MC Dropout estimates predictive uncertainty through repeated stochastic "
            "inference passes (`T = 10`, `p = 0.20`) before the linear classification head. "
            "This score is **not** a calibrated Bayesian posterior."
        )

        if orient.mean_probs and orient.class_stds and orient.class_variances:
            df_var = pd.DataFrame(
                [
                    {
                        "Class": cls_name,
                        "Mean Prob": f"{orient.mean_probs[cls_name] * 100.0:.2f}%",
                        "Std Dev": f"{orient.class_stds[cls_name] * 100.0:.2f}%",
                        "Variance": f"{orient.class_variances[cls_name]:.6f}",
                    }
                    for cls_name in orient.mean_probs.keys()
                ]
            )
            st.dataframe(df_var, hide_index=True, use_container_width=True)

    with col_right:
        if orient.mean_probs and orient.class_stds:
            fig_mc = plot_mc_dropout_variability(orient.mean_probs, orient.class_stds)
            st.pyplot(fig_mc, clear_figure=True)
