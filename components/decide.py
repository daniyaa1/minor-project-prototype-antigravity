"""Stage 3: Decide Component (XGBoost Risk Meta-Classifier)."""

import pandas as pd
import streamlit as st

from components.visualization import plot_action_probabilities
from services.pipeline_service import DecideResult


def render_decide_stage(decide: DecideResult) -> None:
    """Displays XGBoost risk vector decision or halts clearly when checkpoints are missing."""
    st.markdown("#### Stage 3: Decide — XGBoost Risk Meta-Classifier")

    if not decide.executed:
        st.markdown(
            '<div class="stage-box-halt"><strong>PIPELINE STOPPED AT DECIDE STAGE</strong><br>'
            f'{decide.error}</div>',
            unsafe_allow_html=True,
        )
        if decide.missing_components:
            st.markdown("**Unavailable Required Components:**")
            for item in decide.missing_components:
                st.markdown(f"- `{item}`")
        st.info(
            "Per research integrity requirements, no manual threshold rules or fabricated "
            "XGBoost predictions are substituted. Provide the missing serialized checkpoint(s) "
            "or use the clearly separated Developer Testing Mode below to verify each Act path independently."
        )
        return

    col_vec, col_prob = st.columns([1.1, 1.3])
    with col_vec:
        st.markdown("**Input Risk Vector R = [S_pixel, S_feature, S_spatial, sigma2_MC]**")
        if decide.risk_vector:
            df_r = pd.DataFrame(
                [
                    {"Signal": name, "Value": f"{val:.6f}"}
                    for name, val in decide.risk_vector.items()
                ]
            )
            st.dataframe(df_r, hide_index=True, use_container_width=True)

        st.metric(
            "XGBoost Selected Action",
            f"Action {decide.predicted_action}: {decide.action_name}",
        )

    with col_prob:
        if decide.action_probabilities:
            fig_act = plot_action_probabilities(decide.action_probabilities)
            st.pyplot(fig_act, clear_figure=True)
            df_p = pd.DataFrame(
                [
                    {"Action Class": k, "Probability": f"{v * 100.0:.2f}%"}
                    for k, v in decide.action_probabilities.items()
                ]
            )
            st.dataframe(df_p, hide_index=True, use_container_width=True)
