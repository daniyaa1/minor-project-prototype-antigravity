"""Stage 1: Observe Component (DAE, Mahalanobis, Spatial Isolation Forest)."""

import pandas as pd
import streamlit as st
import torch

from components.visualization import plot_spatial_heatmap
from config.settings import (
    DAE_NOISE_STD,
    DAE_TRAIN_EPOCHS,
    ISOLATION_FOREST_ESTIMATORS,
    ISOLATION_FOREST_MAX_SAMPLES,
    ISOLATION_FOREST_RANDOM_STATE,
    MAHALANOBIS_REG_LAMBDA,
)
from services.pipeline_service import ObserveResult
from services.preprocessing import tensor_to_pil


def render_observe_stage(
    observe: ObserveResult, input_tensor: torch.Tensor
) -> None:
    """Displays genuine outputs or missing-artifact blocks for all three Observe detectors."""
    st.markdown("#### Stage 1: Observe — Multi-Tier Anomaly Detection")

    # 1. Denoising Autoencoder (S_pixel)
    with st.container():
        st.markdown('<div class="stage-box"><strong>1. Denoising Autoencoder (MRIDAE) — Pixel Reconstruction Anomaly (S_pixel)</strong></div>', unsafe_allow_html=True)
        if observe.dae.executed and observe.dae.reconstructed_tensor is not None:
            col_orig, col_rec, col_info = st.columns([1.0, 1.0, 1.3])
            with col_orig:
                st.image(
                    tensor_to_pil(input_tensor),
                    caption="Input Image to DAE",
                    use_container_width=True,
                )
            with col_rec:
                st.image(
                    tensor_to_pil(observe.dae.reconstructed_tensor),
                    caption="MRIDAE Reconstruction",
                    use_container_width=True,
                )
            with col_info:
                st.metric("Reconstruction MSE (S_pixel)", f"{observe.dae.s_pixel:.6f}")
                st.caption(
                    f"Architecture: 5-layer convolutional encoder, 4-layer transposed-convolution "
                    f"decoder trained on clean MRI scans (Gaussian noise std={DAE_NOISE_STD:.2f}, "
                    f"{DAE_TRAIN_EPOCHS} epochs)."
                )
                st.markdown(
                    "Measures mean squared pixel reconstruction error between the input MRI "
                    "and its autoencoder reconstruction; higher MSE indicates off-manifold pixel perturbation."
                )
        else:
            st.error(f"MRIDAE did not execute: {observe.dae.error}")

    # 2. Mahalanobis Feature Anomaly (S_feature)
    with st.container():
        st.markdown('<div class="stage-box"><strong>2. Mahalanobis Feature Anomaly (S_feature)</strong></div>', unsafe_allow_html=True)
        if observe.mahalanobis.executed and observe.mahalanobis.s_feature is not None:
            col_m1, col_m2 = st.columns([1.0, 1.5])
            with col_m1:
                st.metric(
                    "Min Class-Conditioned Mahalanobis Distance (S_feature)",
                    f"{observe.mahalanobis.s_feature:.4f}",
                )
                st.caption(
                    f"1024-D pooled DenseNet-121 feature vector | Empirical pooled covariance | "
                    f"Diagonal regularization: {MAHALANOBIS_REG_LAMBDA:.0e} x I."
                )
            with col_m2:
                if observe.mahalanobis.per_class_distances:
                    df_m = pd.DataFrame(
                        [
                            {"Class Centroid": k, "Mahalanobis Distance": f"{v:.4f}"}
                            for k, v in observe.mahalanobis.per_class_distances.items()
                        ]
                    )
                    st.dataframe(df_m, hide_index=True, use_container_width=True)
                st.markdown(
                    "Measures how far the 1024-dimensional penultimate DenseNet-121 representation "
                    "lies from the nearest clean class distribution in regularized feature space."
                )
        else:
            st.warning(
                f"Not Executed — Mahalanobis Feature Anomaly skipped: {observe.mahalanobis.error}"
            )

    # 3. Spatial Isolation Forest (S_spatial)
    with st.container():
        st.markdown('<div class="stage-box"><strong>3. Spatial Isolation Forest (S_spatial)</strong></div>', unsafe_allow_html=True)
        if observe.spatial_forest.executed and observe.spatial_forest.s_spatial is not None:
            col_s1, col_s2 = st.columns([1.1, 1.3])
            with col_s1:
                st.metric(
                    "Max Spatial Anomaly Score (S_spatial)",
                    f"{observe.spatial_forest.s_spatial:.4f}",
                )
                st.caption(
                    f"DenseBlock 4 feature map (1024 x 7 x 7 -> 49 spatial vectors) | "
                    f"Isolation Forest: {ISOLATION_FOREST_ESTIMATORS} estimators, "
                    f"max_samples={ISOLATION_FOREST_MAX_SAMPLES}, "
                    f"random_state={ISOLATION_FOREST_RANDOM_STATE}."
                )
                st.markdown(
                    "Aggregates Isolation Forest anomaly scores across all 49 spatial positions "
                    "using the maximum score to detect localized spatial feature anomalies."
                )
            with col_s2:
                if observe.spatial_forest.grid_scores is not None:
                    fig_heat = plot_spatial_heatmap(observe.spatial_forest.grid_scores)
                    st.pyplot(fig_heat, clear_figure=True)
        else:
            st.warning(
                f"Not Executed — Spatial Isolation Forest skipped: {observe.spatial_forest.error}"
            )

    # Observe Summary Table
    st.markdown("**Observe Stage Summary**")
    summary_rows = [
        {
            "Signal": "Pixel Reconstruction Anomaly (S_pixel)",
            "Status": "Executed" if observe.dae.executed else "Not Executed",
            "Value": f"{observe.dae.s_pixel:.6f}" if observe.dae.executed else "Unavailable",
            "Measures": "Pixel-level reconstruction deviation from clean MRI manifold (MRIDAE MSE).",
        },
        {
            "Signal": "Mahalanobis Feature Anomaly (S_feature)",
            "Status": "Executed" if observe.mahalanobis.executed else "Not Executed",
            "Value": (
                f"{observe.mahalanobis.s_feature:.4f}"
                if observe.mahalanobis.executed
                else "Unavailable"
            ),
            "Measures": "Minimum distance of 1024-D pooled features to class centroids.",
        },
        {
            "Signal": "Spatial Isolation Forest Anomaly (S_spatial)",
            "Status": "Executed" if observe.spatial_forest.executed else "Not Executed",
            "Value": (
                f"{observe.spatial_forest.s_spatial:.4f}"
                if observe.spatial_forest.executed
                else "Unavailable"
            ),
            "Measures": "Maximum spatial anomaly across 49 DenseBlock 4 (7x7x1024) vectors.",
        },
    ]
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
